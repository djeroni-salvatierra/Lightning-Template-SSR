"""Inspeccio visual i quantitativa de totes les 31 bandes espectrals (400-700 nm) en SSR.

Aquest script llegeix la configuracio d'una execucio entrenada amb Hydra (``.hydra/config.yaml``),
carrega les escenes reals de test mitjancant ``CAVEDataModule`` i les compara amb els cubs predits
de 31 canals desats a ``test_images/<idx>_out.npy``.

Genera a ``<run_dir>/band_inspection/`` (o al directori indicat amb ``--out-dir``):
  1. ``psnr_per_band.csv`` i ``psnr_per_band.png``: PSNR per longitud d'ona (400-700 nm)
     per a cada escena de test i la mitjana global.
  2. ``summary.json``: resum complet de PSNR/SAM globals, per escena i per banda.
  3. ``<idx>_<escena>_key_bands.png``: comparativa Ref | Pred | Error d'unes bandes clau
     repartides per tot l'espectre visible (420, 480, 540, 600, 660, 700 nm).
  4. ``<idx>_<escena>_all_31_bands.png``: graella completa amb totes les 31 bandes (Ref | Pred | Err)
     per detectar d'un cop d'ull a quines longituds d'ona falla o encerta mes el model.
  5. ``<idx>_<escena>_spectra.png`` i ``_spectra.csv``: corbes espectrals de pixels representatius
     (GT vs Pred) marcats sobre la imatge pseudo-RGB de referencia.
  6. (Opcional amb ``--export-bands``) ``<idx>_<escena>_bands/band_XX_YYYnm.png``: 31 PNGs individuals
     a resolucio nativa 512x512 per panell.

Exemples d'us:
    python -m src.inspect_bands logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr
    python -m src.inspect_bands logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr --scene 0 --export-bands
    python -m src.inspect_bands logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr --scene apples --points 220,180 310,360
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont

from src.callbacks.images import to_visual_rgb
from src.data.cave_dataset import load_srf

# El dataset CAVE cobreix 31 bandes des de 400 nm fins a 700 nm en passos de 10 nm.
WAVELENGTHS: list[int] = [400 + 10 * i for i in range(31)]

# Bandes representatives de blau-violeta (420), cian-blau (480), verd (540), groc-taronja (600),
# vermell (660) i extrem vermell/NIR proper (700 nm).
KEY_BAND_INDICES: list[int] = [2, 8, 14, 20, 26, 30]

# Paleta per a les escenes al grafic global de PSNR i per als punts espectrals.
SCENE_PALETTE: list[tuple[int, int, int]] = [
    (37, 99, 235),    # blau
    (22, 163, 74),    # verd
    (217, 119, 6),    # ambre
    (147, 51, 234),   # lila
    (220, 38, 38),    # vermell
    (8, 145, 178),    # cian
    (219, 39, 119),   # magenta
    (101, 163, 13),   # llima
]

POINT_PALETTE: list[tuple[int, int, int]] = [
    (220, 38, 38),    # P1: vermell
    (22, 163, 74),    # P2: verd
    (37, 99, 235),    # P3: blau
    (217, 119, 6),    # P4: ambre
    (147, 51, 234),   # P5: lila
    (8, 145, 178),    # P6: cian
]

# Rutes habituals de DejaVu Sans a Linux per tenir tipografia nitida sense dependre de matplotlib.
_FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


@dataclass
class SceneReport:
    """Resultats carregats i metriques calculades per a una escena de test."""

    idx: int
    name: str
    gt: np.ndarray            # (31, H, W) float32 en [0, 1]
    pred: np.ndarray          # (31, H, W) float32 en [0, 1]
    psnr_per_band: np.ndarray # (31,) float64
    mean_psnr: float
    sam_map: np.ndarray       # (H, W) float64 en graus
    mean_sam: float
    best_band_idx: int
    worst_band_idx: int


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Carrega una font legible (DejaVuSans si existeix, o la font per defecte de Pillow)."""
    font_path = _FONT_BOLD if bold else _FONT_REGULAR
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _build_inferno_lut() -> np.ndarray:
    """Construeix una taula de colors (LUT) tipus Inferno de 256 entrades (uint8) per a mapes d'error."""
    # Punts clau oficials aproximats d'Inferno: negre -> lila -> vermell -> taronja -> groc clar.
    anchors = np.array(
        [
            [0, 0, 4],
            [40, 11, 84],
            [101, 21, 110],
            [159, 42, 99],
            [212, 72, 66],
            [245, 125, 21],
            [250, 193, 39],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    anchor_pos = np.linspace(0.0, 255.0, len(anchors))
    x = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(x, anchor_pos, anchors[:, ch]) for ch in range(3)], axis=1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


_INFERNO_LUT = _build_inferno_lut()


def _band_to_rgb(band: np.ndarray, vmax: float) -> np.ndarray:
    """Converteix una banda 2D en [0, vmax] a imatge RGB en escala de grisos uint8."""
    # Ref i Pred reben el MATEIX ``vmax`` per banda: aixi podem apreciar bandes fosques
    # (ex. 400-420 nm) sense perdre la comparabilitat justa entre Ref i Pred.
    scaled = np.clip(band / max(vmax, 1e-6), 0.0, 1.0)
    gray = np.round(scaled * 255.0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _error_to_heatmap(err: np.ndarray, error_scale: float) -> np.ndarray:
    """Transforma l'error absolut ``|Ref - Pred|`` amplificat a un mapa de calor Inferno."""
    idx = np.clip(np.round(err * error_scale * 255.0), 0, 255).astype(np.uint8)
    return _INFERNO_LUT[idx]


def _make_pseudo_rgb(cube: np.ndarray, srf: torch.Tensor | None) -> np.ndarray:
    """Projecta un cub (31, H, W) a pseudo-RGB visual uint8 usant la SRF de la camera."""
    tensor = torch.from_numpy(cube).unsqueeze(0).float()
    rgb = to_visual_rgb(tensor, srf=srf)[0].permute(1, 2, 0).numpy()
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _draw_text_anchor(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = (17, 24, 39),
    anchor: str = "lt",
) -> None:
    """Dibuixa text amb alineacio compatible amb qualsevol versio recent de Pillow."""
    try:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
    except (TypeError, ValueError):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x, y = xy
        if "m" in anchor[0]:
            x -= tw / 2
        elif "r" in anchor[0]:
            x -= tw
        if "m" in anchor[1]:
            y -= th / 2
        elif "b" in anchor[1]:
            y -= th
        draw.text((x, y), text, font=font, fill=fill)


def _draw_rotated_ylabel(
    canvas: Image.Image,
    center_xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = (31, 41, 55),
) -> None:
    """Dibuixa una etiqueta vertical girada 90 graus sense necessitar matplotlib."""
    tmp = Image.new("RGBA", (320, 60), (255, 255, 255, 0))
    d = ImageDraw.Draw(tmp)
    d.text((160, 30), text, font=font, fill=(*fill, 255), anchor="mm")
    bbox = tmp.getbbox()
    if bbox is None:
        return
    cropped = tmp.crop(bbox).rotate(90, expand=True)
    px = int(center_xy[0] - cropped.width // 2)
    py = int(center_xy[1] - cropped.height // 2)
    canvas.paste(cropped, (px, py), cropped)


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 2,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    """Dibuixa una polilinia discontinua uniforme seguint la longitud de cada segment."""
    if len(points) < 2:
        return
    cycle = dash_len + gap_len
    acc = 0.0
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len:
            phase = (acc + pos) % cycle
            if phase < dash_len:
                step = min(dash_len - phase, seg_len - pos)
                t0 = pos / seg_len
                t1 = (pos + step) / seg_len
                p0 = (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0)
                p1 = (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)
                draw.line([p0, p1], fill=color, width=width)
                pos += step
            else:
                pos += min(cycle - phase, seg_len - pos)
        acc += seg_len


def _draw_colorbar(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    width: int,
    height: int,
    error_scale: float,
    font: ImageFont.ImageFont,
    title: str = "Error absolut |Ref - Pred|",
) -> None:
    """Dibuixa la barra de color Inferno amb els seus valors numericament etiquetats."""
    grad_idx = np.linspace(0, 255, width).round().astype(np.uint8)
    bar_rgb = np.tile(_INFERNO_LUT[grad_idx][None, :, :], (height, 1, 1))
    canvas.paste(Image.fromarray(bar_rgb), (x, y))
    draw.rectangle([x, y, x + width, y + height], outline=(107, 114, 128), width=1)

    max_err = 1.0 / max(error_scale, 1e-6)
    _draw_text_anchor(draw, (x, y + height + 5), "0.00", font, fill=(55, 65, 81), anchor="lt")
    _draw_text_anchor(
        draw,
        (x + width // 2, y + height + 5),
        f"{0.5 * max_err:.2f}",
        font,
        fill=(55, 65, 81),
        anchor="mt",
    )
    _draw_text_anchor(
        draw,
        (x + width, y + height + 5),
        f">= {max_err:.2f}",
        font,
        fill=(55, 65, 81),
        anchor="rt",
    )
    _draw_text_anchor(
        draw,
        (x + width // 2, y - 6),
        f"{title} (escala x{error_scale:g})",
        font,
        fill=(31, 41, 55),
        anchor="mb",
    )


def compute_per_band_psnr(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Calcula el PSNR (dB) de cada una de les C bandes en float64, coherent amb ``MeanBandPSNR``."""
    p = pred.astype(np.float64)
    t = gt.astype(np.float64)
    mse = np.mean((p - t) ** 2, axis=(1, 2))
    return 10.0 * np.log10(1.0 / (mse + eps))


def compute_sam_map(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Calcula el mapa 2D de l'angle espectral SAM (en graus) per a cada pixel (H, W)."""
    p = pred.astype(np.float64)
    t = gt.astype(np.float64)
    dot = np.sum(p * t, axis=0)
    norm_p = np.linalg.norm(p, axis=0)
    norm_t = np.linalg.norm(t, axis=0)
    cos_sim = np.clip(dot / (norm_p * norm_t + eps), -1.0, 1.0)
    return np.arccos(cos_sim) * (180.0 / math.pi)


def select_diverse_points(
    gt: np.ndarray,
    n_points: int = 3,
    min_dist: int = 64,
    margin: int = 24,
) -> list[tuple[int, int]]:
    """Tria automaticament ``n_points`` pixels lluminosos i espectralment diferents.

    Evitem el fons negre (que te un espectre gairebe zero i poc informatiu) i maximitzem la
    diversitat de colors/materials perque les corbes espectrals siguin representatives.
    """
    _, h, w = gt.shape
    stride = 4
    ys = np.arange(margin, max(margin + 1, h - margin), stride)
    xs = np.arange(margin, max(margin + 1, w - margin), stride)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    cand_y = yy.ravel()
    cand_x = xx.ravel()

    # Espectre (N_cand, C) de cada pixel candidat.
    specs = gt[:, cand_y, cand_x].T.astype(np.float64)
    mean_int = specs.mean(axis=1)
    spec_std = specs.std(axis=1)

    # Filtrem pixels de fons: ens quedem amb zones per sobre de 0.10 i del percentil 60.
    thresh = max(0.10, float(np.percentile(mean_int, 60)))
    mask = mean_int >= thresh
    if mask.sum() < max(n_points, 10):
        # Si l'escena es molt fosca, agafem el 20% mes brillant.
        mask = mean_int >= float(np.percentile(mean_int, 80))

    cand_y = cand_y[mask]
    cand_x = cand_x[mask]
    specs = specs[mask]
    mean_int = mean_int[mask]
    spec_std = spec_std[mask]

    # Vector caracteristic: forma espectral normalitzada + brillantor mitjana.
    norms = np.linalg.norm(specs, axis=1, keepdims=True) + 1e-8
    feats = np.concatenate([specs / norms, mean_int[:, None] * 0.5], axis=1)

    # Primer punt: pixel amb mes variacio cromatica * intensitat (objecte ben definit).
    first_idx = int(np.argmax(spec_std * mean_int))
    chosen_indices = [first_idx]
    chosen_coords = [(int(cand_y[first_idx]), int(cand_x[first_idx]))]

    # Punts seguents: cerca voraç pel pixel espectralment mes llunya respectant distancia espacial.
    while len(chosen_coords) < n_points:
        cur_min_dist = float(min_dist)
        best_idx: int | None = None
        while best_idx is None:
            min_feat_dist = np.min(
                np.linalg.norm(feats[:, None, :] - feats[chosen_indices][None, :, :], axis=2),
                axis=1,
            )
            spatial_dist = np.min(
                np.stack(
                    [
                        np.hypot(cand_y - cy, cand_x - cx)
                        for cy, cx in chosen_coords
                    ],
                    axis=1,
                ),
                axis=1,
            )
            valid = spatial_dist >= cur_min_dist
            if np.any(valid):
                masked_scores = np.where(valid, min_feat_dist, -1.0)
                best_idx = int(np.argmax(masked_scores))
            elif cur_min_dist <= 1.0:
                best_idx = int(np.argmax(min_feat_dist))
            else:
                cur_min_dist *= 0.5

        if best_idx in chosen_indices:
            break
        chosen_indices.append(best_idx)
        chosen_coords.append((int(cand_y[best_idx]), int(cand_x[best_idx])))

    return chosen_coords


def parse_points(point_strs: list[str] | None, height: int, width: int) -> list[tuple[int, int]] | None:
    """Valida i converteix coordenades ``y,x`` passades per linia de comandes."""
    if not point_strs:
        return None
    parsed: list[tuple[int, int]] = []
    for raw in point_strs:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Format de punt invalid {raw!r}; ha de ser 'y,x' (ex: 220,180).")
        y, x = int(parts[0]), int(parts[1])
        if not (0 <= y < height and 0 <= x < width):
            raise ValueError(f"Punt ({y}, {x}) fora dels limits de la imatge ({height}x{width}).")
        parsed.append((y, x))
    return parsed


def load_run_and_test_data(
    run_dir: Path,
    scene_filter: str | None = None,
    images_dir_name: str = "test_images",
) -> tuple[list[SceneReport], torch.Tensor | None, str]:
    """Carrega configuracio Hydra, GT de test, prediccions ``{idx}_out.npy`` i nom del model."""
    cfg_path = run_dir / ".hydra" / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"No s'ha trobat la configuracio Hydra a {cfg_path}. Verifica la ruta de l'execucio."
        )

    load_dotenv()
    cfg = OmegaConf.load(cfg_path)
    model_name = str(cfg.model.get("name", "Model")) if "model" in cfg else "Model"

    dm = instantiate(cfg.dataset.datamodule)
    dm.setup("test")

    srf_path = cfg.dataset.get("srf_path")
    srf = load_srf(srf_path) if srf_path else None

    test_set = dm.test_set
    names: list[str] = list(test_set.names)
    gt_all = test_set.gt.detach().cpu().numpy().astype(np.float32)

    if gt_all.shape[1] != len(WAVELENGTHS):
        raise ValueError(
            f"Aquest script espera cubs de {len(WAVELENGTHS)} bandes (400-700 nm), "
            f"pero el dataset en te {gt_all.shape[1]}."
        )

    # Filtre opcional per index numeric (ex. "0") o subcadena del nom (ex. "apples").
    selected_indices: list[int]
    if scene_filter is None:
        selected_indices = list(range(len(names)))
    else:
        try:
            idx_val = int(scene_filter)
            if not (0 <= idx_val < len(names)):
                raise ValueError(f"Index d'escena {idx_val} fora de rang [0, {len(names) - 1}].")
            selected_indices = [idx_val]
        except ValueError:
            needle = scene_filter.lower()
            selected_indices = [i for i, n in enumerate(names) if needle in n.lower()]
            if not selected_indices:
                raise ValueError(
                    f"Cap escena de test coincideix amb {scene_filter!r}. Disponibles: {names}"
                )

    test_images_dir = Path(images_dir_name)
    if not test_images_dir.is_absolute():
        test_images_dir = run_dir / test_images_dir
    reports: list[SceneReport] = []
    for idx in selected_indices:
        pred_path = test_images_dir / f"{idx}_out.npy"
        if not pred_path.is_file():
            raise FileNotFoundError(
                f"Falta el cub predit {pred_path}. Executa abans: python -m src.test {run_dir}"
            )
        pred_raw = np.load(pred_path).astype(np.float32)
        gt = gt_all[idx]
        if pred_raw.shape != gt.shape:
            raise ValueError(
                f"Forma inesperada a {pred_path}: {pred_raw.shape} vs GT {gt.shape}."
            )
        # Mateix clamp [0, 1] que Experiment.test_step perque les metriques coincideixin exactament.
        pred = np.clip(pred_raw, 0.0, 1.0)
        psnr_band = compute_per_band_psnr(pred, gt)
        sam_map = compute_sam_map(pred, gt)
        reports.append(
            SceneReport(
                idx=idx,
                name=names[idx],
                gt=gt,
                pred=pred,
                psnr_per_band=psnr_band,
                mean_psnr=float(np.mean(psnr_band)),
                sam_map=sam_map,
                mean_sam=float(np.mean(sam_map)),
                best_band_idx=int(np.argmax(psnr_band)),
                worst_band_idx=int(np.argmin(psnr_band)),
            )
        )

    return reports, srf, model_name


def render_psnr_per_band_chart(reports: list[SceneReport], out_path: Path) -> None:
    """Dibuixa el grafic PSNR (dB) en funcio de la longitud d'ona (400-700 nm)."""
    width, height = 1220, 660
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(22, bold=True)
    font_sub = _load_font(14, bold=False)
    font_axis = _load_font(14, bold=True)
    font_tick = _load_font(12, bold=False)
    font_leg = _load_font(13, bold=False)
    font_leg_bold = _load_font(13, bold=True)

    _draw_text_anchor(
        draw,
        (95, 22),
        "PSNR per banda espectral (400 - 700 nm)",
        font_title,
        fill=(17, 24, 39),
        anchor="lt",
    )
    _draw_text_anchor(
        draw,
        (95, 50),
        "Avaluacio banda a banda per escena de test i mitjana global",
        font_sub,
        fill=(107, 114, 128),
        anchor="lt",
    )

    x0, y0, x1, y1 = 95, 90, 900, 575
    plot_w = x1 - x0
    plot_h = y1 - y0

    mean_curve = np.mean(np.stack([r.psnr_per_band for r in reports], axis=0), axis=0)
    all_vals = np.concatenate([r.psnr_per_band for r in reports])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
    step = 5 if (vmax - vmin) > 12.0 else 2
    y_min = math.floor((vmin - 1.0) / step) * step
    y_max = math.ceil((vmax + 1.0) / step) * step
    if y_max <= y_min:
        y_max = y_min + step

    def map_x(wl: float) -> float:
        return x0 + ((wl - 400.0) / 300.0) * plot_w

    def map_y(val: float) -> float:
        return y1 - ((val - y_min) / (y_max - y_min)) * plot_h

    # Graella horitzontal i etiquetes Y.
    for tick_y in range(int(y_min), int(y_max) + 1, step):
        py = map_y(float(tick_y))
        draw.line([(x0, py), (x1, py)], fill=(229, 231, 235), width=1)
        draw.line([(x0 - 5, py), (x0, py)], fill=(75, 85, 99), width=1)
        _draw_text_anchor(draw, (x0 - 10, py), f"{tick_y}", font_tick, fill=(55, 65, 81), anchor="rm")

    # Graella vertical i etiquetes X cada 50 nm.
    for wl in range(400, 701, 50):
        px = map_x(float(wl))
        draw.line([(px, y0), (px, y1)], fill=(229, 231, 235), width=1)
        draw.line([(px, y1), (px, y1 + 5)], fill=(75, 85, 99), width=1)
        _draw_text_anchor(draw, (px, y1 + 10), f"{wl}", font_tick, fill=(55, 65, 81), anchor="mt")

    # Marc del grafic i titols dels eixos.
    draw.rectangle([x0, y0, x1, y1], outline=(75, 85, 99), width=1)
    _draw_text_anchor(
        draw, ((x0 + x1) / 2, y1 + 36), "Longitud d'ona (nm)", font_axis, fill=(31, 41, 55), anchor="mt"
    )
    _draw_rotated_ylabel(img, (28, (y0 + y1) // 2), "PSNR (dB)", font_axis, fill=(31, 41, 55))

    # Corbes individuals per escena.
    for i, rep in enumerate(reports):
        col = SCENE_PALETTE[i % len(SCENE_PALETTE)]
        pts = [(map_x(float(WAVELENGTHS[b])), map_y(float(rep.psnr_per_band[b]))) for b in range(31)]
        draw.line(pts, fill=col, width=2)

    # Corba de mitjana global amb marcadors circulars.
    mean_pts = [(map_x(float(WAVELENGTHS[b])), map_y(float(mean_curve[b]))) for b in range(31)]
    draw.line(mean_pts, fill=(17, 24, 39), width=3)
    for px, py in mean_pts:
        draw.ellipse([px - 3.5, py - 3.5, px + 3.5, py + 3.5], fill=(17, 24, 39), outline=(255, 255, 255), width=1)

    # Llegenda a la dreta.
    lx0, ly0, lx1, ly1 = 925, 90, 1200, 130 + 34 * (len(reports) + 2)
    draw.rectangle([lx0, ly0, lx1, min(ly1, y1)], fill=(249, 250, 251), outline=(209, 213, 219), width=1)
    _draw_text_anchor(draw, (lx0 + 14, ly0 + 14), "Escenes de test", font_leg_bold, fill=(17, 24, 39), anchor="lt")

    cy = ly0 + 46
    draw.line([(lx0 + 14, cy), (lx0 + 42, cy)], fill=(17, 24, 39), width=3)
    draw.ellipse([lx0 + 24, cy - 4, lx0 + 32, cy + 4], fill=(17, 24, 39))
    _draw_text_anchor(
        draw,
        (lx0 + 52, cy),
        f"Mitjana ({float(np.mean(mean_curve)):.2f} dB)",
        font_leg_bold,
        fill=(17, 24, 39),
        anchor="lm",
    )

    for i, rep in enumerate(reports):
        cy = ly0 + 80 + i * 32
        col = SCENE_PALETTE[i % len(SCENE_PALETTE)]
        draw.line([(lx0 + 14, cy), (lx0 + 42, cy)], fill=col, width=2)
        short_name = rep.name if len(rep.name) <= 19 else rep.name[:17] + ".."
        _draw_text_anchor(
            draw,
            (lx0 + 52, cy),
            f"{short_name} ({rep.mean_psnr:.2f})",
            font_leg,
            fill=(31, 41, 55),
            anchor="lm",
        )

    img.save(out_path)


def render_key_bands(
    rep: SceneReport,
    out_path: Path,
    error_scale: float,
    auto_contrast: bool,
    model_name: str = "Model",
) -> None:
    """Genera una comparativa Ref | Pred | Error per a les 6 bandes clau (420..700 nm)."""
    panel_sz = 240
    left_w = 158
    gap_x = 12
    gap_y = 10
    margin = 16
    banner_h = 62
    col_header_h = 34
    footer_h = 74

    n_rows = len(KEY_BAND_INDICES)
    width = margin * 2 + left_w + 3 * panel_sz + 2 * gap_x
    height = banner_h + col_header_h + n_rows * panel_sz + (n_rows - 1) * gap_y + footer_h

    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    font_banner = _load_font(18, bold=True)
    font_col = _load_font(15, bold=True)
    font_row_bold = _load_font(15, bold=True)
    font_row = _load_font(13, bold=False)
    font_small = _load_font(12, bold=False)

    # Capcalera superior fosca.
    draw.rectangle([0, 0, width, banner_h], fill=(17, 24, 39))
    _draw_text_anchor(
        draw,
        (margin, banner_h // 2),
        f"[{rep.idx}] {rep.name}   |   PSNR mitja: {rep.mean_psnr:.2f} dB   |   SAM mitja: {rep.mean_sam:.2f} deg",
        font_banner,
        fill=(255, 255, 255),
        anchor="lm",
    )

    col_titles = [
        "Referencia (GT)",
        f"Prediccio ({model_name})",
        f"Error absolut x{error_scale:g}",
    ]
    col_xs = [margin + left_w + c * (panel_sz + gap_x) for c in range(3)]
    for c, title in enumerate(col_titles):
        _draw_text_anchor(
            draw,
            (col_xs[c] + panel_sz // 2, banner_h + col_header_h // 2),
            title,
            font_col,
            fill=(31, 41, 55),
            anchor="mm",
        )

    y_start = banner_h + col_header_h
    for r, b_idx in enumerate(KEY_BAND_INDICES):
        ry = y_start + r * (panel_sz + gap_y)
        ref_b = rep.gt[b_idx]
        pred_b = rep.pred[b_idx]
        err_b = np.abs(ref_b - pred_b)
        vmax = float(np.clip(np.percentile(ref_b, 99.5), 0.15, 1.0)) if auto_contrast else 1.0

        # Etiqueta de la banda a l'esquerra.
        _draw_text_anchor(
            draw,
            (margin, ry + panel_sz // 2 - 22),
            f"{WAVELENGTHS[b_idx]} nm (B{b_idx + 1:02d})",
            font_row_bold,
            fill=(17, 24, 39),
            anchor="lm",
        )
        _draw_text_anchor(
            draw,
            (margin, ry + panel_sz // 2 + 2),
            f"PSNR: {rep.psnr_per_band[b_idx]:.2f} dB",
            font_row,
            fill=(37, 99, 235),
            anchor="lm",
        )
        _draw_text_anchor(
            draw,
            (margin, ry + panel_sz // 2 + 24),
            f"vmax: {vmax:.2f}" if auto_contrast else "escala: [0, 1]",
            font_small,
            fill=(107, 114, 128),
            anchor="lm",
        )

        panels = [
            _band_to_rgb(ref_b, vmax),
            _band_to_rgb(pred_b, vmax),
            _error_to_heatmap(err_b, error_scale),
        ]
        for c, arr in enumerate(panels):
            pil_panel = Image.fromarray(arr).resize((panel_sz, panel_sz), Image.Resampling.BILINEAR)
            img.paste(pil_panel, (col_xs[c], ry))
            draw.rectangle(
                [col_xs[c], ry, col_xs[c] + panel_sz - 1, ry + panel_sz - 1],
                outline=(203, 213, 225),
                width=1,
            )

    bar_w = 360
    bar_x = col_xs[0] + (col_xs[2] + panel_sz - col_xs[0] - bar_w) // 2
    bar_y = height - footer_h + 26
    _draw_colorbar(img, draw, bar_x, bar_y, bar_w, 16, error_scale, font_small)
    img.save(out_path)


def render_all_31_bands(
    rep: SceneReport,
    out_path: Path,
    error_scale: float,
    auto_contrast: bool,
) -> None:
    """Genera un full de contacte amb totes les 31 bandes (Ref | Pred | Err) en una graella 8x4."""
    mini_sz = 128
    in_gap = 4
    cell_w = 3 * mini_sz + 2 * in_gap
    cell_head_h = 28
    cell_h = cell_head_h + mini_sz
    cols, rows = 4, 8
    gap_x, gap_y = 12, 12
    margin = 18
    banner_h = 68

    width = margin * 2 + cols * cell_w + (cols - 1) * gap_x
    height = banner_h + margin + rows * cell_h + (rows - 1) * gap_y + margin

    img = Image.new("RGB", (width, height), (241, 245, 249))
    draw = ImageDraw.Draw(img)

    font_banner = _load_font(20, bold=True)
    font_sub = _load_font(14, bold=False)
    font_cell = _load_font(13, bold=True)
    font_cell_sub = _load_font(12, bold=False)
    font_small = _load_font(12, bold=False)

    draw.rectangle([0, 0, width, banner_h], fill=(17, 24, 39))
    contrast_txt = "auto-contrast compartit per banda" if auto_contrast else "escala fixa [0, 1]"
    _draw_text_anchor(
        draw,
        (margin, 24),
        f"[{rep.idx}] {rep.name}  —  Inspeccio completa de les 31 bandes (400 - 700 nm)",
        font_banner,
        fill=(255, 255, 255),
        anchor="lm",
    )
    _draw_text_anchor(
        draw,
        (margin, 49),
        (
            f"PSNR mitja: {rep.mean_psnr:.2f} dB  |  SAM mitja: {rep.mean_sam:.2f} deg  |  "
            f"Millor: {WAVELENGTHS[rep.best_band_idx]} nm ({rep.psnr_per_band[rep.best_band_idx]:.2f} dB)  |  "
            f"Pitjor: {WAVELENGTHS[rep.worst_band_idx]} nm ({rep.psnr_per_band[rep.worst_band_idx]:.2f} dB)  |  "
            f"Ordre: Ref | Pred | Error ({contrast_txt})"
        ),
        font_sub,
        fill=(203, 213, 225),
        anchor="lm",
    )

    for b_idx in range(31):
        r, c = divmod(b_idx, cols)
        cx = margin + c * (cell_w + gap_x)
        cy = banner_h + margin + r * (cell_h + gap_y)

        # Fons blanc per a cada cel·la.
        draw.rectangle([cx, cy, cx + cell_w - 1, cy + cell_h - 1], fill=(255, 255, 255), outline=(203, 213, 225))
        head_col = (248, 250, 252)
        if b_idx == rep.best_band_idx:
            head_col = (220, 252, 231)
        elif b_idx == rep.worst_band_idx:
            head_col = (254, 226, 226)
        draw.rectangle([cx + 1, cy + 1, cx + cell_w - 2, cy + cell_head_h - 1], fill=head_col)

        _draw_text_anchor(
            draw,
            (cx + 8, cy + cell_head_h // 2),
            f"B{b_idx + 1:02d}  {WAVELENGTHS[b_idx]} nm",
            font_cell,
            fill=(17, 24, 39),
            anchor="lm",
        )
        _draw_text_anchor(
            draw,
            (cx + cell_w - 8, cy + cell_head_h // 2),
            f"{rep.psnr_per_band[b_idx]:.2f} dB",
            font_cell,
            fill=(22, 101, 52) if b_idx == rep.best_band_idx else ((153, 27, 27) if b_idx == rep.worst_band_idx else (37, 99, 235)),
            anchor="rm",
        )

        ref_b = rep.gt[b_idx]
        pred_b = rep.pred[b_idx]
        err_b = np.abs(ref_b - pred_b)
        vmax = float(np.clip(np.percentile(ref_b, 99.5), 0.15, 1.0)) if auto_contrast else 1.0

        panels = [
            _band_to_rgb(ref_b, vmax),
            _band_to_rgb(pred_b, vmax),
            _error_to_heatmap(err_b, error_scale),
        ]
        for k, arr in enumerate(panels):
            px = cx + k * (mini_sz + in_gap)
            py = cy + cell_head_h
            pil_mini = Image.fromarray(arr).resize((mini_sz, mini_sz), Image.Resampling.BILINEAR)
            img.paste(pil_mini, (px, py))

    # Cel·la 32: llegenda i barra de color d'error.
    lx = margin + 3 * (cell_w + gap_x)
    ly = banner_h + margin + 7 * (cell_h + gap_y)
    draw.rectangle([lx, ly, lx + cell_w - 1, ly + cell_h - 1], fill=(255, 255, 255), outline=(148, 163, 184))
    _draw_text_anchor(
        draw,
        (lx + cell_w // 2, ly + 18),
        "Llegenda de cada cel·la",
        font_cell,
        fill=(17, 24, 39),
        anchor="mm",
    )
    _draw_text_anchor(
        draw,
        (lx + cell_w // 2, ly + 40),
        "Esquerra: Ref (GT)   |   Centre: Pred   |   Dreta: Error",
        font_cell_sub,
        fill=(55, 65, 81),
        anchor="mm",
    )
    _draw_text_anchor(
        draw,
        (lx + cell_w // 2, ly + 60),
        "Capcalera verda = millor banda  |  vermella = pitjor banda",
        font_small,
        fill=(75, 85, 99),
        anchor="mm",
    )
    _draw_colorbar(img, draw, lx + 36, ly + 104, cell_w - 72, 16, error_scale, font_small)
    img.save(out_path)


def export_individual_bands(
    rep: SceneReport,
    bands_dir: Path,
    error_scale: float,
    auto_contrast: bool,
) -> None:
    """Exporta 31 PNGs individuals a resolucio nativa 512x512 per panell (Ref | Pred | Err)."""
    bands_dir.mkdir(parents=True, exist_ok=True)
    _, h, w = rep.gt.shape
    gap = 12
    margin = 16
    header_h = 54
    footer_h = 68

    width = margin * 2 + 3 * w + 2 * gap
    height = header_h + h + footer_h

    font_head = _load_font(18, bold=True)
    font_sub = _load_font(14, bold=False)
    font_small = _load_font(12, bold=False)

    for b_idx in range(31):
        wl = WAVELENGTHS[b_idx]
        ref_b = rep.gt[b_idx]
        pred_b = rep.pred[b_idx]
        err_b = np.abs(ref_b - pred_b)
        vmax = float(np.clip(np.percentile(ref_b, 99.5), 0.15, 1.0)) if auto_contrast else 1.0

        canvas = Image.new("RGB", (width, height), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, width, header_h], fill=(17, 24, 39))
        _draw_text_anchor(
            draw,
            (margin, header_h // 2),
            f"[{rep.idx}] {rep.name}  |  Banda {b_idx + 1:02d}/31 ({wl} nm)  |  PSNR: {rep.psnr_per_band[b_idx]:.2f} dB",
            font_head,
            fill=(255, 255, 255),
            anchor="lm",
        )
        _draw_text_anchor(
            draw,
            (width - margin, header_h // 2),
            f"Ref | Pred | Error x{error_scale:g} (vmax={vmax:.2f})",
            font_sub,
            fill=(203, 213, 225),
            anchor="rm",
        )

        panels = [
            _band_to_rgb(ref_b, vmax),
            _band_to_rgb(pred_b, vmax),
            _error_to_heatmap(err_b, error_scale),
        ]
        for k, arr in enumerate(panels):
            px = margin + k * (w + gap)
            canvas.paste(Image.fromarray(arr), (px, header_h))
            draw.rectangle([px, header_h, px + w - 1, header_h + h - 1], outline=(203, 213, 225))

        bar_w = 420
        _draw_colorbar(canvas, draw, (width - bar_w) // 2, header_h + h + 24, bar_w, 16, error_scale, font_small)
        canvas.save(bands_dir / f"band_{b_idx + 1:02d}_{wl}nm.png")


def render_spectra_figure_and_csv(
    rep: SceneReport,
    srf: torch.Tensor | None,
    points: list[tuple[int, int]],
    png_path: Path,
    csv_path: Path,
) -> None:
    """Dibuixa les corbes espectrals (GT vs Pred) de pixels triats i les desa en CSV."""
    n_pts = len(points)
    sub_w = 620
    sub_h = 166
    sub_gap = 16
    margin = 20
    banner_h = 62
    img_panel = 512

    right_total_h = n_pts * sub_h + max(0, n_pts - 1) * sub_gap
    body_h = max(img_panel, right_total_h)
    width = margin * 2 + img_panel + 24 + sub_w
    height = banner_h + margin + body_h + 36

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_banner = _load_font(18, bold=True)
    font_sub_title = _load_font(13, bold=True)
    font_tick = _load_font(11, bold=False)
    font_axis = _load_font(12, bold=True)
    font_badge = _load_font(12, bold=True)

    draw.rectangle([0, 0, width, banner_h], fill=(17, 24, 39))
    _draw_text_anchor(
        draw,
        (margin, banner_h // 2),
        f"[{rep.idx}] {rep.name}  —  Signatures espectrals (400 - 700 nm): Referencia vs Prediccio",
        font_banner,
        fill=(255, 255, 255),
        anchor="lm",
    )

    # Panell esquerre: imatge pseudo-RGB amb les creus i etiquetes P1..Pn.
    pseudo_rgb = _make_pseudo_rgb(rep.gt, srf)
    rgb_pil = Image.fromarray(pseudo_rgb)
    rgb_x = margin
    rgb_y = banner_h + margin + (body_h - img_panel) // 2
    canvas.paste(rgb_pil, (rgb_x, rgb_y))
    draw.rectangle([rgb_x, rgb_y, rgb_x + img_panel - 1, rgb_y + img_panel - 1], outline=(148, 163, 184))

    for i, (py, px) in enumerate(points):
        col = POINT_PALETTE[i % len(POINT_PALETTE)]
        cx, cy = rgb_x + px, rgb_y + py
        # Halo blanc + anell i creu de color per a llegibilitat sobre qualsevol fons.
        draw.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(255, 255, 255), width=3)
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=col, width=2)
        draw.line([(cx - 12, cy), (cx + 12, cy)], fill=(255, 255, 255), width=3)
        draw.line([(cx, cy - 12), (cx, cy + 12)], fill=(255, 255, 255), width=3)
        draw.line([(cx - 11, cy), (cx + 11, cy)], fill=col, width=2)
        draw.line([(cx, cy - 11), (cx, cy + 11)], fill=col, width=2)

        tag = f"P{i + 1}"
        bx = min(cx + 12, rgb_x + img_panel - 34)
        by = max(cy - 22, rgb_y + 4)
        draw.rectangle([bx, by, bx + 28, by + 18], fill=col, outline=(255, 255, 255), width=1)
        _draw_text_anchor(draw, (bx + 14, by + 9), tag, font_badge, fill=(255, 255, 255), anchor="mm")

    _draw_text_anchor(
        draw,
        (rgb_x + img_panel // 2, rgb_y + img_panel + 10),
        "Pseudo-RGB de referencia (punts seleccionats)",
        font_axis,
        fill=(55, 65, 81),
        anchor="mt",
    )

    # Panells drets: una grafica per a cada pixel seleccionat.
    right_x = margin + img_panel + 24
    right_y0 = banner_h + margin + (body_h - right_total_h) // 2

    for i, (py, px) in enumerate(points):
        col = POINT_PALETTE[i % len(POINT_PALETTE)]
        sy = right_y0 + i * (sub_h + sub_gap)
        sx0, sy0, sx1, sy1 = right_x + 56, sy + 28, right_x + sub_w - 14, sy + sub_h - 26

        gt_curve = rep.gt[:, py, px].astype(np.float64)
        pred_curve = rep.pred[:, py, px].astype(np.float64)
        sam_px = float(rep.sam_map[py, px])
        mae_px = float(np.mean(np.abs(gt_curve - pred_curve)))

        # Petit quadre del color del punt + titol amb coordenades i errors del pixel.
        draw.rectangle([right_x + 6, sy + 6, right_x + 18, sy + 18], fill=col)
        _draw_text_anchor(
            draw,
            (right_x + 26, sy + 12),
            f"P{i + 1} (y={py}, x={px})   |   SAM: {sam_px:.2f} deg   |   MAE: {mae_px:.4f}",
            font_sub_title,
            fill=(17, 24, 39),
            anchor="lm",
        )

        # Escala Y neta fins a almenys 0.25 i arrodonida a 0.1 superior.
        peak = max(float(np.max(gt_curve)), float(np.max(pred_curve)), 0.2)
        y_top = min(1.0, math.ceil(peak * 10.0) / 10.0 + 0.05)
        y_top = max(y_top, 0.25)

        def map_sx(wl: float) -> float:
            return sx0 + ((wl - 400.0) / 300.0) * (sx1 - sx0)

        def map_sy(val: float) -> float:
            return sy1 - (np.clip(val, 0.0, y_top) / y_top) * (sy1 - sy0)

        for frac in (0.0, 0.5, 1.0):
            yv = frac * y_top
            py_px = map_sy(yv)
            draw.line([(sx0, py_px), (sx1, py_px)], fill=(229, 231, 235), width=1)
            _draw_text_anchor(draw, (sx0 - 6, py_px), f"{yv:.2f}", font_tick, fill=(75, 85, 99), anchor="rm")

        for wl in range(400, 701, 50):
            px_px = map_sx(float(wl))
            draw.line([(px_px, sy0), (px_px, sy1)], fill=(241, 245, 249), width=1)
            if i == n_pts - 1:
                _draw_text_anchor(draw, (px_px, sy1 + 6), f"{wl}", font_tick, fill=(75, 85, 99), anchor="mt")

        draw.rectangle([sx0, sy0, sx1, sy1], outline=(107, 114, 128), width=1)

        gt_pts = [(map_sx(float(WAVELENGTHS[b])), map_sy(float(gt_curve[b]))) for b in range(31)]
        pred_pts = [(map_sx(float(WAVELENGTHS[b])), map_sy(float(pred_curve[b]))) for b in range(31)]
        draw.line(gt_pts, fill=col, width=3)
        _draw_dashed_polyline(draw, pred_pts, color=(17, 24, 39), width=2, dash_len=7.0, gap_len=4.0)

        # Mini llegenda dins del subplot (dalt a la dreta).
        leg_x = sx1 - 156
        leg_y = sy + 6
        draw.line([(leg_x, leg_y + 6), (leg_x + 22, leg_y + 6)], fill=col, width=3)
        _draw_text_anchor(draw, (leg_x + 26, leg_y + 6), "Ref (GT)", font_tick, fill=(31, 41, 55), anchor="lm")
        _draw_dashed_polyline(
            draw, [(leg_x + 86, leg_y + 6), (leg_x + 108, leg_y + 6)], color=(17, 24, 39), width=2, dash_len=5.0, gap_len=3.0
        )
        _draw_text_anchor(draw, (leg_x + 112, leg_y + 6), "Pred", font_tick, fill=(31, 41, 55), anchor="lm")

    _draw_text_anchor(
        draw,
        (right_x + 56 + (sub_w - 70) // 2, right_y0 + right_total_h + 6),
        "Longitud d'ona (nm)",
        font_axis,
        fill=(55, 65, 81),
        anchor="mt",
    )

    canvas.save(png_path)

    # Desem tambe les dades numeriques de les corbes en CSV per poder fer altres grafics.
    header = ["band", "wavelength_nm"]
    for i, (py, px) in enumerate(points):
        header.extend([f"P{i + 1}_y{py}_x{px}_gt", f"P{i + 1}_y{py}_x{px}_pred"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for b_idx in range(31):
            row: list[Any] = [b_idx + 1, WAVELENGTHS[b_idx]]
            for py, px in points:
                row.append(f"{float(rep.gt[b_idx, py, px]):.6f}")
                row.append(f"{float(rep.pred[b_idx, py, px]):.6f}")
            writer.writerow(row)


def save_tabular_outputs(reports: list[SceneReport], run_dir: Path, out_dir: Path, error_scale: float) -> None:
    """Desa ``psnr_per_band.csv`` i ``summary.json`` amb totes les metriques per banda i escena."""
    mean_per_band = np.mean(np.stack([r.psnr_per_band for r in reports], axis=0), axis=0)
    mean_psnr_global = float(np.mean([r.mean_psnr for r in reports]))
    mean_sam_global = float(np.mean([r.mean_sam for r in reports]))
    best_global_idx = int(np.argmax(mean_per_band))
    worst_global_idx = int(np.argmin(mean_per_band))

    csv_path = out_dir / "psnr_per_band.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["band", "wavelength_nm", "mean_psnr_db", *[f"{r.idx}_{r.name}" for r in reports]])
        for b_idx in range(31):
            writer.writerow(
                [
                    b_idx + 1,
                    WAVELENGTHS[b_idx],
                    f"{float(mean_per_band[b_idx]):.4f}",
                    *[f"{float(r.psnr_per_band[b_idx]):.4f}" for r in reports],
                ]
            )

    summary = {
        "run_dir": str(run_dir),
        "error_scale": error_scale,
        "wavelengths_nm": WAVELENGTHS,
        "global": {
            "num_scenes": len(reports),
            "mean_psnr_db": round(mean_psnr_global, 4),
            "mean_sam_deg": round(mean_sam_global, 4),
            "best_band": {
                "band": best_global_idx + 1,
                "wavelength_nm": WAVELENGTHS[best_global_idx],
                "psnr_db": round(float(mean_per_band[best_global_idx]), 4),
            },
            "worst_band": {
                "band": worst_global_idx + 1,
                "wavelength_nm": WAVELENGTHS[worst_global_idx],
                "psnr_db": round(float(mean_per_band[worst_global_idx]), 4),
            },
            "psnr_per_band_db": [round(float(x), 4) for x in mean_per_band],
        },
        "scenes": [
            {
                "idx": r.idx,
                "name": r.name,
                "mean_psnr_db": round(r.mean_psnr, 4),
                "mean_sam_deg": round(r.mean_sam, 4),
                "best_band": {
                    "band": r.best_band_idx + 1,
                    "wavelength_nm": WAVELENGTHS[r.best_band_idx],
                    "psnr_db": round(float(r.psnr_per_band[r.best_band_idx]), 4),
                },
                "worst_band": {
                    "band": r.worst_band_idx + 1,
                    "wavelength_nm": WAVELENGTHS[r.worst_band_idx],
                    "psnr_db": round(float(r.psnr_per_band[r.worst_band_idx]), 4),
                },
                "psnr_per_band_db": [round(float(x), 4) for x in r.psnr_per_band],
            }
            for r in reports
        ],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def print_summary_table(reports: list[SceneReport], out_dir: Path) -> None:
    """Imprimeix per pantalla un resum clar de les metriques per escena i banda."""
    mean_per_band = np.mean(np.stack([r.psnr_per_band for r in reports], axis=0), axis=0)
    best_g = int(np.argmax(mean_per_band))
    worst_g = int(np.argmin(mean_per_band))

    print("\n=== Resum de la inspeccio de les 31 bandes (400 - 700 nm) ===")
    print(f"{'Idx':>3}  {'Escena':<24} {'PSNR (dB)':>10} {'SAM (deg)':>10} {'Millor banda':>18} {'Pitjor banda':>18}")
    print("-" * 92)
    for r in reports:
        best_s = f"{WAVELENGTHS[r.best_band_idx]}nm ({r.psnr_per_band[r.best_band_idx]:.2f})"
        worst_s = f"{WAVELENGTHS[r.worst_band_idx]}nm ({r.psnr_per_band[r.worst_band_idx]:.2f})"
        print(f"{r.idx:>3}  {r.name:<24} {r.mean_psnr:>10.2f} {r.mean_sam:>10.2f} {best_s:>18} {worst_s:>18}")
    print("-" * 92)
    best_g_s = f"{WAVELENGTHS[best_g]}nm ({mean_per_band[best_g]:.2f})"
    worst_g_s = f"{WAVELENGTHS[worst_g]}nm ({mean_per_band[worst_g]:.2f})"
    print(
        f"{'ALL':>3}  {'MITJANA GLOBAL':<24} "
        f"{float(np.mean([r.mean_psnr for r in reports])):>10.2f} "
        f"{float(np.mean([r.mean_sam for r in reports])):>10.2f} "
        f"{best_g_s:>18} {worst_g_s:>18}"
    )
    print(f"\nFitxers generats a: {out_dir}\n")


def parse_args() -> argparse.Namespace:
    """Defineix i interpreta els arguments de la linia de comandes."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, help="carpeta de l'execucio amb .hydra/ i test_images/")
    parser.add_argument(
        "--images-dir",
        type=str,
        default="test_images",
        help="subcarpeta d'imatges/cubs de test dins run_dir (ex. test_images_ddim50_linear)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="carpeta de sortida (per defecte: <run_dir>/band_inspection)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="filtra una sola escena per index (ex. 0) o nom parcial (ex. apples)",
    )
    parser.add_argument(
        "--error-scale",
        type=float,
        default=5.0,
        help="factor d'amplificacio del mapa d'error |Ref - Pred| (defecte: 5.0)",
    )
    parser.add_argument(
        "--points",
        nargs="*",
        default=None,
        help="llista opcional de coordenades 'y,x' per a les corbes espectrals (ex. 220,180 310,360)",
    )
    parser.add_argument(
        "--export-bands",
        action="store_true",
        help="exporta tambe els 31 PNGs individuals a resolucio nativa 512x512 per panell",
    )
    parser.add_argument(
        "--no-auto-contrast",
        action="store_true",
        help="desactiva l'auto-contrast per banda i mostra Ref/Pred en escala estricta [0, 1]",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.error_scale <= 0:
        raise ValueError(f"--error-scale ha de ser > 0, rebut {args.error_scale}")

    out_dir = args.out_dir if args.out_dir is not None else args.run_dir / "band_inspection"
    out_dir.mkdir(parents=True, exist_ok=True)

    reports, srf, model_name = load_run_and_test_data(
        args.run_dir, scene_filter=args.scene, images_dir_name=args.images_dir
    )
    auto_contrast = not args.no_auto_contrast

    save_tabular_outputs(reports, args.run_dir, out_dir, args.error_scale)
    render_psnr_per_band_chart(reports, out_dir / "psnr_per_band.png")

    for rep in reports:
        prefix = f"{rep.idx}_{rep.name}"
        render_key_bands(
            rep,
            out_dir / f"{prefix}_key_bands.png",
            args.error_scale,
            auto_contrast,
            model_name=model_name,
        )
        render_all_31_bands(rep, out_dir / f"{prefix}_all_31_bands.png", args.error_scale, auto_contrast)

        _, h, w = rep.gt.shape
        pts = parse_points(args.points, h, w) if args.points else select_diverse_points(rep.gt, n_points=3)
        render_spectra_figure_and_csv(
            rep,
            srf=srf,
            points=pts,
            png_path=out_dir / f"{prefix}_spectra.png",
            csv_path=out_dir / f"{prefix}_spectra.csv",
        )

        if args.export_bands:
            export_individual_bands(
                rep,
                out_dir / f"{prefix}_bands",
                args.error_scale,
                auto_contrast,
            )

    print_summary_table(reports, out_dir)


if __name__ == "__main__":
    main()

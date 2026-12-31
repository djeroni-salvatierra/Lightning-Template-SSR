"""Genera una carpeta comparativa completa (mètriques + resultats visuals) entre diversos models/losses d'SSR.

Aquest script carrega un conjunt d'execucions ja avaluades amb ``src.test`` (amb els seus cubs
``{idx}_out.npy`` i fitxers ``test_metrics_*.json``) i construeix una carpeta autocontinguda
llesta per revisar o compartir:

  - ``README.md``: informe en Markdown amb taula global, millor model per mètrica i resum per escena.
  - ``metriques_globals.csv``: PSNR, SSIM, SAM, ERGAS, MRAE, paràmetres i configuració de cada run.
  - ``metriques_per_escena.csv``: PSNR i SAM per a cadascuna de les escenes de test i cada model.
  - ``psnr_per_band_comparativa.csv``: PSNR (dB) de les 31 bandes (400–700 nm) per a cada model.
  - ``grafics/psnr_per_band_comparativa.png``: totes les corbes PSNR (400–700 nm) superposades.
  - ``grafics/barres_metriques.png``: gràfic comparatiu de barres (PSNR, SAM i MRAE).
  - ``visuals_rgb/<idx>_<escena>_rgb_comparativa.png``: GT vs tots els models en pseudo-RGB.
  - ``visuals_bandes/<idx>_<escena>_bandes_error.png``: bandes clau (GT, prediccions i mapes d'error
    Inferno amb **escala compartida** entre models per a una comparació visual justa).
  - ``espectres/<idx>_<escena>_espectres.png``: corbes espectrals (GT vs tots els models) sobre
    els mateixos 3 píxels representatius de cada escena.

Exemples d'ús:
    python -m src.compare_runs \\
      --out-dir comparisons/ssr_losses \\
      --runs \\
        "SSRLoss=logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr" \\
        "L1=logs/CAVE/x1/2026-12-14/SSRNet/ssr_l1" \\
        "MSE=logs/CAVE/x1/2026-12-14/SSRNet/ssr_mse"

    # També es pot indicar una subcarpeta de test_images específica amb '::' (p. ex. DDPM o linear):
    python -m src.compare_runs \\
      --out-dir comparisons/difusio_linear_vs_cosine \\
      --runs \\
        "Cosine_DDIM=logs/CAVE/x1/2026-12-14/SR3UNet/diff_sr3_x1::test_images" \\
        "Linear_DDIM=logs/CAVE/x1/2026-12-14/SR3UNet/diff_sr3_x1::test_images_ddim50_linear"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw

from src.callbacks.images import to_visual_rgb
from src.data.cave_dataset import load_srf
from src.inspect_bands import (
    POINT_PALETTE,
    WAVELENGTHS,
    _INFERNO_LUT,
    _draw_dashed_polyline,
    _draw_rotated_ylabel,
    _draw_text_anchor,
    _load_font,
    compute_per_band_psnr,
    compute_sam_map,
    select_diverse_points,
)

# Paleta d'alt contrast per diferenciar fins a 10 models/losses en els gràfics.
MODEL_PALETTE: list[tuple[int, int, int]] = [
    (37, 99, 235),    # blau
    (220, 38, 38),    # vermell
    (22, 163, 74),    # verd
    (217, 119, 6),    # ambre
    (147, 51, 234),   # lila
    (8, 145, 178),    # cian
    (219, 39, 119),   # magenta
    (101, 163, 13),   # llima
    (120, 53, 15),    # marró
    (71, 85, 105),    # pissarra
]

DEFAULT_BANDS_NM: list[int] = [420, 540, 660, 700]


@dataclass
class RunSpec:
    """Especificació d'una execució a comparar passada per CLI."""

    label: str
    run_dir: Path
    images_subdir: str = "test_images"
    metrics_file: str | None = None


@dataclass
class LoadedRun:
    """Dades carregades i mètriques calculades per a un model/loss."""

    label: str
    run_dir: Path
    images_dir: Path
    model_name: str
    params: int
    epochs: int | None
    loss_desc: str
    preds: list[np.ndarray]          # llista de (31, H, W) float32 en [0, 1]
    psnr_per_scene_band: np.ndarray  # (N_scenes, 31) float64
    psnr_per_scene: np.ndarray       # (N_scenes,) float64
    sam_per_scene: np.ndarray        # (N_scenes,) float64
    mean_psnr_per_band: np.ndarray   # (31,) float64
    global_metrics: dict[str, float | None]  # PSNR, SSIM, SAM, ERGAS, MRAE
    metrics_source: str


def parse_run_spec(raw: str) -> RunSpec:
    """Interpreta 'Etiqueta=ruta/execucio[::test_images_subdir[::metrics.json]]'."""
    if "=" in raw:
        label, rest = raw.split("=", 1)
        label = label.strip()
    else:
        rest = raw.strip()
        label = Path(rest.split("::", 1)[0]).name

    parts = rest.split("::")
    run_dir = Path(parts[0].strip())
    images_subdir = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else "test_images"
    metrics_file = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
    return RunSpec(label=label, run_dir=run_dir, images_subdir=images_subdir, metrics_file=metrics_file)


def _describe_loss_and_config(cfg: DictConfig, images_subdir: str) -> str:
    """Genera una descripció curta i llegible de la funció de pèrdua (i esquema de difusió si escau)."""
    loss_cfg = cfg.get("loss")
    target = str(loss_cfg.get("_target_", "unknown")) if loss_cfg is not None else "unknown"
    short_target = target.split(".")[-1]

    if short_target == "SSRLoss" and loss_cfg is not None:
        w_c = float(loss_cfg.get("w_charb", 1.0))
        w_s = float(loss_cfg.get("w_sam", 0.0))
        w_r = float(loss_cfg.get("w_srf", 0.0))
        desc = f"SSRLoss(charb={w_c:g}, sam={w_s:g}, srf={w_r:g})"
    else:
        desc = short_target

    light = cfg.get("lightning")
    if light is not None:
        sched = str(light.get("beta_schedule", "cosine"))
        ptype = str(light.get("prediction_type", "eps"))
        if images_subdir.startswith("test_images_"):
            tag = images_subdir[len("test_images_") :]
            desc = f"Diff {desc} [{ptype}, {tag}]"
        else:
            sampler = str(light.get("test_sampler", "ddim"))
            desc = f"Diff {desc} [{ptype}, {sched}, {sampler}]"

    return desc


def _find_metrics_json(run_dir: Path, images_subdir: str, explicit_file: str | None) -> Path | None:
    """Localitza el fitxer ``test_metrics_*.json`` més coherent amb ``images_subdir``."""
    if explicit_file is not None:
        p = Path(explicit_file)
        return p if p.is_absolute() else run_dir / p

    if images_subdir.startswith("test_images_"):
        tag = images_subdir[len("test_images_") :]
        for candidate in (
            run_dir / f"test_metrics_best_{tag}.json",
            run_dir / f"test_metrics_last_{tag}.json",
        ):
            if candidate.is_file():
                return candidate

    for candidate in (
        run_dir / "test_metrics_best.json",
        run_dir / "test_metrics_best_ddim50.json",
        run_dir / "test_metrics_best_ddpm.json",
    ):
        if candidate.is_file():
            return candidate

    matches = sorted(run_dir.glob("test_metrics_*.json"))
    return matches[0] if matches else None


def _read_json_metrics(metrics_path: Path | None) -> tuple[dict[str, float | None], str]:
    """Llegeix PSNR/SSIM/SAM/ERGAS/MRAE d'un ``test_metrics_*.json``."""
    out: dict[str, float | None] = {k: None for k in ("PSNR", "SSIM", "SAM", "ERGAS", "MRAE")}
    if metrics_path is None or not metrics_path.is_file():
        return out, "calculat des de .npy"

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    raw = data.get("metrics", {})
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if isinstance(raw, dict):
        for key in out:
            for k_raw, v_raw in raw.items():
                if k_raw == key or k_raw.startswith(f"{key}/"):
                    out[key] = float(v_raw)
                    break
    return out, metrics_path.name


def _cube_to_rgb_uint8(cube: np.ndarray, srf: torch.Tensor | None) -> np.ndarray:
    """Converteix un cub (31, H, W) float32 [0, 1] a imatge RGB uint8 (H, W, 3)."""
    t = torch.from_numpy(cube).unsqueeze(0)
    rgb = to_visual_rgb(t, srf).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _gray_to_rgb_uint8(band: np.ndarray, vmax: float) -> np.ndarray:
    """Converteix una banda 2D [0, vmax] a gris RGB uint8 (H, W, 3)."""
    norm = np.clip(band / max(vmax, 1e-6), 0.0, 1.0)
    u8 = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _err_to_inferno_uint8(err: np.ndarray, vmax_err: float) -> np.ndarray:
    """Converteix un mapa d'error 2D >= 0 a RGB uint8 amb paleta Inferno sobre escala compartida."""
    norm = np.clip(err / max(vmax_err, 1e-6), 0.0, 1.0)
    idx = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return _INFERNO_LUT[idx]


def _nice_ticks(ymin: float, ymax: float, n_ticks: int = 5) -> list[float]:
    """Calcula marques d'eix llegibles dins [ymin, ymax]."""
    span = max(ymax - ymin, 1e-6)
    raw_step = span / max(n_ticks - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = raw_step / mag
    for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
        if step <= nice:
            step = nice * mag
            break
    start = math.floor(ymin / step) * step
    ticks: list[float] = []
    val = start
    while val <= ymax + 0.5 * step:
        if val >= ymin - 1e-9:
            ticks.append(val)
        val += step
    return ticks if len(ticks) >= 2 else list(np.linspace(ymin, ymax, n_ticks))


def load_all_runs(specs: list[RunSpec]) -> tuple[list[LoadedRun], list[str], np.ndarray, torch.Tensor | None]:
    """Carrega el GT de test de CAVE una sola vegada i totes les prediccions dels models indicats."""
    if not specs:
        raise ValueError("Cal especificar almenys una execució amb --runs.")

    load_dotenv()

    first_cfg_path = specs[0].run_dir / ".hydra" / "config.yaml"
    if not first_cfg_path.is_file():
        raise FileNotFoundError(f"No s'ha trobat {first_cfg_path}")
    first_cfg = OmegaConf.load(first_cfg_path)

    dm = instantiate(first_cfg.dataset.datamodule)
    dm.setup("test")
    test_set = dm.test_set
    scene_names: list[str] = list(test_set.names)
    gt_all: np.ndarray = test_set.gt.detach().cpu().numpy().astype(np.float32)

    srf_path = first_cfg.dataset.get("srf_path")
    srf = load_srf(srf_path) if srf_path else None

    loaded_runs: list[LoadedRun] = []
    for spec in specs:
        cfg_path = spec.run_dir / ".hydra" / "config.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"No s'ha trobat la configuració Hydra a {cfg_path}")
        cfg = OmegaConf.load(cfg_path)

        model_name = str(cfg.model.get("name", "Model")) if "model" in cfg else "Model"
        net = instantiate(cfg.model.net)
        params = int(sum(p.numel() for p in net.parameters()))
        del net

        trainer_cfg = cfg.get("trainer")
        epochs = int(trainer_cfg.get("max_epochs")) if (trainer_cfg and trainer_cfg.get("max_epochs")) else None
        loss_desc = _describe_loss_and_config(cfg, spec.images_subdir)

        images_dir = Path(spec.images_subdir)
        if not images_dir.is_absolute():
            images_dir = spec.run_dir / images_dir

        preds: list[np.ndarray] = []
        psnr_mat = np.zeros((len(scene_names), len(WAVELENGTHS)), dtype=np.float64)
        sam_vec = np.zeros((len(scene_names),), dtype=np.float64)

        for idx in range(len(scene_names)):
            pred_path = images_dir / f"{idx}_out.npy"
            if not pred_path.is_file():
                raise FileNotFoundError(
                    f"Falta {pred_path} per a '{spec.label}'. Executa abans: python -m src.test {spec.run_dir}"
                )
            pred = np.clip(np.load(pred_path).astype(np.float32), 0.0, 1.0)
            if pred.shape != gt_all[idx].shape:
                raise ValueError(
                    f"Forma incompatible a {pred_path}: {pred.shape} vs GT {gt_all[idx].shape}"
                )
            preds.append(pred)
            psnr_mat[idx] = compute_per_band_psnr(pred, gt_all[idx])
            sam_vec[idx] = float(compute_sam_map(pred, gt_all[idx]).mean())

        psnr_scene = psnr_mat.mean(axis=1)
        mean_band = psnr_mat.mean(axis=0)

        metrics_path = _find_metrics_json(spec.run_dir, spec.images_subdir, spec.metrics_file)
        global_metrics, metrics_source = _read_json_metrics(metrics_path)
        if global_metrics["PSNR"] is None:
            global_metrics["PSNR"] = float(psnr_scene.mean())
        if global_metrics["SAM"] is None:
            global_metrics["SAM"] = float(sam_vec.mean())

        loaded_runs.append(
            LoadedRun(
                label=spec.label,
                run_dir=spec.run_dir,
                images_dir=images_dir,
                model_name=model_name,
                params=params,
                epochs=epochs,
                loss_desc=loss_desc,
                preds=preds,
                psnr_per_scene_band=psnr_mat,
                psnr_per_scene=psnr_scene,
                sam_per_scene=sam_vec,
                mean_psnr_per_band=mean_band,
                global_metrics=global_metrics,
                metrics_source=metrics_source,
            )
        )

    return loaded_runs, scene_names, gt_all, srf


def render_psnr_per_band_comparison(runs: list[LoadedRun], title: str, out_path: Path) -> None:
    """Dibuixa el gràfic de PSNR per longitud d'ona (400–700 nm) amb tots els models superposats."""
    w, h = 1360, 720
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14, bold=False)
    f_axis = _load_font(15, bold=True)
    f_tick = _load_font(13, bold=False)
    f_leg = _load_font(13, bold=True)

    _draw_text_anchor(draw, (w // 2, 24), title, f_title, fill=(17, 24, 39), anchor="mt")
    _draw_text_anchor(
        draw,
        (w // 2, 54),
        "PSNR mitjà per banda espectral sobre les 6 escenes de test de CAVE (400 – 700 nm)",
        f_sub,
        fill=(75, 85, 99),
        anchor="mt",
    )

    # Àrea del gràfic deixant espai a la dreta per a la llegenda.
    pl_l, pl_r = 95, w - 270
    pl_t, pl_b = 92, h - 78
    pw, ph = pl_r - pl_l, pl_b - pl_t

    all_vals = np.concatenate([r.mean_psnr_per_band for r in runs])
    ymin_raw, ymax_raw = float(all_vals.min()), float(all_vals.max())
    pad = max((ymax_raw - ymin_raw) * 0.12, 0.8)
    ymin = math.floor((ymin_raw - pad) * 2.0) / 2.0
    ymax = math.ceil((ymax_raw + pad) * 2.0) / 2.0
    yticks = _nice_ticks(ymin, ymax, n_ticks=6)
    ymin, ymax = min(ymin, yticks[0]), max(ymax, yticks[-1])

    def xy(wl_idx: int, val: float) -> tuple[float, float]:
        x = pl_l + (wl_idx / (len(WAVELENGTHS) - 1)) * pw
        y = pl_b - ((val - ymin) / max(ymax - ymin, 1e-6)) * ph
        return (x, y)

    # Graella de fons.
    draw.rectangle([pl_l, pl_t, pl_r, pl_b], fill=(249, 250, 251), outline=(156, 163, 175), width=1)
    for yt in yticks:
        _, py = xy(0, yt)
        draw.line([(pl_l, py), (pl_r, py)], fill=(229, 231, 235), width=1)
        _draw_text_anchor(draw, (pl_l - 10, py), f"{yt:.1f}", f_tick, fill=(55, 65, 81), anchor="rm")

    for i in range(0, len(WAVELENGTHS), 5):
        px, _ = xy(i, ymin)
        draw.line([(px, pl_t), (px, pl_b)], fill=(229, 231, 235), width=1)
        _draw_text_anchor(draw, (px, pl_b + 10), f"{WAVELENGTHS[i]}", f_tick, fill=(55, 65, 81), anchor="mt")

    # Corbes de cada model.
    for r_idx, run in enumerate(runs):
        color = MODEL_PALETTE[r_idx % len(MODEL_PALETTE)]
        pts = [xy(i, float(run.mean_psnr_per_band[i])) for i in range(len(WAVELENGTHS))]
        draw.line(pts, fill=color, width=3)
        for px, py in pts:
            draw.ellipse([px - 3.5, py - 3.5, px + 3.5, py + 3.5], fill=color, outline=(255, 255, 255), width=1)

    # Eixos.
    draw.rectangle([pl_l, pl_t, pl_r, pl_b], outline=(55, 65, 81), width=2)
    _draw_text_anchor(draw, ((pl_l + pl_r) // 2, h - 26), "Longitud d'ona (nm)", f_axis, anchor="mb")
    _draw_rotated_ylabel(canvas, (30, (pl_t + pl_b) // 2), "PSNR (dB)", f_axis)

    # Llegenda lateral.
    leg_x = pl_r + 22
    leg_y = pl_t + 8
    _draw_text_anchor(draw, (leg_x, leg_y), "Models (PSNR mitjà)", f_leg, fill=(17, 24, 39), anchor="lt")
    leg_y += 28
    for r_idx, run in enumerate(runs):
        color = MODEL_PALETTE[r_idx % len(MODEL_PALETTE)]
        mean_val = float(run.mean_psnr_per_band.mean())
        draw.line([(leg_x, leg_y + 8), (leg_x + 26, leg_y + 8)], fill=color, width=4)
        draw.ellipse([leg_x + 9, leg_y + 4, leg_x + 17, leg_y + 12], fill=color)
        _draw_text_anchor(draw, (leg_x + 34, leg_y), run.label, f_leg, fill=(17, 24, 39), anchor="lt")
        _draw_text_anchor(
            draw,
            (leg_x + 34, leg_y + 17),
            f"{mean_val:.2f} dB  |  SAM {float(run.sam_per_scene.mean()):.2f}°",
            f_tick,
            fill=(75, 85, 99),
            anchor="lt",
        )
        leg_y += 44

    canvas.save(out_path)


def render_metrics_bar_chart(runs: list[LoadedRun], title: str, out_path: Path) -> None:
    """Dibuixa 3 panells de barres comparant PSNR (↑), SAM (↓) i MRAE (↓) o SSIM (↑)."""
    has_mrae = all(r.global_metrics.get("MRAE") is not None for r in runs)
    panels = [
        ("PSNR (dB) ↑", "PSNR", True, "{:.2f}"),
        ("SAM (°) ↓", "SAM", False, "{:.2f}°"),
        ("MRAE ↓", "MRAE", False, "{:.4f}") if has_mrae else ("SSIM ↑", "SSIM", True, "{:.4f}"),
    ]

    w, h = 1440, 540
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(22, bold=True)
    f_panel = _load_font(16, bold=True)
    f_val = _load_font(13, bold=True)
    f_tick = _load_font(12, bold=False)

    _draw_text_anchor(draw, (w // 2, 20), title, f_title, fill=(17, 24, 39), anchor="mt")

    margin_l = 64
    margin_r = 28
    gap = 64
    panel_w = (w - margin_l - margin_r - 2 * gap) // 3
    top_y = 78
    bot_y = h - 108
    bar_h_total = bot_y - top_y

    for p_idx, (p_title, key, higher_is_better, fmt) in enumerate(panels):
        px0 = margin_l + p_idx * (panel_w + gap)
        px1 = px0 + panel_w

        _draw_text_anchor(draw, ((px0 + px1) // 2, top_y - 12), p_title, f_panel, fill=(17, 24, 39), anchor="mb")
        draw.rectangle([px0, top_y, px1, bot_y], fill=(249, 250, 251), outline=(156, 163, 175), width=1)

        vals = [float(r.global_metrics[key]) if r.global_metrics.get(key) is not None else 0.0 for r in runs]
        best_idx = int(np.argmax(vals) if higher_is_better else np.argmin(vals))

        vmin_raw, vmax_raw = min(vals), max(vals)
        # Zoom intel·ligent per a PSNR/SSIM si tots els valors són propers (p. ex. 37–39 dB),
        # però des de 0 si hi ha molta diferència (p. ex. 6 dB vs 38 dB).
        if key in ("PSNR", "SSIM") and vmin_raw > 0 and (vmax_raw - vmin_raw) < 0.25 * vmax_raw:
            ymin = max(0.0, vmin_raw - max((vmax_raw - vmin_raw) * 0.6, 0.5 if key == "PSNR" else 0.01))
        else:
            ymin = 0.0
        ymax = vmax_raw + max((vmax_raw - ymin) * 0.18, 1e-4)

        tick_fmt = "{:.1f}" if key in ("PSNR", "SAM") else "{:.2f}"
        for yt in _nice_ticks(ymin, ymax, n_ticks=4):
            y_pos = bot_y - ((yt - ymin) / max(ymax - ymin, 1e-6)) * bar_h_total
            if top_y <= y_pos <= bot_y:
                draw.line([(px0, y_pos), (px1, y_pos)], fill=(229, 231, 235), width=1)
                _draw_text_anchor(draw, (px0 - 6, y_pos), tick_fmt.format(yt), f_tick, fill=(75, 85, 99), anchor="rm")

        n = len(runs)
        slot_w = (panel_w - 24) / max(n, 1)
        bar_w = min(slot_w * 0.62, 62.0)

        for i, (run, val) in enumerate(zip(runs, vals)):
            cx = px0 + 12 + (i + 0.5) * slot_w
            bx0 = cx - bar_w / 2
            bx1 = cx + bar_w / 2
            by0 = bot_y - ((val - ymin) / max(ymax - ymin, 1e-6)) * bar_h_total
            color = MODEL_PALETTE[i % len(MODEL_PALETTE)]

            draw.rectangle([bx0, by0, bx1, bot_y], fill=color, outline=(17, 24, 39) if i == best_idx else color, width=3 if i == best_idx else 1)
            val_str = fmt.format(val) + (" ★" if i == best_idx else "")
            _draw_text_anchor(draw, (cx, by0 - 6), val_str, f_val, fill=(17, 24, 39), anchor="mb")

            # Etiqueta en 1 o 2 línies sota la barra.
            lbl = run.label
            if len(lbl) > 12 and "_" in lbl:
                parts = lbl.split("_", 1)
                _draw_text_anchor(draw, (cx, bot_y + 12), parts[0], f_tick, fill=(31, 41, 55), anchor="mt")
                _draw_text_anchor(draw, (cx, bot_y + 28), parts[1], f_tick, fill=(31, 41, 55), anchor="mt")
            else:
                _draw_text_anchor(draw, (cx, bot_y + 14), lbl[:16], f_tick, fill=(31, 41, 55), anchor="mt")

        draw.rectangle([px0, top_y, px1, bot_y], outline=(55, 65, 81), width=2)

    _draw_text_anchor(
        draw,
        (w // 2, h - 18),
        "★ indica el millor resultat en cada mètrica sobre el conjunt de test de CAVE",
        f_tick,
        fill=(107, 114, 128),
        anchor="mb",
    )
    canvas.save(out_path)


def render_scene_rgb_comparison(
    scene_idx: int,
    scene_name: str,
    gt: np.ndarray,
    runs: list[LoadedRun],
    srf: torch.Tensor | None,
    out_path: Path,
) -> None:
    """Genera la comparativa visual pseudo-RGB: GT + tots els models amb PSNR i SAM al títol."""
    tile = 300
    pad = 16
    hdr_h = 46
    top_banner = 52

    panels: list[tuple[str, str, np.ndarray, tuple[int, int, int]]] = [
        ("GT (Referència)", "Real (SRF CAVE, γ=2.2)", _cube_to_rgb_uint8(gt, srf), (17, 24, 39))
    ]
    best_psnr = max(float(r.psnr_per_scene[scene_idx]) for r in runs)
    for r_idx, run in enumerate(runs):
        psnr_v = float(run.psnr_per_scene[scene_idx])
        sam_v = float(run.sam_per_scene[scene_idx])
        star = " ★" if abs(psnr_v - best_psnr) < 1e-6 else ""
        panels.append(
            (
                f"{run.label}{star}",
                f"PSNR {psnr_v:.2f} dB  |  SAM {sam_v:.2f}°",
                _cube_to_rgb_uint8(run.preds[scene_idx], srf),
                MODEL_PALETTE[r_idx % len(MODEL_PALETTE)],
            )
        )

    n_panels = len(panels)
    ncols = n_panels if n_panels <= 4 else math.ceil(n_panels / 2)
    nrows = math.ceil(n_panels / ncols)

    w = pad + ncols * (tile + pad)
    h = top_banner + pad + nrows * (tile + hdr_h + pad)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_lbl = _load_font(15, bold=True)
    f_sub = _load_font(13, bold=False)

    _draw_text_anchor(
        draw,
        (w // 2, 16),
        f"Escena {scene_idx}: {scene_name} — Comparativa pseudo-RGB",
        f_title,
        fill=(17, 24, 39),
        anchor="mt",
    )

    for i, (lbl, sub, rgb_arr, accent) in enumerate(panels):
        row, col = divmod(i, ncols)
        x0 = pad + col * (tile + pad)
        y0 = top_banner + pad + row * (tile + hdr_h + pad)

        draw.rectangle([x0, y0, x0 + tile, y0 + 4], fill=accent)
        _draw_text_anchor(draw, (x0 + tile // 2, y0 + 10), lbl, f_lbl, fill=(17, 24, 39), anchor="mt")
        _draw_text_anchor(draw, (x0 + tile // 2, y0 + 29), sub, f_sub, fill=(75, 85, 99), anchor="mt")

        img = Image.fromarray(rgb_arr).resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(img, (x0, y0 + hdr_h))
        draw.rectangle([x0, y0 + hdr_h, x0 + tile, y0 + hdr_h + tile], outline=(156, 163, 175), width=1)

    canvas.save(out_path)


def render_scene_bands_comparison(
    scene_idx: int,
    scene_name: str,
    gt: np.ndarray,
    runs: list[LoadedRun],
    band_wavelengths: list[int],
    error_scale: float | None,
    out_path: Path,
) -> None:
    """Graella per bandes clau: Fila A = GT + Preds (mateix contrast); Fila B = Error Inferno (mateixa escala!)."""
    band_indices = [WAVELENGTHS.index(wl) for wl in band_wavelengths]

    n_cols = 1 + len(runs)  # Col 0 = GT / Colorbar; Cols 1..N = models
    tile = 210 if n_cols <= 6 else 180
    pad = 12
    left_margin = 92
    top_banner = 100
    band_block_h = 28 + tile + 8 + tile + 20

    w = left_margin + pad + n_cols * (tile + pad)
    h = top_banner + len(band_indices) * band_block_h + 16
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_col = _load_font(14, bold=True)
    f_band = _load_font(15, bold=True)
    f_small = _load_font(12, bold=False)

    _draw_text_anchor(
        draw,
        (w // 2, 16),
        f"Escena {scene_idx}: {scene_name} — Bandes clau i mapes d'error (escala compartida)",
        f_title,
        fill=(17, 24, 39),
        anchor="mt",
    )
    _draw_text_anchor(
        draw,
        (w // 2, 43),
        "Fila superior: reconstrucció (mateix contrast que GT)  |  Fila inferior: |GT − Pred| Inferno amb escala idèntica entre models",
        f_sub,
        fill=(75, 85, 99),
        anchor="mt",
    )

    # Capçaleres de columna.
    col_headers = [("GT (Ref)", (17, 24, 39))] + [
        (r.label, MODEL_PALETTE[i % len(MODEL_PALETTE)]) for i, r in enumerate(runs)
    ]
    for c_idx, (c_lbl, accent) in enumerate(col_headers):
        cx = left_margin + pad + c_idx * (tile + pad) + tile // 2
        draw.rectangle([cx - tile // 2, top_banner - 24, cx + tile // 2, top_banner - 20], fill=accent)
        _draw_text_anchor(draw, (cx, top_banner - 16), c_lbl[:18], f_col, fill=(17, 24, 39), anchor="mt")

    for b_row, b_idx in enumerate(band_indices):
        wl = WAVELENGTHS[b_idx]
        y_block = top_banner + b_row * band_block_h
        y_pred = y_block + 24
        y_err = y_pred + tile + 8

        gt_band = gt[b_idx]
        vmax_gt = max(float(np.percentile(gt_band, 99.5)), 0.05)

        errs = [np.abs(gt_band - run.preds[scene_idx][b_idx]) for run in runs]
        if error_scale is not None:
            vmax_err = 1.0 / max(error_scale, 1e-6)
        else:
            # Mateixa escala d'error per a tots els models d'aquesta banda (percentil 99 global).
            stacked = np.stack(errs, axis=0)
            vmax_err = float(np.clip(np.percentile(stacked, 99.0), 0.02, 1.0))

        # Etiqueta lateral de la longitud d'ona.
        _draw_text_anchor(draw, (left_margin // 2, y_pred + tile // 2 - 10), f"{wl} nm", f_band, fill=(17, 24, 39), anchor="mm")
        _draw_text_anchor(draw, (left_margin // 2, y_pred + tile // 2 + 12), f"Banda {b_idx + 1}", f_small, fill=(107, 114, 128), anchor="mm")
        _draw_text_anchor(draw, (left_margin // 2, y_err + tile // 2), "Error\nInferno", f_small, fill=(107, 114, 128), anchor="mm")

        # Columna 0: GT a dalt, barra de color Inferno amb escala compartida a baix.
        x0_gt = left_margin + pad
        gt_img = Image.fromarray(_gray_to_rgb_uint8(gt_band, vmax_gt)).resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(gt_img, (x0_gt, y_pred))
        draw.rectangle([x0_gt, y_pred, x0_gt + tile, y_pred + tile], outline=(107, 114, 128), width=1)
        _draw_text_anchor(draw, (x0_gt + tile // 2, y_pred - 4), f"vmax={vmax_gt:.2f}", f_small, fill=(75, 85, 99), anchor="mb")

        # Caixa de colorbar a la cel·la inferior-esquerra.
        draw.rectangle([x0_gt, y_err, x0_gt + tile, y_err + tile], fill=(249, 250, 251), outline=(209, 213, 219), width=1)
        bar_w = tile - 28
        bar_h = 22
        bar_x = x0_gt + 14
        bar_y = y_err + tile // 2 - 12
        grad = np.linspace(0, 255, bar_w).round().astype(np.uint8)
        bar_rgb = np.tile(_INFERNO_LUT[grad][None, :, :], (bar_h, 1, 1))
        canvas.paste(Image.fromarray(bar_rgb), (bar_x, bar_y))
        draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], outline=(75, 85, 99), width=1)
        _draw_text_anchor(draw, (x0_gt + tile // 2, bar_y - 12), "Escala d'error compartida", f_small, fill=(31, 41, 55), anchor="mb")
        _draw_text_anchor(draw, (bar_x, bar_y + bar_h + 6), "0.00", f_small, fill=(55, 65, 81), anchor="lt")
        _draw_text_anchor(draw, (bar_x + bar_w, bar_y + bar_h + 6), f"≥ {vmax_err:.3f}", f_small, fill=(55, 65, 81), anchor="rt")

        # Columnes 1..N: Predicció i error de cada model.
        band_psnrs = [float(r.psnr_per_scene_band[scene_idx, b_idx]) for r in runs]
        best_b_psnr = max(band_psnrs)
        for m_idx, (run, err_map, b_psnr) in enumerate(zip(runs, errs, band_psnrs)):
            xm = left_margin + pad + (m_idx + 1) * (tile + pad)
            pred_img = Image.fromarray(_gray_to_rgb_uint8(run.preds[scene_idx][b_idx], vmax_gt)).resize(
                (tile, tile), Image.Resampling.BILINEAR
            )
            err_img = Image.fromarray(_err_to_inferno_uint8(err_map, vmax_err)).resize(
                (tile, tile), Image.Resampling.BILINEAR
            )
            canvas.paste(pred_img, (xm, y_pred))
            canvas.paste(err_img, (xm, y_err))
            is_best = abs(b_psnr - best_b_psnr) < 1e-6
            draw.rectangle([xm, y_pred, xm + tile, y_pred + tile], outline=(37, 99, 235) if is_best else (156, 163, 175), width=2 if is_best else 1)
            draw.rectangle([xm, y_err, xm + tile, y_err + tile], outline=(156, 163, 175), width=1)
            _draw_text_anchor(
                draw,
                (xm + tile // 2, y_pred - 4),
                f"{b_psnr:.2f} dB{' ★' if is_best else ''} | MAE {float(err_map.mean()):.4f}",
                f_small,
                fill=(17, 24, 39) if is_best else (75, 85, 99),
                anchor="mb",
            )

    canvas.save(out_path)


def render_scene_spectra_comparison(
    scene_idx: int,
    scene_name: str,
    gt: np.ndarray,
    runs: list[LoadedRun],
    srf: torch.Tensor | None,
    out_path: Path,
) -> None:
    """Dibuixa GT pseudo-RGB amb 3 píxels marcats i 3 subgràfics amb GT vs totes les losses."""
    points = select_diverse_points(gt, n_points=3)
    _, h_img, w_img = gt.shape

    w, h = 1400, 860
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_lbl = _load_font(14, bold=True)
    f_tick = _load_font(12, bold=False)

    _draw_text_anchor(
        draw,
        (w // 2, 16),
        f"Escena {scene_idx}: {scene_name} — Signatures espectrals comparades (400 – 700 nm)",
        f_title,
        fill=(17, 24, 39),
        anchor="mt",
    )

    # Llegenda horitzontal superior (GT + models) amb amplada mesurada exactament.
    leg_items: list[tuple[str, tuple[int, int, int], bool]] = [("GT (Real)", (17, 24, 39), False)] + [
        (r.label, MODEL_PALETTE[i % len(MODEL_PALETTE)], True) for i, r in enumerate(runs)
    ]
    leg_y = 54
    item_widths = [int(draw.textbbox((0, 0), lbl, font=f_lbl)[2]) + 56 for lbl, _, _ in leg_items]
    total_leg_w = sum(item_widths)
    cur_x = max(30, (w - total_leg_w) // 2)
    for (lbl, color, dashed), item_w in zip(leg_items, item_widths):
        if dashed:
            _draw_dashed_polyline(draw, [(cur_x, leg_y + 7), (cur_x + 26, leg_y + 7)], color=color, width=3, dash_len=7, gap_len=4)
        else:
            draw.line([(cur_x, leg_y + 7), (cur_x + 26, leg_y + 7)], fill=color, width=4)
        _draw_text_anchor(draw, (cur_x + 32, leg_y), lbl, f_lbl, fill=(31, 41, 55), anchor="lt")
        cur_x += item_w

    # Panell esquerre: imatge pseudo-RGB del GT amb els 3 punts P1..P3 marcats.
    rgb_tile = 440
    rx0, ry0 = 32, 110
    rgb_img = Image.fromarray(_cube_to_rgb_uint8(gt, srf)).resize((rgb_tile, rgb_tile), Image.Resampling.BILINEAR)
    canvas.paste(rgb_img, (rx0, ry0))
    draw.rectangle([rx0, ry0, rx0 + rgb_tile, ry0 + rgb_tile], outline=(55, 65, 81), width=2)
    _draw_text_anchor(draw, (rx0 + rgb_tile // 2, ry0 - 8), "GT pseudo-RGB (píxels mostrejats)", f_lbl, anchor="mb")

    for p_idx, (py, px) in enumerate(points):
        col = POINT_PALETTE[p_idx % len(POINT_PALETTE)]
        sx = rx0 + (px / max(w_img - 1, 1)) * rgb_tile
        sy = ry0 + (py / max(h_img - 1, 1)) * rgb_tile
        draw.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], outline=(255, 255, 255), width=4)
        draw.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], outline=col, width=3)
        draw.rectangle([sx + 10, sy - 11, sx + 40, sy + 9], fill=(255, 255, 255), outline=col, width=2)
        _draw_text_anchor(draw, (sx + 25, sy - 1), f"P{p_idx + 1}", f_lbl, fill=col, anchor="mm")

    # Resum de SAM dels 3 punts sota la imatge RGB.
    info_y = ry0 + rgb_tile + 20
    _draw_text_anchor(draw, (rx0, info_y), "Coordenades (y, x) dels píxels seleccionats:", f_lbl, fill=(17, 24, 39), anchor="lt")
    for p_idx, (py, px) in enumerate(points):
        col = POINT_PALETTE[p_idx % len(POINT_PALETTE)]
        _draw_text_anchor(
            draw,
            (rx0 + 12, info_y + 24 + p_idx * 22),
            f"● P{p_idx + 1}: ({py}, {px})  — reflectància mitjana GT: {float(gt[:, py, px].mean()):.3f}",
            f_sub,
            fill=col,
            anchor="lt",
        )

    # Panells drets: 3 gràfics espectrals apilats (P1, P2, P3).
    px_l, px_r = rx0 + rgb_tile + 82, w - 34
    plot_h = 205
    plot_gap = 46

    for p_idx, (py, px) in enumerate(points):
        p_col = POINT_PALETTE[p_idx % len(POINT_PALETTE)]
        pt_t = 104 + p_idx * (plot_h + plot_gap)
        pt_b = pt_t + plot_h
        pw = px_r - px_l

        gt_spec = gt[:, py, px].astype(np.float64)
        pred_specs = [r.preds[scene_idx][:, py, px].astype(np.float64) for r in runs]
        vmax = max(float(gt_spec.max()), max(float(s.max()) for s in pred_specs), 0.1) * 1.12
        vmax = min(max(vmax, 0.2), 1.05)

        draw.rectangle([px_l, pt_t, px_r, pt_b], fill=(249, 250, 251), outline=(156, 163, 175), width=1)
        _draw_text_anchor(draw, (px_l, pt_t - 6), f"P{p_idx + 1} ({py}, {px})", f_lbl, fill=p_col, anchor="lb")

        def sxy(i_wl: int, val: float) -> tuple[float, float]:
            return (
                px_l + (i_wl / (len(WAVELENGTHS) - 1)) * pw,
                pt_b - (max(0.0, min(val, vmax)) / vmax) * plot_h,
            )

        for yt in _nice_ticks(0.0, vmax, n_ticks=4):
            _, y_pos = sxy(0, yt)
            if pt_t <= y_pos <= pt_b:
                draw.line([(px_l, y_pos), (px_r, y_pos)], fill=(229, 231, 235), width=1)
                _draw_text_anchor(draw, (px_l - 8, y_pos), f"{yt:.2f}", f_tick, fill=(75, 85, 99), anchor="rm")

        for i_wl in range(0, len(WAVELENGTHS), 5):
            x_pos, _ = sxy(i_wl, 0.0)
            draw.line([(x_pos, pt_t), (x_pos, pt_b)], fill=(229, 231, 235), width=1)
            if p_idx == len(points) - 1:
                _draw_text_anchor(draw, (x_pos, pt_b + 8), f"{WAVELENGTHS[i_wl]} nm", f_tick, fill=(55, 65, 81), anchor="mt")

        # Dibuixem primer GT en negre sòlid i després les prediccions en línia discontínua.
        gt_pts = [sxy(i, float(gt_spec[i])) for i in range(len(WAVELENGTHS))]
        draw.line(gt_pts, fill=(17, 24, 39), width=3)

        for m_idx, spec in enumerate(pred_specs):
            m_col = MODEL_PALETTE[m_idx % len(MODEL_PALETTE)]
            m_pts = [sxy(i, float(spec[i])) for i in range(len(WAVELENGTHS))]
            _draw_dashed_polyline(draw, m_pts, color=m_col, width=2, dash_len=7.0, gap_len=4.0)

        draw.rectangle([px_l, pt_t, px_r, pt_b], outline=(55, 65, 81), width=1)

    _draw_rotated_ylabel(canvas, (rx0 + rgb_tile + 28, 430), "Reflectància [0, 1]", f_lbl)
    canvas.save(out_path)


def save_csv_and_readme(
    runs: list[LoadedRun],
    scene_names: list[str],
    title: str,
    out_dir: Path,
) -> None:
    """Escriu les taules CSV i l'informe ``README.md`` autocontingut."""
    # 1. metriques_globals.csv
    with (out_dir / "metriques_globals.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "label", "model", "params", "epochs", "loss_config",
            "PSNR_dB", "SSIM", "SAM_deg", "ERGAS", "MRAE",
            "best_band_nm", "best_band_psnr_db", "worst_band_nm", "worst_band_psnr_db",
            "metrics_source", "run_dir",
        ])
        for r in runs:
            b_idx = int(np.argmax(r.mean_psnr_per_band))
            w_idx = int(np.argmin(r.mean_psnr_per_band))
            gm = r.global_metrics
            writer.writerow([
                r.label,
                r.model_name,
                r.params,
                r.epochs if r.epochs is not None else "",
                r.loss_desc,
                f"{gm['PSNR']:.4f}" if gm["PSNR"] is not None else "",
                f"{gm['SSIM']:.5f}" if gm["SSIM"] is not None else "",
                f"{gm['SAM']:.4f}" if gm["SAM"] is not None else "",
                f"{gm['ERGAS']:.4f}" if gm["ERGAS"] is not None else "",
                f"{gm['MRAE']:.5f}" if gm["MRAE"] is not None else "",
                WAVELENGTHS[b_idx],
                f"{r.mean_psnr_per_band[b_idx]:.4f}",
                WAVELENGTHS[w_idx],
                f"{r.mean_psnr_per_band[w_idx]:.4f}",
                r.metrics_source,
                str(r.run_dir),
            ])

    # 2. metriques_per_escena.csv
    with (out_dir / "metriques_per_escena.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_idx", "scene_name", "label", "PSNR_dB", "SAM_deg"])
        for s_idx, s_name in enumerate(scene_names):
            for r in runs:
                writer.writerow([
                    s_idx, s_name, r.label,
                    f"{r.psnr_per_scene[s_idx]:.4f}",
                    f"{r.sam_per_scene[s_idx]:.4f}",
                ])

    # 3. psnr_per_band_comparativa.csv
    with (out_dir / "psnr_per_band_comparativa.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["band_idx", "wavelength_nm"] + [r.label for r in runs])
        for b_idx, wl in enumerate(WAVELENGTHS):
            writer.writerow([b_idx + 1, wl] + [f"{r.mean_psnr_per_band[b_idx]:.4f}" for r in runs])

    # 4. README.md
    def _best_idx(key: str, higher: bool) -> int | None:
        valid = [(i, r.global_metrics[key]) for i, r in enumerate(runs) if r.global_metrics.get(key) is not None]
        if not valid:
            return None
        return max(valid, key=lambda kv: kv[1])[0] if higher else min(valid, key=lambda kv: kv[1])[0]

    best_map = {
        "PSNR": _best_idx("PSNR", True),
        "SSIM": _best_idx("SSIM", True),
        "SAM": _best_idx("SAM", False),
        "ERGAS": _best_idx("ERGAS", False),
        "MRAE": _best_idx("MRAE", False),
    }

    def _fmt_cell(i: int, key: str, fmt: str) -> str:
        val = runs[i].global_metrics.get(key)
        if val is None:
            return "—"
        s = fmt.format(val)
        return f"**{s}**" if best_map.get(key) == i else s

    lines: list[str] = [
        f"# {title}",
        "",
        f"*Generat automàticament el {datetime.now().strftime('%Y-%m-%d %H:%M')} sobre les {len(scene_names)} escenes de test de CAVE (512×512, 31 bandes 400–700 nm).*",
        "",
        "## 1. Taula comparativa global",
        "",
        "| Etiqueta | Model | Paràmetres | Èpoques | Configuració / Loss | PSNR (dB) ↑ | SSIM ↑ | SAM (°) ↓ | ERGAS ↓ | MRAE ↓ |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(runs):
        ep_s = str(r.epochs) if r.epochs is not None else "—"
        lines.append(
            f"| `{r.label}` | `{r.model_name}` | {r.params:,} | {ep_s} | {r.loss_desc} | "
            f"{_fmt_cell(i, 'PSNR', '{:.2f}')} | {_fmt_cell(i, 'SSIM', '{:.4f}')} | "
            f"{_fmt_cell(i, 'SAM', '{:.2f}')} | {_fmt_cell(i, 'ERGAS', '{:.2f}')} | {_fmt_cell(i, 'MRAE', '{:.4f}')} |"
        )

    lines += [
        "",
        "## 2. Millor i pitjor banda espectral per model (400–700 nm)",
        "",
        "| Etiqueta | Millor banda | PSNR millor (dB) | Pitjor banda | PSNR pitjor (dB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        b_idx = int(np.argmax(r.mean_psnr_per_band))
        w_idx = int(np.argmin(r.mean_psnr_per_band))
        lines.append(
            f"| `{r.label}` | {WAVELENGTHS[b_idx]} nm | {r.mean_psnr_per_band[b_idx]:.2f} | "
            f"{WAVELENGTHS[w_idx]} nm | {r.mean_psnr_per_band[w_idx]:.2f} |"
        )

    lines += [
        "",
        "## 3. Desglossament per escena de test (PSNR dB / SAM °)",
        "",
        "| Escena | " + " | ".join(f"`{r.label}`" for r in runs) + " |",
        "|---|" + "|".join("---:" for _ in runs) + "|",
    ]
    for s_idx, s_name in enumerate(scene_names):
        row_cells = [f"{r.psnr_per_scene[s_idx]:.2f} dB / {r.sam_per_scene[s_idx]:.2f}°" for r in runs]
        lines.append(f"| `{s_idx}_{s_name}` | " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## 4. Contingut de la carpeta",
        "",
        "- `metriques_globals.csv`, `metriques_per_escena.csv`, `psnr_per_band_comparativa.csv`: dades tabulars completes.",
        "- `grafics/psnr_per_band_comparativa.png`: corbes de PSNR de 400 a 700 nm superposades.",
        "- `grafics/barres_metriques.png`: comparativa de barres per PSNR, SAM i MRAE.",
        "- `visuals_rgb/`: comparatives pseudo-RGB costat a costat (GT vs models) per a cada escena de test.",
        "- `visuals_bandes/`: reconstruccions i mapes d'error Inferno en bandes clau amb **escala d'error compartida** entre models.",
        "- `espectres/`: signatures espectrals (400–700 nm) comparades sobre els mateixos 3 píxels representatius de cada escena.",
        "",
        "![PSNR per banda](grafics/psnr_per_band_comparativa.png)",
        "",
        "![Resum de mètriques](grafics/barres_metriques.png)",
        "",
    ]

    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="llista d'execucions 'Etiqueta=ruta/execucio[::test_images_subdir[::metrics.json]]'",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="carpeta de sortida on generar taules, gràfics i comparatives visuals",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Comparativa de models i funcions de pèrdua (SSR CAVE)",
        help="títol principal per als gràfics i el README.md",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        type=int,
        default=DEFAULT_BANDS_NM,
        help="longituds d'ona clau en nm per a visuals_bandes (defecte: 420 540 660 700)",
    )
    parser.add_argument(
        "--error-scale",
        type=float,
        default=None,
        help="escala fixa d'amplificació d'error (si s'omet, usa percentil 99 compartit per banda)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for wl in args.bands:
        if wl not in WAVELENGTHS:
            raise ValueError(f"Longitud d'ona {wl} nm no vàlida; ha d'estar dins {WAVELENGTHS}")

    specs = [parse_run_spec(r) for r in args.runs]
    runs, scene_names, gt_all, srf = load_all_runs(specs)

    out_dir: Path = args.out_dir
    for sub in ("grafics", "visuals_rgb", "visuals_bandes", "espectres"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    save_csv_and_readme(runs, scene_names, args.title, out_dir)
    render_psnr_per_band_comparison(runs, args.title, out_dir / "grafics" / "psnr_per_band_comparativa.png")
    render_metrics_bar_chart(runs, args.title, out_dir / "grafics" / "barres_metriques.png")

    for s_idx, s_name in enumerate(scene_names):
        prefix = f"{s_idx}_{s_name}"
        render_scene_rgb_comparison(
            s_idx, s_name, gt_all[s_idx], runs, srf, out_dir / "visuals_rgb" / f"{prefix}_rgb_comparativa.png"
        )
        render_scene_bands_comparison(
            s_idx,
            s_name,
            gt_all[s_idx],
            runs,
            args.bands,
            args.error_scale,
            out_dir / "visuals_bandes" / f"{prefix}_bandes_error.png",
        )
        render_scene_spectra_comparison(
            s_idx, s_name, gt_all[s_idx], runs, srf, out_dir / "espectres" / f"{prefix}_espectres.png"
        )

    print(f"\nComparativa generada correctament a: {out_dir}")
    print(f"  - Models comparats ({len(runs)}): " + ", ".join(r.label for r in runs))
    print(f"  - Informe principal: {out_dir / 'README.md'}\n")


if __name__ == "__main__":
    main()

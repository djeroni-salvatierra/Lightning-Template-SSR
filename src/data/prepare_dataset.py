"""Prepara un dataset 2K per a l'Opció D (sub-imatges de 512x512 a disc per a train).

Per què fer aquest pas previ?
    Quan el dataset creix a centenars o milers d'imatges 2K, llegir fitxers PNG sencers de
    2040x2040 píxels del disc a cada batch d'entrenament alenteix la GPU, i mantenir-los tots en
    memòria pot exhaurir la RAM. Pre-tallar les imatges de ``train/`` en sub-imatges de 512x512
    permet llegir-les sota demanda amb un consum de RAM constant O(1) i molta rapidesa.

    Per contra, ``validation/`` i ``test/`` es conserven en les seves resolucions 2K originals
    per poder avaluar imatges senceres mitjançant *tiled inference* (vegeu ``src/models/tiling.py``).

Exemple d'ús:
    python -m src.data.prepare_dataset /ruta/div2k_original /ruta/div2k_preparat
    python -m src.data.prepare_dataset /ruta/div2k_original /ruta/div2k_preparat --symlink-eval
"""

import argparse
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def grid_starts(length: int, crop_size: int, step: int) -> list[int]:
    """Calcula les coordenades d'inici dels retalls garantint cobertura del 100% de la vora.

    Si ``length`` no és múltiple de ``step``, afegeix ``length - crop_size`` com a darrera posició.
    Per exemple, en una imatge de 2040x1356 amb ``crop_size=512`` i ``step=512``:
    ``xs = [0, 512, 1024, 1528]`` i ``ys = [0, 512, 844]``, de manera que no es perd cap píxel
    de les vores dreta ni inferior.
    """
    if length < crop_size:
        return []
    starts = list(range(0, length - crop_size + 1, step))
    if starts[-1] + crop_size < length:
        starts.append(length - crop_size)
    return starts


def extract_subimages(
    input_dir: Path,
    output_dir: Path,
    crop_size: int = 512,
    step: int = 512,
    compress_level: int = 1,
) -> tuple[int, int]:
    """Retalla totes les imatges de ``input_dir`` en sub-imatges PNG de ``crop_size``x``crop_size``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No hi ha cap imatge {sorted(IMAGE_EXTENSIONS)} a {input_dir}")

    n_subimages = 0
    for path in image_paths:
        with Image.open(path) as raw_img:
            img = raw_img.convert("RGB")
            w, h = img.size
            ys = grid_starts(h, crop_size, step)
            xs = grid_starts(w, crop_size, step)
            if not ys or not xs:
                print(f"[Avís] S'omet {path.name} ({w}x{h}) perquè és més petita que {crop_size}x{crop_size}")
                continue

            idx = 0
            for y in ys:
                for x in xs:
                    crop = img.crop((x, y, x + crop_size, y + crop_size))
                    out_path = output_dir / f"{path.stem}_s{idx:03d}.png"
                    # compress_level=1 manté format PNG sense pèrdua però descodifica molt més ràpid
                    # que el nivell per defecte (6) quan el DataLoader llegeix des de disc.
                    crop.save(out_path, compress_level=compress_level)
                    idx += 1
                    n_subimages += 1

    if n_subimages == 0:
        raise ValueError(f"No s'ha pogut generar cap sub-imatge de {crop_size}x{crop_size} des de {input_dir}")

    return len(image_paths), n_subimages


def copy_or_link_subset(src_dir: Path, dst_dir: Path, symlink: bool = False) -> int:
    """Copia o enllaça simbòlicament les imatges originals de ``validation/`` o ``test/``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for src in image_paths:
        dst = dst_dir / src.name
        if symlink:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst)
    return len(image_paths)


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    crop_size: int = 512,
    step: int = 512,
    symlink_eval: bool = False,
    compress_level: int = 1,
) -> dict[str, int]:
    """Prepara les carpetes ``train/`` (pre-tallada) i ``validation/`` / ``test/`` (2K originals)."""
    if crop_size <= 0 or step <= 0:
        raise ValueError(f"crop_size ({crop_size}) i step ({step}) han de ser positius")
    if not 0 <= compress_level <= 9:
        raise ValueError(f"compress_level ha d'estar entre 0 i 9, no {compress_level}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("input_dir i output_dir no poden ser la mateixa carpeta per no sobreescriure originals")

    train_dir = input_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"No existeix la carpeta d'entrenament: {train_dir}")

    train_raw, train_subimages = extract_subimages(
        train_dir,
        output_dir / "train",
        crop_size=crop_size,
        step=step,
        compress_level=compress_level,
    )
    summary = {
        "train_raw": train_raw,
        "train_subimages": train_subimages,
        "validation": 0,
        "test": 0,
    }

    for subset in ("validation", "test"):
        subset_dir = input_dir / subset
        if subset_dir.is_dir():
            summary[subset] = copy_or_link_subset(subset_dir, output_dir / subset, symlink=symlink_eval)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input_dir", type=Path, help="carpeta amb les imatges 2K originals (train/, validation/, test/)")
    parser.add_argument("output_dir", type=Path, help="carpeta de sortida per al dataset preparat")
    parser.add_argument("--crop-size", type=int, default=512, help="mida de cada sub-imatge quadrada (per defecte: 512)")
    parser.add_argument("--step", type=int, default=512, help="pas entre retalls; si és menor que crop-size hi ha solapament")
    parser.add_argument(
        "--symlink-eval",
        action="store_true",
        help="crea enllaços simbòlics per a validation/ i test/ en lloc de copiar les imatges 2K",
    )
    parser.add_argument(
        "--compress-level",
        type=int,
        default=1,
        choices=range(10),
        help="nivell de compressió PNG (0-9; 1 per defecte per equilibrar mida i rapidesa)",
    )
    args = parser.parse_args()

    summary = prepare_dataset(
        args.input_dir,
        args.output_dir,
        crop_size=args.crop_size,
        step=args.step,
        symlink_eval=args.symlink_eval,
        compress_level=args.compress_level,
    )
    print(
        f"Dataset preparat a {args.output_dir}:\n"
        f"  - train: {summary['train_raw']} imatges originals -> {summary['train_subimages']} sub-imatges de {args.crop_size}x{args.crop_size}\n"
        f"  - validation: {summary['validation']} imatges 2K originals\n"
        f"  - test: {summary['test']} imatges 2K originals\n"
        f"Recorda posar DATA_DIR={args.output_dir} al fitxer .env"
    )


if __name__ == "__main__":
    main()

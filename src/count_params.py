"""Calcula el nombre total de paràmetres d'un model a partir d'un ``hparams.yaml``,
``.hydra/config.yaml`` o carpeta d'execució.

Exemples d'ús:
    python -m src.count_params logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/hparams.yaml
    python -m src.count_params logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/.hydra/config.yaml
    python -m src.count_params logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr
    python -m src.count_params logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/hparams.yaml model.net.features=128
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import OmegaConf


def resolve_config_path(target: Path) -> Path:
    """Resol un fitxer YAML directe o busca ``hparams.yaml`` / ``.hydra/config.yaml`` dins d'una carpeta."""
    if target.is_file():
        return target
    if target.is_dir():
        for candidate in (target / "hparams.yaml", target / ".hydra" / "config.yaml"):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No s'ha trobat 'hparams.yaml' ni '.hydra/config.yaml' dins {target}"
        )
    raise FileNotFoundError(f"No existeix el fitxer o carpeta: {target}")


def count_parameters(target: Path, overrides: list[str] | None = None) -> None:
    """Instancia ``cfg.model.net`` i imprimeix el desglossament i el total de paràmetres."""
    load_dotenv()
    cfg_path = resolve_config_path(target)
    cfg = OmegaConf.load(cfg_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    if "model" not in cfg or "net" not in cfg.model:
        raise KeyError(f"La configuració {cfg_path} no conté 'model.net'.")

    net = instantiate(cfg.model.net)
    model_name = cfg.model.get("name", net.__class__.__name__)

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    size_fp32_mb = (total_params * 4) / (1024**2)
    size_fp16_mb = (total_params * 2) / (1024**2)

    print(f"\nModel: {model_name} ({net.__class__.__name__})")
    print(f"Config: {cfg_path}")
    print("-" * 58)
    print(f"{'Submòdul':<24} {'Paràmetres':>14} {'% del total':>12}")
    print("-" * 58)

    children = list(net.named_children())
    if children:
        for name, module in children:
            n_params = sum(p.numel() for p in module.parameters())
            pct = (100.0 * n_params / total_params) if total_params > 0 else 0.0
            print(f"{name:<24} {n_params:>14,} {pct:>11.2f}%")
        print("-" * 58)

    print(f"{'Total paràmetres':<24} {total_params:>14,}")
    print(f"{'Entrenables':<24} {trainable_params:>14,}")
    print(f"{'Mida en memòria':<24} {size_fp32_mb:>10.2f} MB (fp32) / {size_fp16_mb:.2f} MB (fp16)\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "target",
        type=Path,
        help="camí a hparams.yaml, .hydra/config.yaml o carpeta de l'execució",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="sobrescriptures opcionals estil Hydra (ex: model.net.features=128)",
    )
    args = parser.parse_args()
    count_parameters(args.target, args.overrides)


if __name__ == "__main__":
    main()

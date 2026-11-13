"""Avalua un entrenament ja fet:  python -m superres.test logs/DIV2K/x2/2026-01-01/SRNet/prova

No cal repetir cap hiperparàmetre: es llegeix la configuració que Hydra va guardar dins la
carpeta de l'execució. Si cal, es poden canviar valors al final de la comanda, per exemple
``data_dir=/una/altra/ruta``.
"""

import argparse
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from superres.callbacks.images import ImageSaver
from superres.train import build_task


def test(cfg: DictConfig, run_dir: Path, checkpoint: str = "best") -> list[dict[str, float]]:
    """Avalua en el conjunt de test els pesos ``checkpoint`` de ``run_dir`` i en guarda les imatges."""
    datamodule = instantiate(cfg.dataset.datamodule)
    task = build_task(cfg)
    trainer = instantiate(
        cfg.trainer, logger=False, enable_checkpointing=False, callbacks=[ImageSaver(run_dir / "test_images")]
    )
    ckpt_path = run_dir / "checkpoints" / f"{checkpoint}.ckpt"
    return trainer.test(task, datamodule=datamodule, ckpt_path=str(ckpt_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, help="carpeta de l'execució que es vol avaluar")
    parser.add_argument("overrides", nargs="*", help="valors de la configuració a canviar: clau=valor")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    args = parser.parse_args()

    cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    test(cfg, args.run_dir, args.checkpoint)


if __name__ == "__main__":
    main()

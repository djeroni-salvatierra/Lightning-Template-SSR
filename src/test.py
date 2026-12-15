"""Avalua un entrenament ja fet:  python -m src.test logs/DIV2K/x2/2026-01-01/SRNet/prova

No cal repetir cap hiperparàmetre: es llegeix la configuració que Hydra va guardar dins la
carpeta de l'execució. La ruta de les dades es torna a llegir del .env (DATA_DIR), de manera
que una execució es pot avaluar en un altre ordinador. Si cal, es poden canviar valors al
final de la comanda, per exemple ``data_dir=/una/altra/ruta``.

Exemples:
    python -m src.test logs/DIV2K/x2/2026-01-01/SRNet/prova
    python -m src.test logs/DIV2K/x2/2026-01-01/SRNet/prova --checkpoint last
    python -m src.test logs/DIV2K/x2/2026-01-01/SRNet/prova data_dir=/una/altra/ruta
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.base import Experiment
from src.callbacks.images import ImageSaver
from src.data.cave_dataset import load_srf


def test(cfg: DictConfig, run_dir: Path, checkpoint: str = "best") -> list[dict[str, float]]:
    """
    Avalua en el conjunt de test els pesos ``checkpoint`` de ``run_dir`` i en guarda les imatges.
    Avalua el checkpoint "best.ckpt" per defecte
    """
    datamodule = instantiate(cfg.dataset.datamodule)
    metrics = instantiate(cfg.metrics) if cfg.get("metrics") else None
    srf = load_srf(cfg.dataset.srf_path) if cfg.dataset.get("srf_path") else None

    common_kwargs = dict(
        net=instantiate(cfg.model.net),
        loss=instantiate(cfg.loss),
        optimizer=instantiate(cfg.optimizer),
        # cfg.get(...) manté compatibilitat amb execucions antigues que no tenien aquestes claus.
        tile_size=cfg.get("tile_size", 512),
        tile_overlap=cfg.get("tile_overlap", None),
        metrics=metrics,
    )
    # Si la configuració guardada empra un LightningModule propi (ex. DiffusionExperiment), el carrega.
    experiment = (
        instantiate(cfg.lightning, **common_kwargs)
        if cfg.get("lightning")
        else Experiment(**common_kwargs)
    )
    trainer = instantiate(
        cfg.trainer,
        logger=False,
        enable_checkpointing=False,
        callbacks=[ImageSaver(run_dir / "test_images", srf=srf)],
    )
    ckpt_path = run_dir / "checkpoints" / f"{checkpoint}.ckpt"
    results = trainer.test(experiment, datamodule=datamodule, ckpt_path=str(ckpt_path))

    # Desem les mètriques a disc diferenciant per checkpoint (best/last) per no sobreescriure-les.
    metrics_path = run_dir / f"test_metrics_{checkpoint}.json"
    payload = {
        "checkpoint": checkpoint,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": results[0] if len(results) == 1 else results,
    }
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Mètriques de test guardades a {metrics_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Segons config.yaml, run_dir correspon a
    # ${log_dir}/${dataset.name}/x${sampling}/${now:%Y-%m-%d}/${model.name}/${nickname}
    parser.add_argument("run_dir", type=Path, help="carpeta de l'execució que es vol avaluar")
    parser.add_argument("overrides", nargs="*", help="valors de la configuració a canviar: clau=valor")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    args = parser.parse_args()

    load_dotenv()  # la configuració guardada fa referència a DATA_DIR

    cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    test(cfg, args.run_dir, args.checkpoint)


if __name__ == "__main__":
    main()

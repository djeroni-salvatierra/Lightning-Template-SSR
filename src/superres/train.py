"""Entrena un model:  python -m superres.train data_dir=/ruta/DIV2K sampling=2 nickname=prova"""

from pathlib import Path

import hydra
import lightning.pytorch as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig

from superres.callbacks.images import ImageLogger
from superres.task import SuperResolutionTask


def build_task(cfg: DictConfig) -> SuperResolutionTask:
    """Construeix la xarxa, la loss i l'optimitzador que diu la configuració i els dona a la tasca."""
    return SuperResolutionTask(
        net=instantiate(cfg.model.net),
        loss=instantiate(cfg.loss),
        optimizer=instantiate(cfg.optimizer),
    )


def train(cfg: DictConfig, run_dir: str | Path) -> pl.Trainer:
    """Entrena el model descrit a ``cfg`` i ho guarda tot dins ``run_dir``."""
    pl.seed_everything(cfg.seed, workers=True)

    datamodule = instantiate(cfg.dataset.datamodule)
    task = build_task(cfg)

    logger = TensorBoardLogger(save_dir=run_dir, name="", version="")
    num_params = sum(p.numel() for p in task.net.parameters())
    logger.experiment.add_text("Parameters", f"{cfg.model.name} = {num_params}")

    checkpoint = ModelCheckpoint(
        dirpath=Path(run_dir) / "checkpoints",
        filename="best",
        monitor="loss/validation",
        mode="min",
        save_last=True,
        enable_version_counter=False,  # si es repeteix l'execució, sobreescriu best.ckpt
    )
    trainer = instantiate(cfg.trainer, logger=logger, callbacks=[checkpoint, ImageLogger()])
    trainer.fit(task, datamodule=datamodule)
    return trainer


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Aquesta és l'única funció (juntament amb test.py) que sap que existeix Hydra
    train(cfg, run_dir=HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()

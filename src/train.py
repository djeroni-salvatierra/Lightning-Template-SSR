"""Entrena un model:  python -m src.train sampling=2 nickname=prova

Les rutes de les dades i dels logs es llegeixen del fitxer .env (DATA_DIR i LOG_DIR).
"""

from pathlib import Path

import hydra
import lightning.pytorch as pl
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig

from src.callbacks.images import ImageLogger
from src.base import Experiment




def train(cfg: DictConfig, run_dir: str | Path) -> pl.Trainer:
    """Entrena el model descrit a ``cfg`` i ho guarda tot dins ``run_dir``."""
    pl.seed_everything(cfg.seed, workers=True)

    datamodule = instantiate(cfg.dataset.datamodule)
    experiment=Experiment(
                        net=instantiate(cfg.model.net),
                        loss=instantiate(cfg.loss),
                        optimizer=instantiate(cfg.optimizer),
                            )

    logger = TensorBoardLogger(save_dir=run_dir, name="", version="")
    num_params = sum(p.numel() for p in experiment.net.parameters())
    logger.experiment.add_text("Parameters", f"{cfg.model.name} = {num_params}")

    checkpoint_dir = Path(run_dir) / "checkpoints"
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor="loss/validation",
        mode="min",
        enable_version_counter=False,  # si es repeteix l'execució, sobreescriu best.ckpt
    )
    # Un segon callback en lloc de save_last=True, que falla en algunes versions de Lightning.
    # Sense monitor, guarda sempre el darrer epoch i sobreescriu last.ckpt.
    last_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="last",
        enable_version_counter=False,
    )
    callbacks = [best_checkpoint, last_checkpoint, ImageLogger()]
    trainer = instantiate(cfg.trainer, logger=logger, callbacks=callbacks)
    trainer.fit(experiment, datamodule=datamodule)
    return trainer


load_dotenv()  # posa DATA_DIR i LOG_DIR del .env a l'entorn abans que Hydra llegeixi la configuració


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Aquesta és l'única funció (juntament amb test.py) que sap que existeix Hydra
    train(cfg, run_dir=HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()

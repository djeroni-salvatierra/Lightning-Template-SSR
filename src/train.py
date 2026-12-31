"""Entrena un model:  python -m src.train sampling=2 nickname=prova

Les rutes de les dades i dels logs es llegeixen del fitxer .env (DATA_DIR i LOG_DIR).

Exemples:
    python -m src.train
    python -m src.train sampling=4 nickname=srnet_x4
    python -m src.train model.net.blocks=8 optimizer.lr=5e-4 loss=l1
    python -m src.train +experiment=srnet_x4_deep
"""

from pathlib import Path

import hydra
import lightning.pytorch as pl
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from src.base import Experiment
from src.callbacks.images import ImageLogger
from src.data.cave_dataset import load_srf




def train(cfg: DictConfig, run_dir: str | Path) -> pl.Trainer:
    """Entrena el model descrit a ``cfg`` i ho guarda tot dins ``run_dir``."""

    # Activa Tensor Cores (TF32) i selecció òptima de convolucions cuDNN si hi ha GPU CUDA (segur en CPU).
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    # Fixa la seed dels generadors de nombres aleatoris de Python, NumPy i PyTorch perquè els resultats siguin reproduïbles
    # workers=True inicialitza la seed de cada subprocés (worker)
    pl.seed_everything(cfg.seed, workers=True)

    datamodule = instantiate(cfg.dataset.datamodule)
    metrics = instantiate(cfg.metrics) if cfg.get("metrics") else None
    scheduler = instantiate(cfg.scheduler) if cfg.get("scheduler") else None
    srf = load_srf(cfg.dataset.srf_path) if cfg.dataset.get("srf_path") else None

    common_kwargs = dict(
        net=instantiate(cfg.model.net),
        loss=instantiate(cfg.loss),
        optimizer=instantiate(cfg.optimizer),
        # Per si alguna execució antiga no té aquelles claus al seu YAML, valor de seguretat
        tile_size=cfg.get("tile_size", 512),
        tile_overlap=cfg.get("tile_overlap", None),
        metrics=metrics,
        scheduler=scheduler,
    )
    # Si el YAML defineix `lightning:` (ex. DiffusionExperiment), l'instancia; si no, usa Experiment.
    experiment = (
        instantiate(cfg.lightning, **common_kwargs)
        if cfg.get("lightning")
        else Experiment(**common_kwargs)
    )

    logger = TensorBoardLogger(save_dir=run_dir, name="", version="")
    logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    num_params = sum(p.numel() for p in experiment.net.parameters())
    logger.experiment.add_text("Parameters", f"{cfg.model.name} = {num_params}")

    checkpoint_dir = Path(run_dir) / "checkpoints"
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor="loss/validation",
        mode="min",
        enable_version_counter=False,  # si es repeteix l'execució, sobreescriu best.ckpt
        # Si fos True, cada execució afegeix un comptador de versió:
        # best-v1.ckpt, best-v2.ckpt, etc.
    )
    # Un segon callback en lloc de save_last=True, que falla en algunes versions de Lightning.
    # Sense monitor, guarda sempre el darrer epoch i sobreescriu last.ckpt.
    last_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="last",
        enable_version_counter=False,
    )
    callbacks = [best_checkpoint, last_checkpoint, ImageLogger(srf=srf)]
    trainer = instantiate(cfg.trainer, logger=logger, callbacks=callbacks)
    trainer.fit(experiment, datamodule=datamodule)
    return trainer


load_dotenv()  # posa DATA_DIR i LOG_DIR del .env a l'entorn abans que Hydra llegeixi la configuració


# Per usar múltiples configuracions sense tocar el codi, crea fitxers dins conf/experiment/
# i llança'ls amb: python -m src.train +experiment=<nom>. Hydra desa automàticament la
# configuració final resolta a <run_dir>/.hydra/config.yaml.
@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Aquesta és l'única funció (juntament amb test.py) que sap que existeix Hydra
    train(cfg, run_dir=HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()

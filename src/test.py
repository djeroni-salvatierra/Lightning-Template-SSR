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

import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.base import Experiment
from src.callbacks.images import ImageSaver
from src.data.cave_dataset import load_srf


def test(
    cfg: DictConfig,
    run_dir: Path,
    checkpoint: str = "best",
    orig_cfg: DictConfig | None = None,
) -> list[dict[str, float]]:
    """
    Avalua en el conjunt de test els pesos ``checkpoint`` de ``run_dir`` i en guarda les imatges.
    Avalua el checkpoint "best.ckpt" per defecte
    """
    # Activa Tensor Cores (TF32) si hi ha GPU CUDA (accelera inferència i evita l'avís de Lightning).
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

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

    # Informem del sampler i del schedule actius en models de difusió, i separem carpetes/JSONs
    # quan es fa un override (ex. provar beta_schedule=linear o ddpm sense sobreescriure test_images/).
    eval_tag: str | None = None
    sampler_tag: str | None = None
    images_dir = run_dir / "test_images"
    if hasattr(experiment, "test_sampler"):
        # Regla d'etiquetatge (eval_tag):
        #   1) sampler_tag: "ddim<ddim_steps>" (ex. "ddim50") o "ddpm".
        #   2) Si es canvia beta_schedule respecte a .hydra/config.yaml, s'hi afegeix "_<schedule>"
        #      (ex. "ddim50_linear" o "ddpm_linear").
        #   3) Si hi ha algun override de sampler o schedule, les imatges van a "test_images_<eval_tag>/";
        #      si no, a "test_images/". Les mètriques sempre van a "test_metrics_<checkpoint>_<eval_tag>.json".
        if experiment.test_sampler == "ddim":
            sampler_tag = f"ddim{experiment.ddim_steps}"
            sampler_desc = f"DDIM ({experiment.ddim_steps} passos, eta={experiment.ddim_eta})"
        else:
            sampler_tag = experiment.test_sampler
            sampler_desc = f"DDPM ({experiment.timesteps} passos)"

        orig_light = orig_cfg.get("lightning") if orig_cfg is not None else None
        orig_sched = orig_light.get("beta_schedule") if orig_light is not None else None
        orig_sampler = orig_light.get("test_sampler") if orig_light is not None else None
        sched_overridden = orig_sched is not None and experiment.beta_schedule != orig_sched
        sampler_overridden = orig_sampler is not None and experiment.test_sampler != orig_sampler

        eval_tag = f"{sampler_tag}_{experiment.beta_schedule}" if sched_overridden else sampler_tag
        if sched_overridden or sampler_overridden:
            images_dir = run_dir / f"test_images_{eval_tag}"

        sqrt_ab_last = float(experiment.sqrt_alphas_cumprod[-1].item())
        print(
            f"Difusió activa: sampler={sampler_desc}, beta_schedule={experiment.beta_schedule} "
            f"(sqrt_alpha_bar[T-1]={sqrt_ab_last:.6f}), prediction_type={experiment.prediction_type}"
        )

    trainer = instantiate(
        cfg.trainer,
        logger=False,
        enable_checkpointing=False,
        callbacks=[ImageSaver(images_dir, srf=srf)],
    )

    ckpt_path = run_dir / "checkpoints" / f"{checkpoint}.ckpt"
    results = trainer.test(experiment, datamodule=datamodule, ckpt_path=str(ckpt_path))

    # Desem les mètriques a disc diferenciant per checkpoint (i per sampler/schedule en difusió).
    suffix = f"{checkpoint}_{eval_tag}" if eval_tag else checkpoint
    metrics_path = run_dir / f"test_metrics_{suffix}.json"
    payload: dict[str, object] = {
        "checkpoint": checkpoint,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": results[0] if len(results) == 1 else results,
    }
    if sampler_tag is not None:
        payload["sampler"] = sampler_tag
        payload["beta_schedule"] = experiment.beta_schedule
        payload["prediction_type"] = experiment.prediction_type
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Imatges de test guardades a {images_dir}")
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

    orig_cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    if args.overrides:
        # Mode struct: impedeix que una clau mal escrita (ex. `test_sampler=ddpm` sense
        # el prefix `lightning.`) passi desapercebuda i executi el valor anterior en silenci.
        OmegaConf.set_struct(cfg, True)
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
        OmegaConf.set_struct(cfg, False)
    test(cfg, args.run_dir, args.checkpoint, orig_cfg=orig_cfg)


if __name__ == "__main__":
    main()

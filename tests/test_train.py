from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from superres.test import test as run_test
from superres.train import train

CONF_DIR = Path(__file__).parents[1] / "conf"


def test_train_and_test_end_to_end(fake_div2k: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    overrides = [
        f"data_dir={fake_div2k}",
        "trainer.max_epochs=1",
        "trainer.accelerator=cpu",
        "+trainer.limit_train_batches=2",
        "+trainer.limit_val_batches=2",
        "+trainer.enable_progress_bar=false",
        "model.net.features=8",
        "dataset.datamodule.num_workers=0",
    ]
    with initialize_config_dir(str(CONF_DIR), version_base="1.3"):
        cfg = compose("config", overrides=overrides)

    train(cfg, run_dir)
    assert (run_dir / "checkpoints" / "best.ckpt").exists()
    assert (run_dir / "checkpoints" / "last.ckpt").exists()

    # El test només necessita la carpeta de l'execució i la configuració que s'hi va guardar
    saved_cfg = OmegaConf.create(OmegaConf.to_yaml(cfg))
    results = run_test(saved_cfg, run_dir)
    assert "PSNR/test" in results[0]
    assert len(list((run_dir / "test_images").glob("*_out.png"))) == 2

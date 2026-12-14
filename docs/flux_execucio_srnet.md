# Flux d'Execució: Qui crida a qui?

Obre aquest fitxer i prem **`Ctrl+Shift+V`** per veure els diagrames renderitzats.

---

## 1. Entrenament (`python -m src.train ...`)

```mermaid
flowchart TD
    CLI["Terminal: python -m src.train ..."] --> ENV["src/train.py: load_dotenv()"]
    ENV --> HYDRA["@hydra.main: llegeix conf/config.yaml + overrides"]
    HYDRA --> MAIN["main(cfg) -> train(cfg, run_dir)"]
    MAIN --> SEED["pl.seed_everything(cfg.seed, workers=True)"]
    SEED --> INST["instantiate(datamodule, net, loss, optimizer, trainer)"]
    INST --> FIT["trainer.fit(experiment, datamodule=datamodule)"]

    FIT --> DM_SETUP["DIV2KDataModule.setup('fit')"]
    DM_SETUP --> DS_TR["DIV2K('train', patch_size=128, random_crop=True, augment=True)"]
    DM_SETUP --> DS_VAL["DIV2K('validation', patch_size=None, random_crop=False, augment=False)"]

    FIT --> EPOCH["Per cada època (0 .. max_epochs-1)"]
    EPOCH --> DL_TR["train_dataloader() -> batches de 8 pegats (128x128)"]
    DL_TR --> TR_STEP["Experiment.training_step() -> SRNet(low) -> loss"]
    EPOCH --> DL_VAL["val_dataloader() -> imatges 2K senceres (batch=1)"]
    DL_VAL --> VAL_STEP["Experiment.validation_step() -> predict_eval() -> tiled_forward()"]
    VAL_STEP --> CB["Callbacks: ModelCheckpoint (best/last) + ImageLogger"]
```

---

## 2. Test (`python -m src.test <run_dir>`)

```mermaid
flowchart TD
    CLI["Terminal: python -m src.test logs/.../run_dir"] --> MAIN["src/test.py: argparse + load_dotenv()"]
    MAIN --> CFG["OmegaConf.load(run_dir/.hydra/config.yaml) + overrides"]
    CFG --> TEST_FN["test(cfg, run_dir, checkpoint='best')"]
    TEST_FN --> INST["instantiate(datamodule, net, loss, optimizer, trainer)"]
    INST --> TR_TEST["trainer.test(experiment, datamodule=datamodule, ckpt_path=best.ckpt)"]

    TR_TEST --> DM_SETUP["DIV2KDataModule.setup('test')"]
    DM_SETUP --> DS_TEST["DIV2K('test', patch_size=None, random_crop=False, augment=False)"]
    TR_TEST --> DL_TEST["test_dataloader() -> imatges 2K senceres (batch=1)"]
    DL_TEST --> TEST_STEP["Experiment.test_step() -> predict_eval() -> tiled_forward()"]
    TEST_STEP --> SAVER["ImageSaver -> desa _out.png, _low.png, _bic.png a test_images/"]
    TR_TEST --> JSON["Desa mètriques a test_metrics_best.json"]
```

# Guia Completa del Codi de `Lightning-Template`

Manual d'arquitectura i funcionament (**PyTorch Lightning + Hydra**).

---

## 1. Visió General i Filosofia de Disseny

Aquest projecte és una plantilla per entrenar i avaluar models de *deep learning* per a superresolució d'imatges. El codi segueix el principi d'**injecció de dependències**:

- Només els punts d'entrada (`src/train.py` i `src/test.py`) coneixen Hydra i llegeixen fitxers YAML.
- Les classes del nucli (`Experiment`, `SRNet`, `DIV2K`, `DIV2KDataModule`) reben els seus components ja construïts per paràmetre i no depenen de cap fitxer de configuració.

```mermaid
flowchart LR
    CFG["conf/*.yaml + .env"] --> ENTRY["src/train.py / src/test.py (instantiate)"]
    ENTRY --> DM["DIV2KDataModule (src/data/div2k.py)"]
    ENTRY --> EXP["Experiment (src/base.py)"]
    ENTRY --> CB["ImageLogger / ImageSaver (src/callbacks/images.py)"]
```

---

## 2. Estructura del Repositori

| Ruta | Responsabilitat |
| :--- | :--- |
| `.env` | Defineix `DATA_DIR` i `LOG_DIR` locals (no es puja a Git). |
| `conf/config.yaml` | Configuració principal d'Hydra (`defaults`, `sampling`, `tile_size`, ruta d'execució). |
| `conf/dataset/div2k.yaml` | Paràmetres de `DIV2KDataModule` (`patch_size`, `batch_size`, `augment`, etc.). |
| `conf/model/srnet.yaml` | Hiperparàmetres de `SRNet` (`features=128`, `kernel_size=3`, `blocks=3`). |
| `conf/loss/{mse,l1}.yaml` | Funció de pèrdua (`torch.nn.MSELoss` o `torch.nn.L1Loss`). |
| `conf/optimizer/adam.yaml` | Fàbrica parcial de `torch.optim.Adam` (`lr=1.0e-3`). |
| `conf/trainer/default.yaml` | Paràmetres de `pl.Trainer` (`max_epochs=100`, `precision=16-mixed`). |
| `conf/experiment/srnet_x4_deep.yaml` | Exemple d'experiment predefinit (`sampling=4`, `blocks=8`, `lr=5e-4`). |
| `src/data/prepare_dataset.py` | Pre-talla `train/` a `512×512` i copia/enllaça `validation/` i `test/` en 2K. |
| `src/data/div2k.py` | `DIV2K` (lectura sota demanda) i `DIV2KDataModule`. |
| `src/data/degradation.py` | Funció `average_downsample` per generar imatges de baixa resolució. |
| `src/models/layers/residual.py` | Bloc residual `ResBlock`. |
| `src/models/srnet.py` | Xarxa `SRNet` amb aprenentatge residual sobre bicúbica. |
| `src/models/tiling.py` | Inferència per rajoles solapades (`tiled_forward`) per a imatges 2K. |
| `src/callbacks/images.py` | `ImageLogger` (TensorBoard) i `ImageSaver` (imatges a disc en test). |
| `src/base.py` | `Experiment` (`pl.LightningModule`): passos, pèrdua i mètriques PSNR/SSIM. |
| `src/train.py`, `src/test.py` | Scripts d'entrenament i avaluació des de terminal. |

---

## 3. Configuració amb Hydra (`conf/`)

Hydra llegeix `conf/config.yaml` i compon automàticament la configuració final:

- **`defaults`**: tria un fitxer de cada subcarpeta (`model=srnet`, `dataset=div2k`, `optimizer=adam`, `loss=mse`, `trainer=default`).
- **`_target_` i `instantiate`**: cada YAML indica quina classe Python cal crear. Per exemple, `instantiate(cfg.model.net)` crea un objecte `SRNet` amb els arguments del YAML.
- **`_partial_: true` a `adam.yaml`**: com que en el moment de llegir el YAML encara no existeixen els pesos de la xarxa, Hydra retorna una funció parcial a la qual `Experiment.configure_optimizers()` passarà `self.parameters()`.
- **Variables d'entorn (`${oc.env:...}`)**: `DATA_DIR` i `LOG_DIR` venen del fitxer `.env`, carregat amb `load_dotenv()`.
- **Carpeta d'execució (`hydra.run.dir`)**: cada entrenament es desa a:
  ```text
  ${log_dir}/${dataset.name}/x${sampling}/${now:%Y-%m-%d}/${model.name}/${nickname}
  ```
  i Hydra hi guarda automàticament `.hydra/config.yaml` amb la configuració exacta usada.

---

## 4. Dades i Preparació (`src/data/`)

### `prepare_dataset.py`
Prepara un dataset 2K per treballar amb consum de RAM constant ($O(1)$) encara que s'ampliï a milers d'imatges:
- `grid_starts(length, crop_size, step)`: genera les posicions de tall i, si la dimensió no és múltiple de `step`, hi afegeix `length - crop_size` per cobrir el 100% de les vores dreta i inferior.
- `extract_subimages`: talla totes les imatges de `train/` (`.png`, `.jpg`, `.jpeg`) en sub-imatges PNG de `512×512` (`compress_level=1` per descodificar ràpid).
- `copy_or_link_subset`: conserva `validation/` i `test/` en les seves resolucions 2K originals, copiant-les o creant enllaços simbòlics (`--symlink-eval`) per no duplicar espai en disc.

### `degradation.py`
Defineix `average_downsample(high, sampling)`, que genera la imatge de baixa resolució aplicant `avg_pool2d(high, kernel_size=sampling)` sobre blocs de $\text{sampling} \times \text{sampling}$ píxels.

### `div2k.py`
Implementa `DIV2K(Dataset)` i `DIV2KDataModule`:
- **Lectura sota demanda**: `DIV2K.__init__` només desa les rutes dels fitxers (`self.image_paths`). Dins `__getitem__` llegeix una imatge en `uint8` (`read_image_uint8`).
- **Retall segons fase**:
  - En `train` (`patch_size=128`, `random_crop=True`), `crop_patch` tria un pegat aleatori de `128×128` (determinista amb `pl.seed_everything`).
  - En `validation` i `test` (`patch_size=None`), `mod_crop` retalla les vores mínimes necessàries perquè l'alçada i l'amplada siguin múltiples de `sampling` (imprescindible a `sampling=8` per a dimensions com `1356` o `1404`).
- **Data augmentation ($D_4$)**: en `train` (`augment=True`), `random_augment` aplica flips horitzontal/vertical i transposició (en pegats quadrats) abans de normalitzar a `float32` en `[0, 1]` i generar `low`.
- **Batches**: `train_dataloader` usa `batch_size=8` (o `1` si `patch_size=None`); `val_dataloader` i `test_dataloader` usen `batch_size=1` quan avaluen imatges 2K de mides variables.

---

## 5. Model i Inferència per Rajoles (`src/models/`)

### `ResBlock` i `SRNet`
- `ResBlock` (`src/models/layers/residual.py`): aplica $\text{ReLU}(\text{Conv}_2(\text{ReLU}(\text{Conv}_1(x))) + x)$ mantenint el nombre de canals i la mida espacial.
- `SRNet` (`src/models/srnet.py`):
  1. Calcula la interpolació bicúbica `bic` de `low` fins a la resolució objectiu.
  2. En paral·lel, passa `low` per `ConvTranspose2d` (`upsample`), projecta a `features` canals (`add_features`), passa pels `blocks` blocs residuals (`residual`) i torna a 3 canals (`obtain_channels`).
  3. Retorna `bic + residu`: la xarxa només ha d'aprendre els detalls d'alta freqüència que falten a la bicúbica.

### `tiled_forward` (`src/models/tiling.py`)
Com que `SRNet` executa tots els `ResBlock` a resolució completa HR, una imatge `2040×2040` sencera superaria els 6 GiB de VRAM. `tiled_forward(net, low, scale, tile_size=512, tile_overlap=32)`:
1. Si `tile_size` és `None` o tota la imatge cap dins `tile_size`, crida `net(low)` directament.
2. Altrament, recorre la graella en rajoles de `tile_size` px HR (`tile_lr = tile_size // scale`), ampliant cada finestra d'entrada amb `pad_lr = tile_overlap // scale` píxels de context per banda.
3. Passa cada rajola ampliada per `net`, descarta el marge solapat (que podria tenir efectes de vora) i copia només la regió interior vàlida al tensor de sortida en el `dtype` de `low` (`float32`).

---

## 6. Experiment, Mètriques i Callbacks

### `Experiment` (`src/base.py`)
Subclasse de `pl.LightningModule` que defineix què fa el model a cada pas:
- `__init__`: desa `net`, `loss`, `optimizer_factory`, `tile_size` i `tile_overlap`, i crea dues `MetricCollection` separades (`PSNR` i `SSIM` amb `data_range=1.0`) per a validació i test.
- `training_step`: calcula `loss = self.loss(self(low), high)` directament sobre el batch de pegats i registra `loss/train` per època.
- `predict_eval`: dedueix `scale = high.size(-1) // low.size(-1)` i crida `tiled_forward`.
- `validation_step` i `test_step`: criden `predict_eval`, converteixen `pred` i `high` a `.float()` (`float32`, per evitar pèrdua de precisió o errors de tipus quan s'usa `precision=16-mixed`), retallen `pred.clamp(0, 1)` per a `PSNR`/`SSIM`, registren les mètriques amb `self.log_dict` i retornen `{"high", "low", "pred"}` als callbacks.
- `configure_optimizers`: crida `self.optimizer_factory(self.parameters())`.

### `ImageLogger` i `ImageSaver` (`src/callbacks/images.py`)
- `ImageLogger`: a `on_validation_batch_end` (només al primer batch de cada època real, no en *sanity check*), concatena horitzontalment `high`, `bicubic_upsample(low)` i `pred`, i ho envia a TensorBoard sota `"Image comparison: Ref ~ Bic ~ Pred"`.
- `ImageSaver`: a `on_test_batch_end`, desa dins `<run_dir>/test_images/` tres fitxers per imatge: `<idx>_out.png`, `<idx>_low.png` i `<idx>_bic.png`.

---

## 7. Flux d'Execució: `train.py` i `test.py`

### Entrenament (`src/train.py`)
1. `load_dotenv()` carrega `DATA_DIR` i `LOG_DIR` del `.env` abans que Hydra resolgui els YAML.
2. `@hydra.main` llegeix `conf/config.yaml` amb els canvis de terminal i passa `cfg` a `train(cfg, run_dir)`.
3. `pl.seed_everything(cfg.seed, workers=True)` fixa totes les llavors aleatòries.
4. Instancia `datamodule`, `Experiment` (llegint `tile_size` i `tile_overlap` amb `cfg.get`), `TensorBoardLogger` (amb `log_hyperparams` i recompte de paràmetres) i els callbacks: `best_checkpoint` (millor `loss/validation`), `last_checkpoint` (última època) i `ImageLogger()`.
5. Executa `trainer.fit(experiment, datamodule=datamodule)`.

### Avaluació (`src/test.py`)
1. Llegeix amb `argparse` la carpeta `run_dir`, els `overrides` opcionals i `--checkpoint` (`best` o `last`).
2. Carrega `<run_dir>/.hydra/config.yaml` i hi fusiona els `overrides`.
3. Instancia `datamodule`, `Experiment` i `Trainer` amb `ImageSaver(run_dir / "test_images")`, i executa `trainer.test(..., ckpt_path=...)`.

---

## 8. Comandes Ràpides i Com Estendre el Projecte

```bash
# Preparar dataset (pre-talla train/ a 512x512; enllaça val/ i test/ 2K)
python -m src.data.prepare_dataset /ruta/originals /ruta/preparat --symlink-eval

# Entrenar canviant hiperparàmetres des de terminal
python -m src.train sampling=4 loss=l1 model.net.blocks=8 optimizer.lr=5e-4 nickname=exp1

# Executar un experiment predefinit de conf/experiment/
python -m src.train +experiment=srnet_x4_deep

# Avaluar els millors pesos sobre test/
python -m src.test logs/DIV2K/x4/YYYY-MM-DD/SRNet/exp1
```

- **Afegir un model nou**: crea la classe `nn.Module` a `src/models/`, afegeix el seu YAML a `conf/model/<nom>.yaml` i executa `python -m src.train model=<nom>`.
- **Provar una altra degradació**: afegeix una funció amb la mateixa signatura `(Tensor, int) -> Tensor` a `src/data/degradation.py` i passa-la a `DIV2K`.

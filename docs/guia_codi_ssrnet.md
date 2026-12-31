# Guia Completa del Codi d'SSR / LSSR (`SSRNet` sobre CAVE)

Manual d'arquitectura, precisió numèrica i funcionament de la part de **Superresolució Espectral (SSR)** i **Superresolució Espacial+Espectral (LSSR)** sobre `Lightning-Template` (**PyTorch Lightning + Hydra**).

*(Per a la part original de superresolució RGB sobre DIV2K, vegeu [`guia_codi_srnet.md`](./guia_codi_srnet.md).)*

---

## 1. Visió General i Filosofia de Disseny

El projecte manté el mateix principi d'**injecció de dependències** que la plantilla base, però afegeix peces opcionals per a dades multiespectrals (`3` canals RGB $\rightarrow$ `31` bandes `400–700 nm`):

- **Només `src/train.py` i `src/test.py` coneixen Hydra**: llegeixen la configuració YAML i instancien les peces.
- **`Experiment` (`src/base.py`) és agnòstic al tipus de tasca**: accepta opcionalment `metrics` (`build_ssr_metrics`) i `scheduler` (`CosineAnnealingLR`). Si no se li passen, es comporta exactament igual que abans amb DIV2K (`PSNR`/`SSIM` RGB).
- **Els callbacks visuals (`ImageLogger`, `ImageSaver`) s'adapten automàticament**: quan detecten més de 3 canals, projecten els cubs de 31 bandes a pseudo-RGB amb la matriu SRF del sensor per poder veure'ls a TensorBoard o en PNG, i a més guarden el cub complet `.npy` en test.

```mermaid
flowchart LR
    CFG["conf/experiment/ssr_cave_cnn.yaml + .env"] --> ENTRY["src/train.py / src/test.py"]
    ENTRY --> DM["CAVEDataModule (src/data/cave_dataset.py)"]
    ENTRY --> NET["SSRNet (src/models/ssrnet.py)"]
    ENTRY --> LOSS["SSRLoss (src/losses/ssr.py)"]
    ENTRY --> MET["build_ssr_metrics (src/metrics/ssr.py)"]
    ENTRY --> EXP["Experiment (src/base.py)"]
    ENTRY --> CB["ImageLogger / ImageSaver (src/callbacks/images.py)"]
    EXP --> OUT["test_images/{idx}_out.npy + test_metrics_*.json"]
    OUT --> TOOLS["src/inspect_bands.py & src/count_params.py"]
```

---

## 2. Estructura dels Fitxers d'SSR / LSSR

| Ruta | Responsabilitat |
| :--- | :--- |
| `conf/experiment/ssr_cave_cnn.yaml` | Recepta principal SSR: uneix `SSRNet` + `CAVE` + `SSRLoss` + `AdamW` + `CosineAnnealingLR` + `build_ssr_metrics` (`150` èpoques, `16-mixed`). |
| `conf/dataset/cave.yaml` | Paràmetres de `CAVEDataModule` (`task=ssr`, `patch_size=128`, `patches_per_scene=32`, `batch_size=8`, `use_cache=true`). |
| `conf/assets/cave_file_list.yaml` | Partició fixa per escena de CAVE: `20` *train* (inclou `watercolors_ms`), `6` *val* i `6` *test*. |
| `conf/assets/cave_spectral_response.csv` | Matriu de resposta espectral (**SRF**, `31 × 3`) d'una càmera Nikon D700 entre `400` i `700 nm`. |
| `conf/model/ssrnet.yaml` | Hiperparàmetres de `SSRNet` (`features=96`, `blocks=8`, `kernel_size=3`, `use_ca=true`, `sampling=${sampling}`). |
| `conf/loss/ssr.yaml` | Configuració d'`SSRLoss` (`w_charb=1.0`, `w_sam=0.05`, `w_srf=0.1`, `eps=1e-3`). |
| `conf/optimizer/adamw.yaml` | Fàbrica parcial d'`AdamW` (`lr=3.0e-4`, `weight_decay=1.0e-4`). |
| `src/data/cave_dataset.py` | `load_srf`, `CAVE` (lectura, simulació física RGB/LR, caché `.pt`, retalls i *augmentation* $D_4$) i `CAVEDataModule`. |
| `src/models/ssrnet.py` | `ChannelAttention`, `SpectralResBlock` (estil EDSR amb `GELU`) i `SSRNet`. |
| `src/losses/ssr.py` | `CharbonnierLoss`, `SAMLoss` i `SSRLoss` (totes calculades en `float32`). |
| `src/metrics/ssr.py` | `MeanBandPSNR`, `MeanBandSSIM`, `SpectralAngleMapper`, `ERGAS`, `MRAE` i `build_ssr_metrics`. |
| `src/callbacks/images.py` | `to_visual_rgb`, `ImageLogger` (TensorBoard) i `ImageSaver` (PNGs pseudo-RGB + cub `.npy`). |
| `src/inspect_bands.py` | Inspecció banda a banda (`400–700 nm`), taules/gràfics PSNR i corbes espectrals per píxel. |
| `src/count_params.py` | Recompte de paràmetres per submòdul i memòria des d'`hparams.yaml` o `.hydra/config.yaml`. |

---

## 3. Configuració amb Hydra (`conf/`)

Quan executes `python -m src.train +experiment=ssr_cave_cnn`, Hydra fa el següent:

1. Llegeix [`conf/config.yaml`](../conf/config.yaml) i hi aplica les sobreescriptures de [`conf/experiment/ssr_cave_cnn.yaml`](../conf/experiment/ssr_cave_cnn.yaml):
   - Substitueix `model=ssrnet`, `dataset=cave`, `loss=ssr`, `optimizer=adamw`.
   - Fixa `sampling: 1`, `tile_size: 512`, `tile_overlap: null`, `trainer.max_epochs: 150` i `trainer.precision: 16-mixed`.
   - Afegeix `metrics` (`src.metrics.ssr.build_ssr_metrics`) i `scheduler` (`CosineAnnealingLR`).
2. **`_partial_: true` tant a `optimizer` com a `scheduler`**:
   - A `adamw.yaml`, Hydra retorna una funció parcial a la qual `Experiment.configure_optimizers()` passa `self.parameters()`.
   - A `ssr_cave_cnn.yaml`, `scheduler` també té `_partial_: true`, perquè encara no existeix l'objecte optimitzador `opt`; `configure_optimizers()` l'instancia fent `self.scheduler_factory(opt)` amb `interval: "epoch"` (va baixant el *learning rate* de `3e-4` fins a `1e-6` en 150 èpoques).
3. **Carpeta d'execució i traçabilitat**:
   - Cada execució es guarda a `${log_dir}/${dataset.name}/x${sampling}/${now:%Y-%m-%d}/${model.name}/${nickname}`.
   - Dins s'hi desa `.hydra/config.yaml` (la configuració completa resolta), `hparams.yaml` (els hiperparàmetres registrats per Lightning) i `checkpoints/{best,last}.ckpt`.

---

## 4. Precisió Numèrica: Com funciona `16-mixed` i on forcem `float32`/`float64`

A [`conf/trainer/default.yaml`](../conf/trainer/default.yaml) i [`conf/experiment/ssr_cave_cnn.yaml`](../conf/experiment/ssr_cave_cnn.yaml) hi ha `precision: 16-mixed` (també visible al `hparams.yaml` de cada execució). **Això no vol dir que tot el model treballi en 16 bits**:

| Component | Tipus numèric | Per què? |
| :--- | :--- | :--- |
| **Pesos del model i optimitzador (`AdamW`)** | **`float32`** (`5,25 MB`) | Els pesos mestres i els estats de moment d'`AdamW` es guarden en `float32` perquè els passos petits d'actualització del gradient no es perdin per arrodoniment. |
| **Checkpoints (`.ckpt`)** | **`float32`** | En desar `best.ckpt` i `last.ckpt`, els pesos queden en precisió completa `float32`. |
| **Forward/backward de `Conv2d` (AMP)** | **`float16`** (*autocast*) | PyTorch AMP passa automàticament les convolucions a `float16` per aprofitar els *Tensor Cores* de la RTX 3060 (~1,5–2× més ràpid i quasi la meitat de VRAM en activacions). |
| **Funció de pèrdua (`SSRLoss`)** | **`float32`** explícit | A [`src/losses/ssr.py`](../src/losses/ssr.py), tant `CharbonnierLoss` (on `eps^2 = 1e-6` desapareixeria en `float16`), com `SAMLoss` (`acos`) i la projecció `SRF` converteixen a `.float()`. A `SAMLoss` es fa `clamp(-1+1e-6, 1-1e-6)` per evitar `NaN` al gradient d'`acos` prop d'1. |
| **Validació i Test (`Experiment`)** | **`float32`** explícit | A [`src/base.py`](../src/base.py#L94-L115), tant `validation_step` com `test_step` converteixen `pred` i `high` a `.float()` abans de mètriques i imatges. |
| **Angle espectral (`SpectralAngleMapper`)** | **`float64`** | En `float32`, $\arccos(1 - \delta) \approx \sqrt{2\delta}$ introdueix un error d'uns `0.006°` fins i tot quan `pred == target`. Calcular el `dot` i l'`acos` en `float64` (`eps=1e-12`) elimina aquest biaix. |
| **Sortida desada en test (`test_images/`)** | **`float32`** (`.npy`) / **`uint8`** (PNG) | El cub `{idx}_out.npy` es guarda en `float32` pur (sense *clamp* ni quantització), mentre que les vistes `_rgb.png` es quantitzen a 8 bits només per visualització. |

> Si mai necessites entrenar o avaluar sense AMP (per exemple en CPU o per depurar), pots sobreescriure-ho amb `trainer.precision=32-true`.

---

## 5. Dades i Simulació Física (`src/data/cave_dataset.py`)

### Carregament i anomalies de CAVE (`_load_one_scene`)
El dataset CAVE té 32 escenes de `512 × 512 × 31` bandes (`400–700 nm`, cada `10 nm`). La lectura gestiona dues peculiaritats conegudes de `complete_ms_data/`:
1. **Carpetes doblement niades i fitxers auxiliars**: `_resolve_scene_dir` suporta `<root>/<scene>/<scene>/*.png` i filtra estrictament `.png` (ignorant `Thumbs.db`, `*_RGB.bmp` i `*:Zone.Identifier`).
2. **Anomalia de `watercolors_ms`**: és l'única escena guardada en PNG `RGBA` de 8 bits (`uint8`, amb `R=G=B`), mentre les altres 31 estan en 16 bits (`I;16`, `uint16`). Es normalitza dividint per `255.0` o `65535.0` respectivament, i [`cave_file_list.yaml`](../conf/assets/cave_file_list.yaml) deixa `watercolors_ms` **només dins `train`** per no contaminar les mètriques de validació/test.

*(Nota: durant l'anàlisi de resultats també s'ha observat que el GT original de `superballs` té caigudes puntuals a `0.0` en alguns reflexos especulars molt intensos per saturació del sensor original de CAVE.)*

### Simulació física RGB i LSSR (`_simulate_scenes`)
1. `load_srf` llegeix la matriu `31 × 3`, la transposa a `(3, 31)` i normalitza cada fila perquè sumi `1.0` (un espectre blanc pla dóna `R=G=B=1.0`).
2. **Projecció a RGB**: `pan = einsum("rc,nchw->nrhw", srf, x)` seguida de quantització simulada a 8 bits (`0..255` $\rightarrow$ `[0, 1]`), imitant una càmera real.
3. **Diferència entre `task="ssr"` i `task="lssr"`**:
   - En **SSR pura** (`sampling=1`, `task="ssr"`): no es redueix la resolució espacial (`lr = x`, `lssr = pan`); entrada `3 × 512 × 512` $\rightarrow$ sortida `31 × 512 × 512`.
   - En **LSSR** (`sampling > 1`, `task="lssr"`): s'aplica primer un **desenfocament òptic gaussià** per banda (`sigma = 0.5 * sampling`, nucli senar amb `groups=31`), es redueix `scale_factor = 1 / sampling` (bilinear) i després es projecta a RGB (`lssr`) i es quantitza a 8 bits.

### Caché atòmica, retalls alineats i *augmentation* $D_4$
- **Validació d'arguments**: `CAVE.__init__` valida que `task="ssr"` només s'usi amb `sampling=1`; per a `sampling >= 2` exigeix `dataset.datamodule.task=lssr` amb un missatge d'error explícit.
- **Caché `.pt`**: cada split i escala es desa una sola vegada a `complete_ms_data/cache/{subset}_x{sampling}.pt` mitjançant escriptura atòmica (fitxer temporal + `os.replace`) perquè les execucions següents arrenquin en mil·lisegons sense descodificar 992 PNGs cada vegada.
- **Retalls alineats (`__getitem__`)**: en `train` (`patch_size=128`, `patches_per_scene=32`), calcula la finestra en coordenades de l'entrada (`p_lr = patch_size // scale`) i multiplica per `scale` al cub `high` perquè fins i tot en LSSR entrada i referència quedin alineades píxel a píxel.
- **Simetries $D_4$ (`augment=True`)**: flips H/V i transposició aplicats conjuntament a `(high, low)`. En `val` i `test`, es lliuren sempre les **escenes senceres `512 × 512`** (`batch_size=1`).

---

## 6. Arquitectura d'`SSRNet` (`src/models/ssrnet.py`)

```mermaid
flowchart LR
    LOW["Entrada low (B, 3, H/r, W/r)"] --> UP{"sampling > 1?"}
    UP -- "Sí (LSSR)" --> BIC["Interpolació bicúbica x sampling -> (B, 3, H, W)"]
    UP -- "No (SSR x1)" --> X["x (B, 3, H, W)"]
    BIC --> X
    X --> SKIP["spectral_skip: Conv1x1 (3 -> 31)"]
    X --> INP["in_proj: Conv3x3 (3 -> 96)"]
    INP --> BODY["8 x SpectralResBlock (features=96, GELU + CA)"]
    BODY --> OUTP["out_proj: Conv3x3 (96 -> 31)"]
    SKIP --> ADD(("+"))
    OUTP --> ADD
    ADD --> PRED["Sortida pred (B, 31, H, W)"]
```

### Peces principals i decisions de disseny
1. **Connexió residual global (`spectral_skip`)**: `Conv2d(3, 31, kernel_size=1)` aprèn la millor transformació lineal píxel a píxel `3 -> 31` (l'equivalent espectral del `bic + residu` d'`SRNet`). El tronc convolucional només ha d'afegir les correccions espacials i no lineals (`skip + res`).
2. **`SpectralResBlock` estil EDSR (sense `ReLU` final)**:
   - Dins el bloc: `Conv3x3 -> GELU -> Conv3x3 -> ChannelAttention -> + x`.
   - **Per què `GELU` i per què NO posar `ReLU` després de `x + res`?**: en xarxes sense `BatchNorm`, una `ReLU` després de la suma residual pot matar neurones (*Dying ReLU*) i bloqueja que el bloc resti intensitat (correccions negatives). Deixar la sortida residual sense activació permet sumar i restar lliurement sobre `x`, mentre que `GELU` dins el bloc evita gradients zero bruscos prop de `0`. (La no-linealitat global de tota la xarxa continua garantida perquè totes les capes internes dins dels 8 blocs tenen `GELU` + `ChannelAttention`).
3. **`ChannelAttention` (*Squeeze-and-Excitation*)**:
   - `AdaptiveAvgPool2d(1)` resumeix cada un dels `96` canals en un escalar mitjà global (`(B, 96, 1, 1)`).
   - Un petit MLP `1×1` (`96 -> hidden=12 -> GELU -> 96 -> Sigmoid`) aprèn **factors d'importància entre `0` i `1`** per ponderar quins canals interns convé potenciar o atenuar segons el tipus d'escena.
4. **Per què encadenar `8` blocs amb `ChannelAttention` dins `self.body`?**
   - **Refinament progressiu**: cada bloc aprèn una petita correcció (`x + CA(res)`) mentre el camp receptiu s'eixampla de `5×5` fins a **`37×37` píxels**.
   - **Selecció de canals a cada nivell**: els primers blocs extrauen vores/colors simples i els últims combinen textures i materials. Posar `CA` a cada bloc permet apagar canals irrellevants i potenciar els útils abans de passar al bloc següent (només `+19.296` pesos en els 8 blocs, un `1,4%` del total).
   - **Gradients sans (`1 + f'(x)`)**: en encadenar blocs ($y_2 = y_1 + f_2(y_1)$), les derivades es multipliquen: $(1+f_2')(1+f_1') = 1 + f_1' + f_2' + f_2'f_1'$. Com que $1 \times 1 \times \dots \times 1 = 1$, el terme directe val sempre **`1`** (no `2` ni `8`) i actua com a autopista perquè la senyal d'error arribi viva des del bloc 8 fins al bloc 1 sense esvair-se ni explotar, sense cap `ReLU` final que la talli a `0`.
5. **Camp receptiu i recompte de pesos**:
   - Amb `in_proj` (`3×3`), `8` blocs $\times$ `2` convolucions (`3×3`) i `out_proj` (`3×3`), el camp receptiu espacial local és de radi `1 + 16 + 1 = 18` píxels $\Rightarrow$ **`37 × 37` píxels**.
   - Nombre total de paràmetres (amb `features=96, blocks=8, use_ca=true`): **`1.377.563`** pesos (`5,25 MB` en `float32`; independent de `sampling` perquè la interpolació bicúbica no té paràmetres). Vegeu [`calcul_parametres.md`](./calcul_parametres.md).

---

## 7. Funció de Pèrdua i Mètriques (`src/losses/ssr.py` i `src/metrics/ssr.py`)

### `SSRLoss` (combinació de 3 termes en `float32`)
$$\mathcal{L} = w_{\text{charb}}\,\mathcal{L}_{\text{Charbonnier}} + w_{\text{sam}}\,\mathcal{L}_{\text{SAM}} + w_{\text{srf}}\,\mathcal{L}_{\text{SRF}}$$

- **`CharbonnierLoss`** (`w_charb = 1.0`, `eps = 1e-3`): $\sqrt{(\hat{Y} - Y)^2 + \varepsilon^2}$. Com L1 (manté vores nítides), però suau a prop de zero perquè el gradient sigui estable amb `16-mixed`.
- **`SAMLoss`** (`w_sam = 0.05`): penalitza l'angle (en radians) entre el vector de 31 bandes predit i el real a cada píxel. Força que la *forma espectral* sigui correcta tant en píxels brillants com en zones d'ombra.
- **Consistència física RGB (`w_srf = 0.1`)**: comprova que $\|\text{SRF}\cdot\hat{Y} - \text{SRF}\cdot Y\|_1$ sigui petita: si tornem a projectar el cub de 31 bandes predit amb la càmera Nikon D700, ha de donar el mateix color RGB que l'entrada real.

### Mètriques d'avaluació (`build_ssr_metrics`)
Sigui $Y \in [0, 1]^{C \times H \times W}$ el cub real i $\hat{Y} \in [0, 1]^{C \times H \times W}$ la predicció (amb $C = 31$ bandes i $N = H \cdot W$ píxels per banda):

- **`MeanBandPSNR`** (dB, $\uparrow$): calcula el PSNR de cada banda $c$ per separat (`data_range` $L = 1.0$, $\varepsilon = 10^{-10}$) i en fa la mitjana:
  $$\text{MSE}_c = \frac{1}{H W}\sum_{h=1}^{H}\sum_{w=1}^{W}(\hat{Y}_{c,h,w} - Y_{c,h,w})^2$$
  $$\text{mPSNR} = \frac{1}{C}\sum_{c=1}^{C} 10 \log_{10}\!\left(\frac{L^2}{\text{MSE}_c + \varepsilon}\right)$$

- **`MeanBandSSIM`** (`[0, 1]`, $\uparrow$): aplana `(B, C, H, W)` a `(B*C, 1, H, W)` i calcula l'SSIM 2D banda a banda (finestra gaussiana local amb mitjanes $\mu$, variàncies $\sigma^2$, covariància $\sigma_{\hat{y}y}$ i constants d'estabilitat $c_1, c_2$):
  $$\text{SSIM}_c(\hat{Y}_c, Y_c) = \frac{(2\mu_{\hat{y}}\mu_y + c_1)(2\sigma_{\hat{y}y} + c_2)}{(\mu_{\hat{y}}^2 + \mu_y^2 + c_1)(\sigma_{\hat{y}}^2 + \sigma_y^2 + c_2)}, \qquad \text{mSSIM} = \frac{1}{C}\sum_{c=1}^{C}\text{SSIM}_c$$

- **`SpectralAngleMapper` (`SAM`)** (graus, $\downarrow$, `0°` = forma espectral idèntica): tracta cada píxel $i$ com un vector en $\mathbb{R}^{31}$ i calcula l'angle mitjà en `float64` ($\varepsilon = 10^{-12}$):
  $$\text{SAM} = \frac{1}{H W}\sum_{i=1}^{H W} \frac{180}{\pi}\arccos\!\left(\frac{\hat{\mathbf{y}}_i \cdot \mathbf{y}_i}{\|\hat{\mathbf{y}}_i\|_2\,\|\mathbf{y}_i\|_2 + \varepsilon}\right)$$

- **`ERGAS`** ($\downarrow$, `0` = perfecte): error relatiu global en percentatge normalitzat per la intensitat mitjana $\mu_c$ de cada banda i pel factor d'escala espacial $r$ (`ratio`, amb $\varepsilon = 10^{-8}$):
  $$\text{ERGAS} = \frac{100}{r}\sqrt{\frac{1}{C}\sum_{c=1}^{C}\frac{\text{MSE}_c}{\mu_c^2 + \varepsilon}}$$
  *(Molt sensible a bandes fosques o amb error extrem; comentada en detall a [`src/metrics/ssr.py`](../src/metrics/ssr.py#L95-L141)).*

- **`MRAE`** ($\downarrow$, mètrica oficial NTIRE SSR): mitjana de l'error relatiu absolut sobre totes les bandes i píxels ($\varepsilon = 10^{-3}$):
  $$\text{MRAE} = \frac{1}{C H W}\sum_{c=1}^{C}\sum_{h=1}^{H}\sum_{w=1}^{W} \frac{|\hat{Y}_{c,h,w} - Y_{c,h,w}|}{|Y_{c,h,w}| + \varepsilon}$$

---

## 8. Experiment, Visualització i Eines d'Anàlisi

### `Experiment` (`src/base.py`) i inferència per rajoles (`src/models/tiling.py`)
- En validació i test, `Experiment.predict_eval` passa per `tiled_forward(self.net, low, scale, tile_size, tile_overlap)`.
- Amb escenes CAVE de `512 × 512` i `tile_size=512`, tota la imatge cap en **1 sola rajola** (`tiled_forward` executa `self.net(low)` directament sense partir). Si mai avalues imatges més grans o baixes `tile_size`, el *tiling* s'activa tot sol amb el marge automàtic calculat segons el camp receptiu i suporta `C_out != C_in` (`3 → 31`).
- En càlcul de mètriques es fa sempre `pred.clamp(0, 1)` sobre tensors `.float()`.

### `ImageLogger` i `ImageSaver` (`src/callbacks/images.py`)
- **`to_visual_rgb(tensor, srf, gamma=2.2)`**: projecta un cub de 31 bandes a RGB lineal mitjançant `srf` i aplica correcció gamma $x^{1/2.2}$ perquè les imatges es vegin naturals a pantalla (si no hi ha `srf`, agafa les bandes `[25, 14, 5]`).
- **`ImageSaver` en test**: per a cada escena `idx` (0..5) desa dins `<run_dir>/test_images/`:
  - `{idx}_ref_rgb.png`: referència (`high`, cub GT projectat a pseudo-RGB).
  - `{idx}_in_rgb.png`: entrada RGB (`low`, quantitzada a 8 bits per la simulació de sensor i, en LSSR, reescalada bicúbicament per comparar).
  - `{idx}_out_rgb.png`: predicció de la xarxa projectada a pseudo-RGB.
  - **`{idx}_out.npy`**: el cub sencer **`(31, 512, 512)` en `float32`** per a l'anàlisi quantitativa de totes les bandes.

### Eines complementàries (`inspect_bands.py` i `count_params.py`)
- **`src/inspect_bands.py`**: llegeix `<run_dir>/.hydra/config.yaml` i `{idx}_out.npy` (aplicant-hi el mateix `clip(0, 1)` que `test_step`), compara contra el GT de `CAVEDataModule` i genera dins `<run_dir>/band_inspection/`:
  - `psnr_per_band.csv`, `psnr_per_band.png` i `summary.json`.
  - `{idx}_{escena}_key_bands.png` (6 bandes clau `420–700 nm`, `Ref | Pred | Error x5` en mapa Inferno).
  - `{idx}_{escena}_all_31_bands.png` (full de contacte complet amb les 31 bandes).
  - `{idx}_{escena}_spectra.png` i `_spectra.csv` (corbes espectrals de 3 píxels representatius seleccionats automàticament o passats amb `--points y,x`).
- **`src/count_params.py`**: instancia `cfg.model.net` des d'`hparams.yaml`, `.hydra/config.yaml` o carpeta d'execució i mostra el desglossament de paràmetres per submòdul i memòria.

---

## 9. Comandes Ràpides i Com Estendre la Part d'SSR

```bash
# 1) Entrenar el baseline SSR pura (x1) sobre CAVE
python -m src.train \
  +experiment=ssr_cave_cnn nickname=baseline_ssr

# 2) Entrenar LSSR conjunta espacial + espectral (ex. x2 o x4)
# Important: activar task=lssr quan sampling >= 2!
python -m src.train \
  +experiment=ssr_cave_cnn sampling=2 dataset.datamodule.task=lssr nickname=lssr_x2_baseline

# 3) Avaluar en test (genera test_metrics_best.json + test_images/)
python -m src.test \
  logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr

# 4) Inspeccionar totes les 31 bandes, PSNR per longitud d'ona i corbes espectrals
python -m src.inspect_bands \
  logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr

# 5) Comptar paràmetres des de hparams.yaml o .hydra/config.yaml
python -m src.count_params \
  logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr/hparams.yaml
```

### Com fer proves i estendre el projecte sense trencar res
- **Estudis d'ablació ràpids** (sense tocar codi):
  - Sense *Channel Attention*: `model.net.use_ca=false`
  - Sense pèrdua `SAM` o sense consistència `SRF`: `loss.w_sam=0` / `loss.w_srf=0`
  - Canviant capacitat: `model.net.features=128 model.net.blocks=12`
- **Afegir un nou model espectral** (ex. U-Net espectral o MST++):
  1. Implementa el nou `nn.Module` dins `src/models/<nom>.py` respectant l'entrada `(B, 3, H/r, W/r)` i sortida `(B, 31, H, W)`.
  2. Crea el fitxer `conf/model/<nom>.yaml` apuntant `_target_` a la nova classe.
  3. Llança `python -m src.train +experiment=ssr_cave_cnn model=<nom> nickname=<nom>_ssr`. Tot el pipeline (dades, `SSRLoss`, mètriques, *checkpoints*, `test.py`, `inspect_bands.py` i `count_params.py`) funcionarà automàticament sense cap canvi addicional.

# Guia del Model de Difusió Condicional (`DiffusionExperiment` + SR3 UNet)

Manual complet d'arquitectura, fonaments matemàtics i funcionament del sistema de **difusió condicional (DDPM i DDIM)** implementat sobre `Lightning-Template` amb la **UNet d'SR3 (Janspiry)**.

*(Obre aquest fitxer i prem **`Ctrl+Shift+V`** per veure els diagrames Mermaid renderitzats. Per a la guia d'`SSRNet`, vegeu [`guia_codi_ssrnet.md`](./guia_codi_ssrnet.md). Per a la intuïció matemàtica de Tweedie, *score*, SDE vs ODE/DDIM i la mida de CAVE, vegeu [`notes_intuicio_difusio.md`](./notes_intuicio_difusio.md).)*

---

## 1. Visió General: Per què una nova classe de Lightning?

A diferència de [`Experiment`](../src/base.py) (que fa regressió directa en una sola passada `pred = net(low)`), un model de difusió té un cicle d'entrenament i inferència completament diferent:

| Aspecte | `Experiment` (`src/base.py`) | `DiffusionExperiment` (`src/diffusion.py`) |
| :--- | :--- | :--- |
| **Què prediu la xarxa?** | Directament la imatge neta $\hat{Y}$ | El **soroll gaussià** $\hat{\varepsilon}$ afegit a $x_t$ |
| **Rang intern de valors** | `[0, 1]` | **`[-1, 1]`** (simètric respecte a $\mathcal{N}(0, I)$) |
| **Entrada de la xarxa** | Només `low` (`3` canals) | `cat([x_t, cond], dim=1)` (`31 + 3 = 34` a CAVE; `3 + 3 = 6` a DIV2K) + pas temporal `t` |
| **Validació i Test** | 1 passada `net(low)` | **Bucle iteratiu invers** partint de soroll pur (**DDIM** o **DDPM**) |

Separar-ho a [`src/diffusion.py`](../src/diffusion.py) manté intacte tot el codi de `SRNet` i `SSRNet`, i permet reutilitzar directament `CAVEDataModule`, `DIV2KDataModule`, `build_ssr_metrics`, `ImageLogger`, `ImageSaver`, `src/test.py`, `src/inspect_bands.py` i `src/count_params.py`.

A [`src/train.py`](../src/train.py) i [`src/test.py`](../src/test.py), si la configuració Hydra defineix una secció `lightning:`, s'instancia aquella classe (`DiffusionExperiment`); si no existeix, s'utilitza el clàssic `Experiment`.

```mermaid
flowchart LR
    CFG["conf/experiment/diffusion_cave_sr3.yaml"] --> ENTRY["src/train.py / src/test.py"]
    ENTRY --> DM["CAVEDataModule (o DIV2KDataModule)"]
    ENTRY --> UNET["SR3 UNet (src/models/sr3_unet.py)"]
    ENTRY --> DIFF["DiffusionExperiment (src/diffusion.py)"]
    DIFF --> TR["Train: q_sample + loss(eps_pred, eps)"]
    DIFF --> EVAL["Val / Test: sample_ddim o sample_ddpm"]
    EVAL --> OUT["Mètriques SSR + ImageLogger / ImageSaver (.npy i PNG)"]
    OUT --> TOOLS["src/inspect_bands.py & src/count_params.py"]
```

---

## 2. Fitxers implicats

| Ruta | Responsabilitat |
| :--- | :--- |
| [`src/models/sr3_unet.py`](../src/models/sr3_unet.py) | Implementació fidel de la UNet d'SR3 (Janspiry) amb injecció temporal (`PositionalEncoding`, `FeatureWiseAffine`, `ResnetBlock`, `SelfAttention`). |
| [`src/diffusion.py`](../src/diffusion.py) | `make_beta_schedule` (`linear` / `cosine`) i `DiffusionExperiment(pl.LightningModule)` amb entrenament DDPM, mostreig **DDPM** i **DDIM**, *padding* i *tiling*. |
| [`conf/model/sr3_unet.yaml`](../conf/model/sr3_unet.yaml) | Hiperparàmetres de la UNet (`in_channel=34`, `out_channel=31`, `inner_channel=32`, `channel_mults=[1,2,4,8]`, `res_blocks=2`, `attn_res=[16]`). |
| [`conf/experiment/diffusion_cave_sr3.yaml`](../conf/experiment/diffusion_cave_sr3.yaml) | Recepta completa per entrenar difusió sobre CAVE (`timesteps=1000`, `cosine`, `L1Loss`, `AdamW lr=1e-4`, `val_sampler=ddim`, `ddim_steps=50`). |
| [`src/train.py`](../src/train.py), [`src/test.py`](../src/test.py) | Instancien `cfg.lightning` quan és present (retrocompatibles al 100% amb `Experiment`). |

---

## 3. Com funciona `DiffusionExperiment` (`src/diffusion.py`)

### 3.1 Normalització i condicionament estil SR3
1. **Escalat a `[-1, 1]`**:
   - `scale_to_diffusion(x) = 2x - 1` converteix tant `high` ($x_0$) com `low` de `[0, 1]` a `[-1, 1]`.
   - En acabar el mostreig invers, `scale_from_diffusion(x) = ((x + 1) / 2).clamp(0, 1)` retorna el tensor a `[0, 1]` abans de calcular `PSNR`/`SSIM`/`SAM`/`ERGAS`/`MRAE` o passar-lo als callbacks.
2. **Condicionament (`prepare_condition`)**:
   - Si `sampling > 1` (LSSR `×2`/`×4` o DIV2K), `low` s'escala espacialment fins a la mida de `high` mitjançant **interpolació bicúbica** (`F.interpolate(..., mode="bicubic")`).
   - Si `sampling == 1` (SSR pura), `low` ja té la mateixa resolució `H × W` que `high`.
   - Finalment es concatena pel canal amb la mostra sorollosa:
     $$\text{net\_in} = \text{concat}([x_t,\; \text{cond}],\; \text{dim}=1)$$
     donant forma `(B, 31 + 3, H, W) = (B, 34, H, W)` en CAVE, o `(B, 6, H, W)` en DIV2K.

### 3.2 Calendari de soroll (`make_beta_schedule`)
Defineix quanta variància $\beta_t$ s'afegeix a cada pas $t \in \{0, \dots, T-1\}$ (per defecte $T = 1000$):
- **`cosine`** *(per defecte, Nichol & Dhariwal 2021)*: destrueix la informació de manera més suau al principi i conserva millor els detalls fins que el calendari lineal.
- **`linear`** *(DDPM original)*: interpola linealment entre `beta_start=1e-4` i `beta_end=2e-2`.

A partir de $\alpha_t = 1 - \beta_t$ i $\bar{\alpha}_t = \prod_{s=0}^{t} \alpha_s$, totes les constants es calculen en **`float64`** i es registren com a *buffers* `float32` (`register_buffer`) perquè viatgin automàticament a la GPU amb el model.

### 3.3 Entrenament (`training_step`)

```mermaid
flowchart LR
    H["high x_0 en [-1, 1]"] --> QS["q_sample: x_t = sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*eps"]
    T["t ~ Uniform(0, T-1)"] --> QS
    EPS["eps ~ N(0, I)"] --> QS
    L["low -> bicubic (si cal) -> cond en [-1, 1]"] --> CAT["Concat canal: [x_t, cond]"]
    QS --> CAT
    CAT --> UNET["SR3 UNet(net_in, t)"]
    T --> UNET
    UNET --> EP["eps_pred"]
    EP --> LOSS["Loss(eps_pred, eps) (L1 / MSE)"]
    EPS --> LOSS
```

A cada batch d'entrenament:
1. Es tria un pas aleatori $t \sim \mathcal{U}\{0, \dots, T-1\}$ independent per a cada pegat del batch.
2. Es genera soroll $\varepsilon \sim \mathcal{N}(0, I)$ i es calcula directament en un sol salt la imatge sorollosa:
   $$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$$
3. La UNet rep `[x_t, cond]` i `t`, i prediu $\hat{\varepsilon}$.
4. S'optimitza `loss(eps_pred, eps)` (per defecte `L1Loss`, com a l'article SR3; es pot canviar a `loss=mse` per terminal).

### 3.4 Mostreig invers en validació i test: DDPM i DDIM

En inferència no tenim $x_0$: partim de soroll pur $x_{T-1} \sim \mathcal{N}(0, I)$ i anem netejant la imatge condicionats per `cond`. A cada pas, estimem $\hat{x}_0$ a partir de $\hat{\varepsilon}$ (i opcionalment el retallem dins `[-1, 1]` amb `clip_denoised=True` per evitar divergències):

$$\hat{x}_0 = \text{clip}\!\left(\frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\varepsilon}}{\sqrt{\bar{\alpha}_t}},\; -1,\; 1\right)$$

#### Esquema 1: **DDPM** (`sample_ddpm`, Ho et al., 2020)
Recorre **tots els $T$ passos** ($t = T-1, T-2, \dots, 0$). Calcula la mitjana posterior exacta $q(x_{t-1} \mid x_t, \hat{x}_0)$:
$$\tilde{\mu}_t = \frac{\beta_t \sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_t}\,\hat{x}_0 + \frac{(1 - \bar{\alpha}_{t-1})\sqrt{\alpha_t}}{1 - \bar{\alpha}_t}\,x_t$$
i per a cada pas $t > 0$ afegeix soroll gaussià escalat per la variància posterior $\tilde{\beta}_t$:
$$x_{t-1} = \tilde{\mu}_t + \sqrt{\tilde{\beta}_t}\,z, \qquad z \sim \mathcal{N}(0, I)$$

#### Esquema 2: **DDIM** (`sample_ddim`, Song et al., 2021)
Selecciona una subseqüència uniforme de **`ddim_steps`** passos (ex. `50` passos de `999` fins a `0`) i salta directament de $t$ a $t_{\text{prev}}$ mitjançant l'equació (12) de DDIM:
$$\sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{prev}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{prev}}}}\right)}$$
$$x_{t_{\text{prev}}} = \sqrt{\bar{\alpha}_{t_{\text{prev}}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{prev}}} - \sigma_t^2}\,\hat{\varepsilon}_{\text{eff}} + \sigma_t\,z$$

- Amb **`ddim_eta = 0.0`** (per defecte): $\sigma_t = 0$, el procés és **100% determinista** (mateixa llavor $\Rightarrow$ exactament la mateixa sortida) i ~**20× més ràpid** que DDPM.
- Amb **`ddim_eta = 1.0`** i `ddim_steps = T`: recupera la variància estocàstica de DDPM.

#### Comparativa pràctica (sobre CAVE `512 × 512`, `SR3UNet` 15,2 M a la RTX 3060)

| Sampler | Passos | Estocàstic? | Temps / imatge `512×512` | 6 escenes CAVE | Ús recomanat |
| :--- |---:|:---:|---:|---:| :--- |
| **DDIM (`eta=0`)** | `50` | No | `~4,8 s` | `~29 s` | Validació durant entrenament i test ràpid |
| **DDPM** | `1000` | Sí | `~96 s` | `~9,5 min` | Avaluació final comparativa en test |

### 3.5 Detalls clau d'estabilitat i precisió
- **Validació reproduïble**: `validation_step` usa una llavor fixa (`sample_seed + batch_idx`) tant per calcular `loss/validation` com per mostrejar amb DDIM, de manera que `ModelCheckpoint(monitor="loss/validation")` i les mètriques entre èpoques no oscil·lin per atzar.
- **Freqüència de validació**: `check_val_every_n_epoch: 10` evita executar 6 mostrejos DDIM a cada època.
- **Precisió mixta segura**: amb `precision: 16-mixed`, les convolucions de la UNet corren en `float16` (AMP), però tota l'aritmètica del bucle invers (`q_sample`, `x0_pred`, `mean`, `sigma`, `x`) s'executa en **`float32`** per no acumular errors d'arrodoniment al llarg de 50 o 1000 passos.
- ***Padding* i *tiling* automàtics**: si una imatge no és múltiple de `unet_divisor` (`16`), `predict_eps` aplica *reflect padding* i retalla la sortida a la mida exacta; si supera `tile_size` (`512`, p. ex. imatges 2K de DIV2K), `sample` processa automàticament per rajoles solapades (`tile_overlap=32`).

---

## 4. Arquitectura de la UNet d'SR3 (`src/models/sr3_unet.py`)

La UNet manté fidelment tots els blocs originals de [`Janspiry/Image-Super-Resolution-via-Iterative-Refinement`](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement/blob/master/model/sr3_modules/unet.py) sense afegir-hi cap mòdul extra:

```mermaid
flowchart TD
    TIME["Pas temporal t (B,)"] --> MLP["noise_level_mlp: PositionalEncoding -> Linear -> Swish -> Linear"]
    IN["Entrada cat([x_t, cond]): (B, 34, H, W)"] --> C0["Conv3x3 (34 -> inner_channel)"]
    C0 --> ENC["Encoder (downs): 4 nivells [1, 2, 4, 8] x 2 ResnetBlocWithAttn + Downsample"]
    MLP --> ENC
    ENC --> MID["Bottleneck (mid): ResnetBlocWithAttn (amb SelfAttention) + ResnetBlocWithAttn"]
    MLP --> MID
    MID --> DEC["Decoder (ups): 4 nivells [8, 4, 2, 1] x 3 ResnetBlocWithAttn + Upsample"]
    MLP --> DEC
    ENC -- "Skip connections concatenades" --> DEC
    DEC --> FINAL["final_conv: GroupNorm -> Swish -> Conv3x3 (inner_channel -> 31)"]
    FINAL --> OUT["Soroll predit eps_pred: (B, 31, H, W)"]
```

### Paper de cada bloc intern
- **`PositionalEncoding`**: transforma el pas temporal `t` en un vector sinusoïdal de dimensió `inner_channel` (mateixa idea que els Transformers) perquè la xarxa sàpiga si està netejant soroll molt fort ($t \approx 999$) o detalls molt fins ($t \approx 10$).
- **`FeatureWiseAffine`**: projecta l'embedding temporal i el suma (o aplica escala/desplaçament FiLM) dins de cada `ResnetBlock`, entre `block1` i `block2`.
- **`Block` i `ResnetBlock`**: cada bloc fa `GroupNorm -> Swish -> Dropout -> Conv3x3`. `GroupNorm(groups, dim)` divideix els canals de **cada imatge per separat** en `groups` grups (ex. `32` canals en `16` grups de `2`) i normalitza cada grup a mitjana `0` i desviació `1` (+ escala/biaix entrenables `2 × dim`). A diferència de `BatchNorm`, no barreja imatges del batch i funciona igual de bé amb `batch_size = 4` o `1`.
- **`SelfAttention`**: atenció espacial 2D (`Q, K, V` amb `Conv1x1` + `softmax` sobre totes les posicions espacials), activada només a la resolució més baixa (`attn_res=[16]` i al bloc central `mid`) per capturar context global sense disparar el consum de VRAM.
- **`Downsample` / `Upsample`**: `Conv3x3(stride=2)` a l'encoder i `Upsample(nearest, x2) + Conv3x3` al decoder.

---

## 5. Benchmark real de VRAM i velocitat a la RTX 3060 (6 GiB)

Per respondre si la UNet d'SR3 es pot entrenar a la GPU disponible (`NVIDIA GeForce RTX 3060 Laptop GPU`, `6144 MiB`), s'han mesurat 4 configuracions de la mateixa classe `UNet` en `16-mixed` sobre CAVE (`34 -> 31` canals):

| Configuració SR3 UNet | Paràmetres | Train (`128×128`) | Eval (`1×512×512`) | 50 passos DDIM / img |
| :--- |---:|---:|---:|---:|
| `ch=64, [1,2,4,8,8], rb=3, attn=[16]` *(heavy)* | `128,84 M` | `3114 MiB` (`bs=4`, 1,87 s/pas) | `3138 MiB` | `18,6 s` |
| `ch=32, [1,2,4,8,8], rb=3, attn=[8]` *(default Janspiry)* | `32,25 M` | `1383 MiB` (`bs=4`, 0,37 s/pas) | `1041 MiB` | `7,5 s` |
| `ch=64, [1,2,4,8], rb=2, attn=[16]` *(mitjana)* | `60,69 M` | `2147 MiB` (`bs=4`, 0,21 s/pas) | `1920 MiB` | `10,0 s` |
| **`ch=32, [1,2,4,8], rb=2, attn=[16]` *(defecte configurat)*** | **`15,20 M`** | **`1022 MiB`** (`bs=4`, 0,13 s/pas) / **`1939 MiB`** (`bs=8`, 0,31 s/pas) | **`724 MiB`** | **`4,8 s`** |

**Conclusió pràctica**: totes hi caben sense OOM en `16-mixed`. La configuració **`15,20 M`** s'ha fixat per defecte a [`conf/model/sr3_unet.yaml`](../conf/model/sr3_unet.yaml) perquè entrena ~14× més ràpid que la de `128 M`, deixa més de `4 GiB` de marge de VRAM i redueix el risc de memorització sobre les 20 escenes d'entrenament de CAVE.

---

## 6. Comandes ràpides d'ús

```bash
# (Amb l'entorn virtual activat)
# 1) Entrenar difusió SSR pura (x1) sobre CAVE
python -m src.train +experiment=diffusion_cave_sr3 nickname=diff_sr3_x1

# 2) Entrenar difusió LSSR (x2, puja la condició RGB 256->512 abans de concatenar)
python -m src.train +experiment=diffusion_cave_sr3 \
  sampling=2 dataset.datamodule.task=lssr nickname=diff_sr3_x2

# 3) Provar la mida per defecte del repo de Janspiry (32,25 M paràmetres)
python -m src.train +experiment=diffusion_cave_sr3 \
  model.net.channel_mults='[1,2,4,8,8]' model.net.res_blocks=3 \
  model.net.attn_res='[8]' model.net.norm_groups=32 nickname=diff_sr3_32m

# 4) Avaluar en test amb DDIM (50 passos, ràpid -> desa test_metrics_best_ddim50.json)
python -m src.test logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1 \
  lightning.test_sampler=ddim lightning.ddim_steps=50

# 5) Avaluar el mateix checkpoint amb DDPM complet (1000 passos -> desa test_metrics_best_ddpm.json)
python -m src.test logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1 \
  lightning.test_sampler=ddpm

# 6) Inspeccionar les 31 bandes i comptar paràmetres (mateixes eines que SSRNet)
python -m src.inspect_bands logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1
python -m src.count_params logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1/hparams.yaml

# 7) (Opcional) Executar el mateix esquema de difusió sobre DIV2K RGB (6 -> 3)
python -m src.train +experiment=diffusion_cave_sr3 \
  dataset=div2k sampling=4 model.net.in_channel=6 \
  metrics=null nickname=diff_div2k_x4
```

*(Nota: [`src/test.py`](../src/test.py) valida els overrides en mode *struct*, imprimeix el sampler actiu abans de començar i diferencia el nom del fitxer `test_metrics_<checkpoint>_<sampler>.json` per no sobreescriure DDIM amb DDPM. Per al desglossament exacte de paràmetres d'`SR3UNet`, vegeu [`calcul_parametres.md`](./calcul_parametres.md).)*

# Anàlisi del col·lapse en mostreig invers de la difusió SR3 ($t = 999$) i solucions proposades

**Projecte:** Super-Resolució Espectral (SSR) sobre CAVE (`RGB 3 canals → 31 bandes espectrals`)  
**Model analitzat:** `SR3UNet` (15,20 M paràmetres) + `DiffusionExperiment` (`src/diffusion.py`)  
**Objectiu d'aquest document:** Exposar la causa matemàtica i experimental per la qual el model de difusió entrenat 200 èpoques obté mètriques baixes (`6–9 dB`) malgrat aprendre correctament el *denoising*, i consultar quina mesura convé adoptar abans d'invertir ~4–5 hores de GPU en l'entrenament de 1000 èpoques.

---

## 1. Resum executiu

Després d'entrenar `SR3UNet` sobre CAVE (`x1`, SSR pura) durant 200 èpoques (`32.000` passos, ~59 min en RTX 3060), vam fer un diagnòstic intern del *checkpoint* `best.ckpt` per comprovar si els mals resultats de test (`6,23 dB` amb DDIM-50; `9,65 dB` amb DDPM-1000) es devien únicament a falta d'èpoques o a algun problema numèric/estructural de l'esquema de difusió.

La conclusió principal del diagnòstic és que **la xarxa U-Net sí que està aprenent a eliminar soroll**, però el mostreig invers des de soroll pur ($t = 999 \to 0$) falla per **dues causes identificades a `src/diffusion.py`** (sense cap error a l'arquitectura de `src/models/sr3_unet.py`):

1. **Inestabilitat numèrica a $t = 999$ (`cosine` + `eps`-prediction):** amb el calendari de soroll `cosine`, a l'últim pas queda $\sqrt{\bar{\alpha}_{999}} \approx 4{,}93 \times 10^{-5}$. En estimar $\hat{x}_0$ dividint per $\sqrt{\bar{\alpha}_{999}}$, qualsevol petit error en el soroll predit s'amplifica per un factor de **$20.295\times$**, satura els píxels cap a $\pm 1$ i arrossega la imatge cap a un gris pla (`0,5`).
2. **Artefacte de retall a `sample_ddim` (`eps_eff`):** recalcular el soroll efectiu a partir d'un $\hat{x}_0$ prèviament retallat a `[-1, 1]` descarta la predicció de la xarxa a passos alts i injecta soroll addicional (explicant per què DDIM-50 rendeix pitjor que DDPM-1000).

A més, tal com vam comentar, el *scheduler* de taxa d'aprenentatge `CosineAnnealingLR` redueix el `lr` fins a `1e-6` i frena l'exploració en entrenaments llargs de difusió.

---

## 2. Evidència experimental del diagnòstic (200 èpoques)

Les dades següents provenen de `logs/CAVE/x1/2026-12-14/SR3UNet/diff_sr3_x1` (`best.ckpt`, època 199):

| Prova sobre `diff_sr3_x1` (`best.ckpt`) | Resultat observat | Interpretació |
|---|---|---|
| Evolució de `loss/train` (L1 sobre soroll $\varepsilon$) | `0,7633 → 0,1141` | La xarxa optimitza bé i encara no ha estancat. |
| Evolució de `loss/validation` (L1 sobre soroll $\varepsilon$) | `0,5173 → 0,1307` | Sense sobreajustament greu; generalitza en validació. |
| *Denoising* d'un sol pas des de $q(x_t \mid x_0)$ a $t = 500$ | **25,14 dB** | La U-Net reconstrueix estructura coherent a nivell mitjà de soroll. |
| *Denoising* d'un sol pas des de $q(x_t \mid x_0)$ a $t = 200$ | **33,81 dB** | Bona recuperació de detall espectral i espacial. |
| *Denoising* d'un sol pas des de $q(x_t \mid x_0)$ a $t = 50$ | **41,89 dB** | Precisió molt alta quan ja no es parteix de soroll pur. |
| Mostreig complet $t = 999 \to 0$ (**DDIM-50**, test CAVE) | **6,23 dB** / SAM `44,89°` | Col·lapsa cap a gris sorollós (`mean ≈ 0,48–0,51`). |
| Mostreig complet $t = 999 \to 0$ (**DDPM-1000**, test CAVE) | **9,65 dB** / SAM `34,72°` | Millor que DDIM, però segueix lluny de `SSRNet` (`38,37 dB`). |
| Mostreig complet sobre un pegat de **`train`** (`128×128`) | `7,35 dB` (DDIM) / `7,7–13,5 dB` (DDPM) | **Falla fins i tot sobre dades vistes durant l'entrenament.** |
| Sensibilitat a la condició RGB (`cond`) a $t = 900$ | `0,029` (molt baixa) | A passos molt sorollosos la xarxa gairebé no fa cas de l'RGB. |

> **Lectura clau:** Si el model només necessités més èpoques per memoritzar el conjunt d'entrenament, ja reconstruiria raonablement bé un pegat de `train` o no tindria `41,89 dB` en *denoising* a $t=50$. El coll d'ampolla es produeix **als primers passos del procés invers ($t \approx 999 \to 900$)**, que contaminen tota la trajectòria posterior.

---

## 3. Explicació matemàtica del problema

### 3.1. La divisió per $\sqrt{\bar{\alpha}_{999}}$ i el col·lapse cap a gris (`0,5`)

En el procés directe de difusió (`q_sample`, `src/diffusion.py`), la imatge neta normalitzada $x_0 \in [-1, 1]$ es barreja amb soroll gaussià $\varepsilon \sim \mathcal{N}(0, I)$ segons:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \qquad \bar{\alpha}_t = \prod_{s=0}^{t} (1 - \beta_s)$$

On $\sqrt{\bar{\alpha}_t}$ és la proporció de senyal original que sobreviu al pas $t$. Com que la xarxa s'entrena amb **`eps`-prediction** (prediu $\hat{\varepsilon} = f_\theta(x_t, \text{cond}, t)$), per obtenir l'estimació de la imatge neta $\hat{x}_0$ a `predict_x0_from_eps` cal aïllar $x_0$:

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\, \hat{\varepsilon}}{\sqrt{\bar{\alpha}_t}}$$

Si denotem per $\Delta \varepsilon = \varepsilon - \hat{\varepsilon}$ l'error inevitable de la xarxa en predir el soroll, l'error propagat sobre $\hat{x}_0$ és:

$$\hat{x}_0 - x_0 = \frac{\sqrt{1 - \bar{\alpha}_t}}{\sqrt{\bar{\alpha}_t}}\, \Delta \varepsilon$$

El factor $\frac{\sqrt{1 - \bar{\alpha}_t}}{\sqrt{\bar{\alpha}_t}} = \frac{1}{\sqrt{\text{SNR}(t)}}$ amplifica qualsevol error de predicció. La taula següent mostra els valors exactes produïts per `make_beta_schedule` (`src/diffusion.py`) amb $T = 1000$:

| Pas $t$ | `cosine`: $\bar{\alpha}_t$ | `cosine`: $\sqrt{\bar{\alpha}_t}$ | `cosine`: amplificació error | `linear`: $\bar{\alpha}_t$ | `linear`: $\sqrt{\bar{\alpha}_t}$ | `linear`: amplificació error |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | $9{,}91 \times 10^{-1}$ | `0,9957` | `0,1×` | $9{,}70 \times 10^{-1}$ | `0,9849` | `0,2×` |
| 200 | $8{,}97 \times 10^{-1}$ | `0,9473` | `0,3×` | $6{,}56 \times 10^{-1}$ | `0,8102` | `0,7×` |
| 500 | $4{,}92 \times 10^{-1}$ | `0,7015` | `1,0×` | $7{,}78 \times 10^{-2}$ | `0,2789` | `3,4×` |
| 800 | $9{,}31 \times 10^{-2}$ | `0,3051` | `3,1×` | $1{,}51 \times 10^{-3}$ | `0,0388` | `25,7×` |
| 900 | $2{,}36 \times 10^{-2}$ | `0,1536` | `6,4×` | $2{,}70 \times 10^{-4}$ | `0,0164` | `60,8×` |
| 950 | $5{,}82 \times 10^{-3}$ | `0,0763` | `13,1×` | $1{,}06 \times 10^{-4}$ | `0,0103` | `97,1×` |
| 980 | $8{,}76 \times 10^{-4}$ | `0,0296` | `33,8×` | $5{,}90 \times 10^{-5}$ | `0,0077` | `130,1×` |
| 995 | $3{,}88 \times 10^{-5}$ | `0,0062` | `160,4×` | $4{,}38 \times 10^{-5}$ | `0,0066` | `151,2×` |
| **999** | **$2{,}43 \times 10^{-9}$** | **`0,000049`** | **`20.295,1×`** | **$4{,}04 \times 10^{-5}$** | **`0,0064`** | **`157,4×`** |

**Què passa exactament a $t = 999$ amb `cosine`?**
1. **Durant l'entrenament:** a $t = 999$, $x_{999} = 0{,}000049\, x_0 + 1{,}000000\, \varepsilon \approx \varepsilon$. La solució trivial $\hat{\varepsilon} = x_{999}$ ja té un error L1 gairebé zero (`~0,00005`), **sense mirar gens la imatge RGB condicional (`cond`)**. Per tant, la funció de pèrdua dóna un gradient pràcticament nul per aprendre el to global / fons fosc a $t$ alts (explicant la sensibilitat de només `0,029` a `cond`).
2. **Durant la inferència:** un error petit i normal de la UNet de $\Delta\varepsilon \approx \pm 0{,}10$ es multiplica per $20.295\times$ i produeix $\hat{x}_0 \approx \pm 2030$. Com que `clip_denoised=True` aplica `clamp(-1, 1)`, tots els píxels saturen aleatòriament a `-1` o `+1`. La mitjana d'aquests valors saturats és `0` en `[-1, 1]`, que correspon a **gris mitjà (`0,5`) en `[0, 1]`** — molt lluny de la reflectància mitjana real de CAVE (`0,05–0,20`, amb molt fons fosc).

Aquest fenomen està ben documentat a la literatura recent de difusió (Lin et al., WACV 2024, *Common Diffusion Noise Schedules and Sample Steps are Flawed*): les imatges fosques o amb mitjana allunyada de `0,5` pateixen un biaix cap al gris mitjà quan s'entrena amb `eps`-prediction i SNR terminal extrem.

```mermaid
flowchart LR
    A["Soroll pur x_999 ~ N(0, I)"] --> B["UNet prediu eps_hat (error ~ 0.10)"]
    B --> C["x0_hat = (x_t - eps_hat) / 0.000049"]
    C --> D["Explosió a +/- 2030"]
    D --> E["clip_denoised: clamp(-1, 1)"]
    E --> F["Píxels saturats a -1 i +1 (mitjana = 0 -> gris 0.5)"]
```

### 3.2. Problema secundari a `sample_ddim`: la recalibració de `eps_eff`

A `sample_ddim` (`src/diffusion.py`, línies 291–308), després de retallar `x0_pred` dins `[-1, 1]`, el codi recalcula un soroll efectiu:

```python
eps_eff = (x - torch.sqrt(alpha_bar_t) * x0_pred) / torch.sqrt(1.0 - alpha_bar_t).clamp(min=1e-8)
```

Quan `x0_pred` queda retallat (tant per l'explosió a $t=999$ com al fons negre de CAVE on $x_0 \approx -1$):
- A $t = 999$, $\sqrt{\bar{\alpha}_t} \approx 0$ i $\sqrt{1-\bar{\alpha}_t} \approx 1$, de manera que `eps_eff ≈ x_t`: **es descarta la direcció predita per la xarxa**.
- A passos intermedis, el retall distorsiona `eps_eff` i introdueix soroll d'alta freqüència. En les proves diagnòstiques sobre el mateix *checkpoint*, eliminar aquesta recalibració (usant `eps_pred` directament a la fórmula de DDIM) reduïa la desviació estàndard del soroll residual de `0,303` a `0,080` i eliminava la degradació extra de DDIM (`6,23 dB`) respecte a DDPM (`9,65 dB`).

### 3.3. Aclariment sobre el *learning rate*: `CosineAnnealingLR` vs `beta_schedule: cosine`

Convé separar dues configuracions independents de `conf/experiment/diffusion_cave_sr3.yaml`:
- **`scheduler: CosineAnnealingLR`** controla el *learning rate* d'AdamW (`1e-4 → 1e-6`). Tal com vam comentar, en aquesta fase exploratòria **convé eliminar-lo i usar `lr = 1e-4` constant** en difusió, ja que la corba de `loss` encara no convergia i reduir el `lr` frena l'aprenentatge (i impedeix reprendre l'entrenament més èpoques sense reescalar el `lr`).
- **`lightning.beta_schedule: cosine`** controla els $\beta_t$ de la difusió i és el causant del factor `20.295×` a $t = 999$.

---

## 4. Solucions proposades

> **Nota comuna a totes les opcions:** Cap de les solucions següents modifica l'arquitectura de la U-Net (`src/models/sr3_unet.py`), que es manté 100 % fidel a SR3. A més, la correcció de `eps_eff` a `sample_ddim` (1 línia) i eliminar `CosineAnnealingLR` (`lr` constant) són recomanables en tots els casos.

### Solució A — `v`-prediction (Salimans & Ho, ICLR 2022; Lin et al., WACV 2024) *(Recomanada)*

En lloc de predir directament el soroll $\varepsilon$, la U-Net prediu la «velocitat» angular $v_t$:

$$v_t = \sqrt{\bar{\alpha}_t}\, \varepsilon - \sqrt{1 - \bar{\alpha}_t}\, x_0$$

Durant el mostreig (tant DDPM com DDIM), $\hat{x}_0$ i $\hat{\varepsilon}$ es recuperen per **combinació lineal pura, sense cap divisió**:

$$\hat{x}_0 = \sqrt{\bar{\alpha}_t}\, x_t - \sqrt{1 - \bar{\alpha}_t}\, \hat{v}_t, \qquad \hat{\varepsilon} = \sqrt{\bar{\alpha}_t}\, \hat{v}_t + \sqrt{1 - \bar{\alpha}_t}\, x_t$$

- **Per què resol d'arrel el problema a $t = 999$:** quan $\sqrt{\bar{\alpha}_{999}} \to 0$, l'objectiu passa a ser $v_{999} \approx -x_0$ i la reconstrucció és $\hat{x}_0 \approx -\hat{v}_{999}$. **La divisió desapareix completament**, l'error ja no s'amplifica per `20.295×` (factor `1×` a tots els passos!) i la xarxa rep gradient directe a $t = 999$ per predir la brillantor i el fons fosc de CAVE a partir de `cond`. A $t \to 0$, $v_0 \approx \varepsilon$, mantenint la qualitat de detall fi de la difusió clàssica.
- **Cost d'implementació:** ~15–20 línies a `src/diffusion.py` (afegint `prediction_type: "eps" | "v"`, mantenint `"eps"` per defecte per retrocompatibilitat amb els *checkpoints* existents).
- **Contrapartida:** Requereix re-entrenar des de zero (cosa que ja havíem de fer per a les 1000 èpoques) i s'aparta lleugerament de la parametrització original d'SR3 (2021), tot i ser avui l'estàndard de facto en difusió (Imagen, Stable Diffusion 2.x, diffusers).

### Solució B — Predicció directa de la imatge neta (`x_0`-prediction)

La U-Net prediu directament $\hat{x}_0 = f_\theta(x_t, \text{cond}, t)$ amb pèrdua $\mathcal{L}(\hat{x}_0, x_0)$.

- **Avantatges:** Tampoc fa cap divisió per $\sqrt{\bar{\alpha}_t}$ per estimar $\hat{x}_0$; és molt intuïtiva i en problemes fortament condicionats com SSR (on l'RGB fixa fortament l'estructura espacial) acostuma a convergir ràpidament i sense biaix cap al gris. A més, obriria la porta en el futur a aplicar pèrdues físiques/espectrals (`SAM`, `SRF`) sobre $\hat{x}_0$.
- **Contrapartides:** A `sample_ddim` cal derivar $\hat{\varepsilon} = (x_t - \sqrt{\bar{\alpha}_t}\hat{x}_0) / \sqrt{1 - \bar{\alpha}_t}$, traslladant la divisió per un nombre petit cap a $t$ propers a `0` ($\sqrt{1-\bar{\alpha}_0} = 0{,}01$, tot i que a $t=0$ ja es retorna $\hat{x}_0$ directament); en passos amb poc soroll tendeix a suavitzar una mica més les textures fines que `v`-prediction o `eps`-prediction.

### Solució C — Canviar a `beta_schedule: linear` (fidel a SR3 / DDPM original) + corregir `eps_eff`

Manté exactament `eps`-prediction però substitueix `beta_schedule: cosine` per `beta_schedule: linear` ($\beta_0 = 10^{-4}, \beta_{999} = 0{,}02$, com al paper original de Ho et al. 2020 i SR3).

- **Avantatges:** Canvi mínim (1 línia de configuració YAML + 1 línia a `sample_ddim`); màxima fidelitat històrica a SR3; redueix el factor d'amplificació a $t = 999$ de `20.295×` a `157×` (129 vegades menor).
- **Contrapartides:** No elimina la divisió (`157×` segueix sent un factor rellevant a $t = 999$); destrueix el senyal molt més ràpid als passos intermedis ($\bar{\alpha}_{500} = 0{,}078$ vs `0,492` en `cosine`); i amb `eps`-prediction el biaix de brillantor en imatges fosques (CAVE) pot persistir parcialment (Lin et al., 2024).

### Solució D — Control estricte: 1000 èpoques sense canviar `cosine` ni `eps`-prediction

Només treure `CosineAnnealingLR` (deixar `lr` constant) i, opcionalment, corregir `eps_eff` a `sample_ddim`, mantenint intacte el `cosine` + `eps`-prediction per verificar empíricament si 5× més entrenament supera l'explosió a $t = 999$.

- **Avantatges:** Respon literalment a la hipòtesi inicial («què passa si entrenem 1000 èpoques amb el codi actual?»).
- **Contrapartides:** Alt risc d'invertir ~4 hores de GPU i obtenir una millora molt limitada, ja que a $t = 999$ la pèrdua L1 sobre $\varepsilon$ continua tenint una solució trivial que ignora `cond` i el divisor $4{,}93 \times 10^{-5}$ no canvia amb les èpoques.

### Taula comparativa de les solucions

| Criteri | Solució A (`v`-prediction) | Solució B (`x_0`-prediction) | Solució C (`linear` + `eps`) | Solució D (`cosine` + `eps`, 1000 ep) |
|---|:---:|:---:|:---:|:---:|
| Elimina la divisió a $t = 999$? | **Sí (factor `1×`)** | **Sí** (en $\hat{x}_0$) | Parcial (`157×` vs `20.295×`) | No (`20.295×`) |
| Resol el biaix gris en imatges fosques (CAVE)? | **Sí** | **Sí** | Parcial | Probablement no |
| Manté intacta `SR3UNet` (`sr3_unet.py`)? | **Sí** | **Sí** | **Sí** | **Sí** |
| Fidelitat a la formulació clàssica SR3 (2021) | Moderna (estàndard 2022–24) | Variant condicionada | **Màxima** | Alta (`cosine` IDDPM) |
| Risc de perdre ~4 h de GPU en 1000 èpoques | **Molt baix** | Baix | Mitjà | **Alt** |

---

## 5. Proposta pràctica per validar abans de les 1000 èpoques

Per no arriscar ~4–5 hores d'entrenament a cegues, proposo aquest procediment en dos passos:

1. **Triar una de les solucions** (recomanació principal: **Solució A (`v`-prediction)** + correcció de `eps_eff` + `lr = 1e-4` constant; o **Solució C (`linear`)** si es prioritza fidelitat estricta a SR3).
2. **Prova ràpida de verificació (150–200 èpoques, ~45 min)** per comprovar que el mostreig complet DDIM-50 salta immediatament fora del col·lapse gris (`6 dB → 25–30+ dB`), i tot seguit llançar l'entrenament complet de **1000 èpoques** (~4 hores) amb seguretat. *(Si convé com a control per a la memòria del projecte, també es pot documentar la comparativa directa contra la tirada existent de 200 èpoques).*

---

## 6. Referències

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models* (DDPM). NeurIPS.
- Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit Models* (DDIM). ICLR.
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models* (calendari `cosine`). ICML.
- Saharia, C., et al. (2021). *Image Super-Resolution via Iterative Refinement* (SR3). IEEE TPAMI.
- Salimans, T., & Ho, J. (2022). *Progressive Distillation for Fast Sampling of Diffusion Models* (`v`-prediction). ICLR.
- Lin, S., Liu, B., Li, J., & Yang, X. (2024). *Common Diffusion Noise Schedules and Sample Steps are Flawed* (SNR terminal zero, biaix cap al gris mitjà i `v`-prediction). WACV.

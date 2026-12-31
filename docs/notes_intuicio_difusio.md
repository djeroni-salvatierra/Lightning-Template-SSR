# Notes d'intuïció sobre Models de Difusió (i la seva relació amb el projecte)

Recull d'explicacions intuïtives sobre com funciona la difusió condicional ([`src/diffusion.py`](../src/diffusion.py) + [`src/models/sr3_unet.py`](../src/models/sr3_unet.py)) i com connecta amb el problema d'SSR sobre CAVE.

---

## 1. Per què `q_sample` "aplana tots els cims" fins a una única campana $\mathcal{N}(0, I)$?

A la fórmula de [`q_sample`](../src/diffusion.py#L196-L202) no només **sumem** soroll, sinó que alhora **encongim la imatge original cap a `0`**:

$$x_t = \underbrace{\sqrt{\bar{\alpha}_t}}_{\text{va de } 1 \to 0} \cdot x_0 \;+\; \underbrace{\sqrt{1 - \bar{\alpha}_t}}_{\text{va de } 0 \to 1} \cdot \text{noise}$$

### Exemple d'un sol píxel
Imagina que al dataset només existeixen dos tipus de píxels: foscos a **`-0.8`** (cim 1) i clars a **`+0.8`** (cim 2).
- **`t = 0`** ($\sqrt{\bar{\alpha}} = 1,\; \sqrt{1 - \bar{\alpha}} = 0$): tens dos pics punxeguts separats a `-0.8` i `+0.8`.
- **`t = 100`** ($\sqrt{\bar{\alpha}} \approx 0.98,\; \sqrt{1 - \bar{\alpha}} \approx 0.20$): cada pic s'eixampla en un petit turonet al seu voltant.
- **`t = 500`** ($\sqrt{\bar{\alpha}} \approx 0.70,\; \sqrt{1 - \bar{\alpha}} \approx 0.71$): els centres s'encongeixen cap a `-0.56` i `+0.56` i els dos turonets ja se solapen pel mig.
- **`t = 999`** ($\sqrt{\bar{\alpha}} \approx 0,\; \sqrt{1 - \bar{\alpha}} \approx 1$): tant si venies de `-0.8` com de `+0.8`, obtens $0 \cdot x_0 + 1 \cdot \text{noise} = \text{noise}$. Els dos cims desapareixen i es fonen en **una única campana de Gauss $\mathcal{N}(0, 1)$ centrada a `0`**.

**Per què és útil?** Perquè d'una campana $\mathcal{N}(0, I)$ sí que sabem treure mostres en una sola línia (`torch.randn(...)` a [`sample_ddpm`](../src/diffusion.py#L235) i [`sample_ddim`](../src/diffusion.py#L281)), i després la UNet recorre el camí invers guiada per la foto RGB `cond`.

---

## 2. Com aprèn la xarxa el "camp vectorial" (la brúixola que apunta cap als cims)?

El truc genial dels models de difusió (*Denoising Score Matching*) és que **no cal conèixer mai la fórmula del paisatge de probabilitat** per entrenar la brúixola:

1. **Una fletxa de soroll és una fletxa d'anada**: quan a [`_compute_noise_loss`](../src/diffusion.py#L378-L393) agafem una imatge real $x_0$ i hi afegim `noise` per obtenir $x_t$, la fletxa `noise` apunta *cap enfora* del cim real. Per tant, la fletxa contrària **`-noise`** apunta directament **de tornada cap al cim real $x_0$**.
2. **El joc d'entrenament**: ensenyem a la UNet només el punt on hem caigut ($x_t$), la foto guia (`cond`) i el pas (`t`), i li demanem que endevini `noise` (`loss(eps_pred, noise)`).
3. **Per què surt un camp vectorial suau que apunta cap a la zona més probable?**
   - Un mateix punt sorollós $x_t$ podria haver vingut de diversos cims reals (per exemple, un cim molt a prop o un altre de més lluny).
   - Com que la UNet **no veu $x_0$**, l'única manera de minimitzar la pèrdua mitjana al llarg de milers d'exemples és predir la **mitjana ponderada** de les fletxes que arriben a aquell punt $x_t$.
   - Com que els cims **més propers i més densos** (més probables) envien moltes més fletxes cap a $x_t$ que els llunyans, la direcció **`-eps_pred`** apunta automàticament cap a on creix la densitat de dades reals ($\nabla_{x_t} \log p(x_t \mid \text{cond})$, el *score*).
4. **En validació i test ([`sample_ddpm`](../src/diffusion.py#L227) / [`sample_ddim`](../src/diffusion.py#L257))**: comencem a un punt aleatori `x ~ N(0, I)` i simplement **seguim les fletxes `-eps_pred`** pas rere pas (restant el soroll predit) fins a arribar al cim d'una imatge real (`t = 0`).

---

## 3. Forma matemàtica exacta del camp vectorial (Tweedie) i definició de les fletxes

### Com es defineixen matemàticament les fletxes?
En cada punt $x_t$, la fletxa que apunta pendent amunt cap als cims més probables és el **gradient del logaritme de la densitat de probabilitat** (anomenat ***score***):
$$\mathbf{s}(x_t, \text{cond}, t) = \nabla_{x_t}\log p_t(x_t \mid \text{cond})$$

I la relació exacta amb el soroll $\varepsilon_\theta$ que prediu la UNet ([`predict_eps`](../src/diffusion.py#L204-L215)) és:
$$\nabla_{x_t}\log p_t(x_t \mid \text{cond}) = -\frac{1}{\sqrt{1 - \bar{\alpha}_t}}\,\varepsilon_\theta(x_t, \text{cond}, t)$$

En un exemple concret d'entrenament (despejant $\varepsilon$ de `q_sample`):
$$-\varepsilon = \frac{\sqrt{\bar{\alpha}_t}\,x_0 - x_t}{\sqrt{1 - \bar{\alpha}_t}}$$
És literalment el vector que va **des del punt sorollós $x_t$ fins a la imatge real encongida $\sqrt{\bar{\alpha}_t}\,x_0$**, normalitzat per la desviació del soroll.

### Quina forma té el camp vectorial exacte (fórmula de Tweedie)?
Si el dataset d'entrenament té $N$ imatges reals $\{x_0^{(1)}, \dots, x_0^{(N)}\}$, en el pas $t$ la densitat $p_t(x_t)$ és una mescla de $N$ gaussianes i el seu camp vectorial exacte és un **quocient d'exponencials (un `softmax` de distàncies quadràtiques)**:

$$\nabla_{x_t}\log p_t(x_t) = \frac{\sum_{i=1}^{N} w_i(x_t)\,\sqrt{\bar{\alpha}_t}\,x_0^{(i)} - x_t}{1 - \bar{\alpha}_t}, \qquad w_i(x_t) = \frac{\exp\!\left(-\dfrac{\|x_t - \sqrt{\bar{\alpha}_t}\,x_0^{(i)}\|^2}{2(1 - \bar{\alpha}_t)}\right)}{\sum_{j=1}^{N}\exp\!\left(-\dfrac{\|x_t - \sqrt{\bar{\alpha}_t}\,x_0^{(j)}\|^2}{2(1 - \bar{\alpha}_t)}\right)}$$

### Per què NO podem fer simplement Tweedie + soroll gaussià i necessitem una UNet?
- **Tweedie exacta (+ soroll gaussià) només memoritza**: a mesura que $t \to 0$, $1 - \bar{\alpha}_t \to 0$, així que el `softmax` concentra tot el pes ($w_i \to 1$) sobre **el veí més proper exacte de `train`**. Encara que afegeixis soroll gaussià durant el procés, el camp vectorial només té cims en les $N$ imatges de `train` i a $t = 0$ sempre acabes clonant una foto d'entrenament (incapaç de reconstruir una escena nova de `test`).
- **Com l'aproxima la UNet perquè generalitzi?** La UNet no guarda les $N$ fotos ni suma exponencials: fa servir **convolucions locals `3×3` compartides a tota la imatge + `Swish` + `GroupNorm` + `SelfAttention`**. Aquesta estructura local i composable força la xarxa a aprendre regles de textures, vores i espectres que **creen cims nous i suaus** per a combinacions que no existien mai a `train`.

---

## 4. DDPM vs DDIM (SDE vs Probability Flow ODE): per què DDIM no cau al "centre borrós"?

### Per què no podem treure el soroll d'un sol cop a `t = 999`?
Perquè a `t = 999`, $x_{999}$ és soroll pur: la predicció òptima en 1 sol pas és la **mitjana de tots els cims compatibles** ($\mathbb{E}[x_0 \mid x_{999}, \text{cond}]$), que cau al mig entre diversos cims (una imatge borrosa). Baixar en múltiples passos permet que la trajectòria es vagi decantant cap a un cim concret (primer estructura global, després color/material, al final textures fines).

### Per què al vídeo de Welch Labs fallava "treure el soroll", però a DDIM sí que funciona?
Cal separar **dues coses molt diferents**:
1. **El que falla (esborrar el soroll de DDPM sense canviar l'equació, o fer 1 sol salt)**:
   - L'equació de **DDPM** ([`sample_ddpm`](../src/diffusion.py#L227-L254)) resol una **SDE** (*Stochastic Differential Equation*): el pas determinista té una empenta més forta pensada específicament per compensar el soroll fresc `+ sigma * z` que hi tornes a afegir. Si simplement treus `+ sigma * z` sense adaptar la fórmula, deixes de preservar la distribució $p_t(x_t)$ i col·lapses cap a la mitjana borrosa.
2. **El que fa DDIM ([`sample_ddim`](../src/diffusion.py#L257-L313)) — Adaptació a ODE (*Probability Flow ODE*)**:
   - DDIM **sí que adapta la fórmula** (amb `ddim_eta = 0.0`, $\sigma_t = 0$):
     $$x_{t_{\text{prev}}} = \sqrt{\bar{\alpha}_{t_{\text{prev}}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{prev}}}}\,\hat{\varepsilon}$$
   - El factor sobre el *score* és exactament la meitat que a l'SDE, i el segon terme conserva la direcció del soroll $\hat{\varepsilon}$ com un raïl suau.
   - **Teorema clau (Song et al., 2021)**: aquesta ODE determinista té **exactament les mateixes distribucions marginals $p_t(x_t)$** a cada pas $t$ que l'SDE de DDPM!
   - **Per què no cau al centre?** Perquè el punt inicial $x_{999} \sim \mathcal{N}(0, I)$ no és exactament el zero perfecte `(0, ..., 0)`, sinó un punt lleugerament desplaçat cap a un costat de la campana. El flux determinista de l'ODE envia cada regió de la campana cap a un **cim real concret**, però seguint trajectòries molt més llises (sense ziga-zagues), cosa que permet fer **salts 20× més llargs (`50` passos en lloc de `1000`)**.
   - *Matís pràctic*: com que DDIM no reintrodueix atzar, no pot "autocorregir" petits errors de la UNet tan bé com DDPM-1000, que de vegades afegeix una mica més de detall fi a canvi de trigar 20× més.

---

## 5. 20 escenes d'entrenament (CAVE) no són massa poques per a difusió?

Per generar imatges senceres des del no-res ($p(Y)$ sense condició), **20 imatges serien insuficients** (el model només memoritzaria aquelles 20 escenes). En el nostre projecte la situació és més favorable per dos motius:

1. **Pegats locals + *augmentation* $D_4$**: la xarxa no entrena sobre "20 fotos senceres", sinó sobre pegats aleatoris de `128 × 128` girats/voltejats ($\times 8$). En 20 escenes de `512 × 512` hi ha més de **5,2 milions d'espectres locals** (`20 × 512 × 512`), així que aprèn patrons locals de textures i materials.
2. **Difusió condicionada ($p(Y \mid \text{RGB})$)**: la foto guia RGB `cond` ja li dóna tota la geometria, les vores i gran part del color; el paisatge de probabilitat condicionat és molt més estret i acotat que generar des de zero.

### Limitació real a tenir present
Tot i això, **20 escenes continua sent un dataset petit per a un model de difusió**:
- La diversitat de **pigments i materials** queda limitada als que surten en aquelles 20 escenes (a diferència de datasets grans com ARAD-1K amb 1.000 escenes).
- Per això hem configurat `SR3UNet` en la mida compacta de **`15,2 M`** paràmetres (en lloc dels `128 M` de l'article original) i per això en CAVE una CNN regressiva lleugera (`SSRNet`, `1,38 M`) convergeix molt més ràpid i fàcilment.

---

## 6. Pont ràpid entre els vídeos de referència i el codi

| Concepte dels vídeos | On és implementat al repositori |
| :--- | :--- |
| Projecció física d'espectre a RGB (Shree Nayar, *Sensing Color*) | `einsum("rc,nchw->nrhw", srf, x)` a [`src/data/cave_dataset.py`](../src/data/cave_dataset.py#L220) |
| Embrutar d'un sol salt al pas `t` (Welch Labs / Artem Kirsanov) | [`q_sample`](../src/diffusion.py#L196-L202) |
| Condicionament (aquí foto RGB en lloc de text CLIP) | `torch.cat([x_t, cond], dim=1)` a [`predict_eps`](../src/diffusion.py#L210) |
| Entrenar la brúixola / camp vectorial (*score*) | [`_compute_noise_loss`](../src/diffusion.py#L378-L393) (`loss(eps_pred, noise)`) |
| `Q, K, V` + `softmax` entre píxels (3Blue1Brown, *Attention*) | [`SelfAttention`](../src/models/sr3_unet.py#L150-L176) |
| Seguir el camp vectorial: DDPM (1000 passos) vs DDIM (50 dreceres) | [`sample_ddpm`](../src/diffusion.py#L227-L254) vs [`sample_ddim`](../src/diffusion.py#L257-L313) |

# Conclusions de l'experiment baseline d'SSR (`SSRNet` sobre CAVE)

Anàlisi dels resultats obtinguts amb el model baseline [`SSRNet`](../src/models/ssrnet.py) entrenat durant **150 èpoques** sobre el dataset **CAVE** en modalitat **SSR pura** (`sampling=1`, 3 canals RGB $\rightarrow$ 31 bandes espectrals entre `400` i `700 nm`).

- **Execució analitzada**: [`logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/)
- **Mètriques oficials de test**: [`test_metrics_best.json`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/test_metrics_best.json)
- **Inspecció de les 31 bandes**: [`band_inspection/summary.json`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/band_inspection/summary.json), [`psnr_per_band.csv`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/band_inspection/psnr_per_band.csv) i [`psnr_per_band.png`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/band_inspection/psnr_per_band.png)

---

## 1. Resum executiu

1. **El baseline funciona sòlidament i generalitza bé**: obté **38,37 dB** de PSNR mitjà per banda, **0,9612** d'SSIM i **9,91°** de SAM en escenes de test completament no vistes, amb una diferència de només **0,51 dB** respecte a validació (`38,88 dB`).
2. **La qualitat per banda segueix directament la resposta física (SRF) de la càmera RGB**: el model supera els **43–45,5 dB** als pics dels filtres blau (`450–480 nm`), verd (`530 nm`) i vermell (`620 nm`), però cau fins a **30,80 dB** a `400 nm` i s'enfonsa fins a **24,68 dB** a `700 nm`, on la càmera gairebé és cega.
3. **Els errors més grans tenen una causa física i una causa arquitectònica**:
   - **Física (metamerisme)**: materials amb el mateix color RGB però reflectàncies molt diferents a `660–700 nm` (poma real vs falsa, tints vermells i blaus sintètics) són intrínsecament ambigus a partir d'un sol píxel RGB.
   - **Arquitectònica (camp receptiu local)**: `SSRNet` és una CNN local de nuclis `3×3` amb un camp receptiu espacial de només **`37×37` píxels** sobre escenes `512×512`, insuficient per reconèixer materials extensos o fer servir el context global de l'escena.
4. **S'ha detectat una anomalia pròpia del dataset CAVE a `superballs`**: en reflexos especulars molt intensos, el *ground truth* original presenta caigudes brusques a `0.0` en bandes concretes (saturació/desbordament de la càmera original de CAVE), cosa que convé documentar a la memòria.

---

## 2. Estabilitat de l'entrenament i generalització

Comparativa entre l'inici de l'entrenament (època 0), el millor punt en validació, el final (època 149) i l'avaluació final sobre les 6 escenes de test (`best.ckpt`):

| Mètrica | Validació (època 0) | Millor validació (època) | Validació (època 149) | **Test (`best.ckpt`)** |
|---|---:|---:|---:|---:|
| `loss` | 0,0376 | 0,0179 (ep. ~137) | 0,0180 | — |
| `PSNR` (dB) $\uparrow$ | 31,63 | 38,88 (ep. ~143) | 38,86 | **38,37** |
| `SSIM` $\uparrow$ | 0,8444 | 0,9727 (ep. ~144) | 0,9724 | **0,9612** |
| `SAM` (°) $\downarrow$ | 17,20 | 9,44 (ep. ~120) | 9,53 | **9,91** |
| `MRAE` $\downarrow$ | 0,5249 | 0,1680 (ep. ~137) | 0,1706 | **0,1963** |
| `ERGAS` $\downarrow$ | 29,38 | 14,35 (ep. ~140) | 14,38 | **21,80** |

*(`loss/train` baixa de `0,0909` a l'època 0 fins a `0,0135` a l'època 149).*

### Lectura d'aquestes xifres
- **Convergència neta i sense *overfitting* greu**: tot i entrenar amb només **20 escenes**, la combinació de retalls aleatoris (`128×128`, `patches_per_scene=32`), *augmentation* $D_4$, `AdamW` i `CosineAnnealingLR` manté una distància molt sana entre `loss/train` (`0,0135`) i `loss/validation` (`0,0180`), i el salt de validació a test és mínim en PSNR (`-0,51 dB`) i SAM (`+0,47°`).
- **El model ja ha arribat al seu sostre amb aquesta arquitectura**: entre les èpoques 120 i 149, `loss/validation` i `PSNR/validation` queden pràcticament plans (`0,0179–0,0180` i `38,86–38,88 dB`). Entrenar aquesta mateixa CNN durant 300 o 500 èpoques no resoldrà els errors principals.
- **Per què `ERGAS/test` (`21,80`) puja més que `ERGAS/validation` (`14,35`)?**: ERGAS divideix l'RMSE de cada banda per la seva mitjana real i fa la mitjana quadràtica. N'hi ha prou amb una escena exigent com `sponges` (on `690 nm` cau a `17,83 dB`) perquè l'ERGAS de test es dispari, encara que el PSNR i l'SSIM globals siguin bons.

---

## 3. Troballa principal: el PSNR per banda calca la SRF física (Nikon D700)

En creuar la corba global de [`psnr_per_band.png`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/band_inspection/psnr_per_band.png) amb la matriu de resposta espectral utilitzada per simular les imatges RGB ([`conf/assets/cave_spectral_response.csv`](../conf/assets/cave_spectral_response.csv)), s'observa una correspondència gairebé exacta entre **on veu la càmera** i **on encerta la xarxa**:

| Regió espectral | Longitud d'ona | Sensibilitat SRF (R, G, B) | PSNR mitjà global | Interpretació |
|---|---:|---|---:|---|
| Extrem violeta | `400–410 nm` | `(0.005, 0.007, 0.042)` a `400 nm` | `30,80 – 32,32 dB` | Molt poca energia arriba al sensor RGB. |
| **Pic filtre blau** | **`450–480 nm`** | **`B = 0.78 – 0.95` (màx. `470 nm`)** | **`43,97 – 44,90 dB`** | Alta sensibilitat blava $\rightarrow$ reconstrucció molt precisa. |
| Vall blau–verd | `500–510 nm` | Encreuament `G`/`B` (`0.68 / 0.40`) | `39,03 – 39,61 dB` | Lleugera pèrdua a la zona de transició entre filtres. |
| **Pic filtre verd** | **`530–550 nm`** | **`G = 0.91 – 1.00` (màx. `530 nm`)** | **`45,54 dB` (màx. a `530 nm`)** | **Millor banda global del model.** |
| Vall verd–vermell | `600 nm` | Transició `R`/`G` (`0.97 / 0.165`) | `36,39 dB` | Zona on molts pigments vermells/taronges tenen un esglaó brusc. |
| **Pic filtre vermell** | **`620 nm`** | **`R = 0.94` (màx. `610–620 nm`)** | **`43,66 dB`** | Tercer pic clar de precisió, fins i tot a `sponges` (`41,41 dB`). |
| **Caiguda extrem vermell/NIR** | **`660–700 nm`** | **`R` cau de `0.290` a `0.030`; `G=B=0.001`** | **`32,98` $\rightarrow$ `24,68 dB`** | **Punt feble crític**: pèrdua de més de **20 dB** respecte a `530 nm`. |

### Efecte addicional de la funció de pèrdua (`SSRLoss`)
La pèrdua de consistència física (`w_srf = 0.1`) comprova que $\text{SRF} \cdot \hat{Y} \approx \text{SRF} \cdot Y$. Com que els pesos de la SRF a `400 nm` (`0.042`) i a `700 nm` (`0.030`) són diminuts, aquest terme imposa una restricció molt forta a les bandes centrals (`450–640 nm`), però deixa els extrems pràcticament sense supervisió física addicional.

---

## 4. Diagnòstic escena per escena (metamerisme, pigments i anomalies)

| Idx | Escena | PSNR (dB) | SAM (°) | Millor banda | Pitjor banda | Observacions clau a les gràfiques |
|---:|---|---:|---:|---|---|---|
| 0 | `real_and_fake_apples` | **45,66** | **8,53** | 470 nm (53,07 dB) | 700 nm (27,30 dB) | **Cas clàssic de metamerisme**: entre `450–560 nm` supera els `50–53 dB`, però a `700 nm` la poma falsa (`P1`) puja fins a `~0.88` mentre la real (`P3`) resta a `~0.31`. El mapa d'error s'il·lumina exactament sobre la poma falsa. |
| 1 | `real_and_fake_peppers` | **44,29** | **8,68** | 450 nm (51,33 dB) | 400 nm (33,40 dB) | L'escena més regular en tot l'espectre (`33–51 dB`). El pebrot groc (`P1`) té una corba suau molt ben reconstruïda (`SAM = 2,50°`). |
| 2 | `sponges` | **29,74** | 8,82 | 620 nm (41,41 dB) | **690 nm (17,83 dB)** | **Pitjor PSNR del conjunt de test**. L'esponja groga (`P1`, `SAM = 3,05°`) i el gris neutre (`P3`, `SAM = 4,39°`) s'ajusten molt bé, però l'esponja vermella (`P2`, `SAM = 17,06°`, `MAE = 0,0958`) té una reflectància molt intensa a `650–700 nm` (`~0.88`) que el model aplana a `~0.48`. |
| 3 | `stuffed_toys` | 34,25 | **13,63** | 530 nm (43,42 dB) | 700 nm (22,53 dB) | **Pitjor SAM global**. Falla als dos extrems (`400 nm = 24,69 dB` i `700 nm = 22,53 dB`): el peluix blau clar (`P1`) baixa a `~0.20` a `700 nm` però el model prediu `~0.50`, mentre que el quadre vermell del ColorChecker (`P2`, `SAM = 13,73°`) se subestima en l'extrem vermell. |
| 4 | `superballs` | 37,40 | 8,92 | 530 nm (48,44 dB) | 700 nm (23,81 dB) | Molt bona reconstrucció a la bola verda (`P2`, `SAM = 4,28°`, `MAE = 0,0062`), però errors forts a `600–610 nm` (`28,97 dB`) i `650–700 nm` (`23,81 dB`) en boles taronges i roses. **Inclou anomalia del dataset GT en reflexos especulars** (vegeu subsecció següent). |
| 5 | `thread_spools` | 38,88 | 10,85 | 470 nm (47,23 dB) | 700 nm (22,17 dB) | Tints blaus sintètics (`P2`, `SAM = 23,83°`) amb rebot fort de reflectància a `670–700 nm` (`0.25`) totalment invisible a l'RGB, on el model prediu `~0.07`. |

### Anomalia detectada al *ground truth* de `superballs`
En inspeccionar el píxel `P3 (y=352, x=252)` situat sobre el reflex especular de la bola taronja ([`4_superballs_spectra.csv`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/band_inspection/4_superballs_spectra.csv)), el cub original de CAVE passa de `0.623` (`500 nm`) a **`0.000000`** exacte (`510–540 nm`) i torna a saltar a `0.861–0.917` (`550–570 nm`). Es tracta d'un artefacte de saturació/desbordament del sensor durant la captura original de CAVE (no pas un error del nostre codi) que infla artificialment el SAM local en píxels especulars (`39,27°` a `P3`). S'afegeix a l'anomalia ja documentada i tractada de `watercolors_ms` (8 bits RGBA).

---

## 5. Limitació arquitectònica diagnosticada: el camp receptiu de `SSRNet`

Comprovant l'arquitectura exacta a [`src/models/ssrnet.py`](../src/models/ssrnet.py):
- `in_proj`: 1 convolució `3×3` (+1 px de radi)
- `body`: 8 `SpectralResBlock` $\times$ 2 convolucions `3×3` (+16 px de radi)
- `out_proj`: 1 convolució `3×3` (+1 px de radi)

El **camp receptiu espacial local** és de radi 18 px, és a dir, una finestra de **`37 × 37` píxels** sobre imatges de `512 × 512`.

Tot i que cada bloc té `ChannelAttention` (`AdaptiveAvgPool2d(1)`), aquesta capa només aplica un **factor d'escala escalar per canal** comú a tota la imatge, però **no aporta context espacial multiescala**. Com a conseqüència:
- Un píxel al centre de l'esponja vermella de `sponges` (que mesura `~180 × 180 px`) només veu un quadrat de `37 × 37 px` de vermell completament uniforme.
- La xarxa no pot estimar l'**il·luminant global** de l'escena (constància del color) ni reconèixer textures/materials amplis per resoldre l'ambigüitat espectral a `660–700 nm`.

> **Matís important (*context físic legítim* vs. *dreceres espúries*)**: ampliar el camp receptiu té una doble cara en un dataset petit com CAVE (20 escenes). D'una banda, aporta informació físicament legítima (il·luminació global i *priors* de materials reals); de l'altra, comporta el risc que el model memoritzi pistes de laboratori (com la carta ColorChecker o siluetes concretes). Per això, qualsevol arquitectura global (U-Net o Transformer) s'ha de validar tenint present aquest compromís.

---

## 6. Recomanacions i full de ruta per als pròxims experiments

A partir d'aquestes evidències, les passes més productives per millorar el model i construir una comparativa sòlida per al treball són:

1. **Nova arquitectura amb context global/multiescala (prioritat alta)**:
   - Implementar i comparar contra `SSRNet` una **U-Net espectral** o **MST++ (*Multi-stage Spectral-wise Transformer*)**, que combina representació multiescala amb atenció entre bandes i context espacial global.
   - *Hipòtesi verificable*: hauria de millorar notablement escenes amb objectes amplis i materials ambigus (`sponges`, `stuffed_toys`, `real_and_fake_apples`) i reduir el `SAM` global per sota de `7–8°`.
2. **Estudi d'ablació del baseline (molt valorat acadèmicament)**:
   - Comparar `baseline_ssr` contra:
     - `model.net.use_ca=false` (mesurar l'impacte real de `ChannelAttention`).
     - `loss.w_sam=0` i `loss.w_srf=0` (mesurar què aporta cada terme de `SSRLoss`, especialment sobre `SAM` i les bandes centrals vs extremes).
3. **Millora de les bandes extremes (`400 nm` i `660–700 nm`)**:
   - Provar una ponderació per banda a la funció de pèrdua (més pes als extrems `400–420 nm` i `660–700 nm`, o incorporar un terme `MRAE` suau) i verificar amb [`src/inspect_bands.py`](../src/inspect_bands.py) si puja el PSNR a `680–700 nm` sense degradar la zona `450–620 nm`.
4. **Extensió a LSSR (superresolució espacial + espectral)**:
   - Un cop fixada la millor arquitectura en SSR pura (`sampling=1`), avaluar `sampling=2` i `sampling=4` (`dataset.datamodule.task=lssr`) aprofitant que tant `CAVEDataModule` com `SSRNet` ja hi estan preparats.

---

## 7. Comparativa amb els experiments posteriors (`L1`, `MSE`, `LSSR ×2` i `SR3UNet`)

Resultats oficials de test (`best.ckpt`) dels entrenaments executats posteriorment sobre les mateixes 6 escenes de test de CAVE:

| Experiment | Model | Escala | Loss / Sampler | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | SAM (°) $\downarrow$ | ERGAS $\downarrow$ | MRAE $\downarrow$ |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `baseline_ssr` | `SSRNet` (1,38 M) | `×1` | `SSRLoss` (Charb+SAM+SRF) | 38,37 | 0,9612 | **9,91** | 21,80 | 0,1963 |
| **`ssr_l1`** | `SSRNet` (1,38 M) | `×1` | `L1Loss` pura | **38,73** | **0,9619** | 10,42 | **21,10** | **0,1894** |
| `ssr_mse` | `SSRNet` (1,38 M) | `×1` | `MSELoss` pura | 37,67 | 0,9516 | 12,26 | 21,69 | 0,2650 |
| `lssr_x2_baseline` | `SSRNet` (1,38 M) | `×2` | `SSRLoss` (`task=lssr`) | 36,51 | 0,9519 | 10,14 | 11,84 | 0,2280 |
| `diff_sr3_x1` | `SR3UNet` (15,2 M) | `×1` | Difusió `L1` (DDIM-50) | 6,23 | 0,0076 | 44,89 | 768,73 | 29,34 |
| `diff_sr3_x2` | `SR3UNet` (15,2 M) | `×2` | Difusió `L1` (DDIM-50) | 6,10 | 0,0062 | 45,14 | 389,95 | 30,19 |

### Lectures clau d'aquesta taula
- **`L1Loss` vs `SSRLoss` vs `MSELoss` (en `SSRNet ×1`)**:
  - **`L1Loss` pura (`38,73 dB`)** supera `baseline_ssr` (`38,37 dB`) en PSNR (`+0,36 dB`), SSIM, ERGAS i MRAE, a canvi d'un SAM lleugerament pitjor (`10,42°` vs `9,91°`). Confirma que `SAMLoss` efectivament millora l'angle espectral, però pot sacrificar una mica de PSNR.
  - **`MSELoss` pura (`37,67 dB`, `SAM 12,26°`)** queda clarament per sota tant de `L1` com d'`SSRLoss` en totes les mètriques: penalitzar errors quadràtics suavitza massa els detalls i distorsiona els espectres en zones fosques (`MRAE = 0,2650`).
- **LSSR `×2` (`lssr_x2_baseline`)**: baixar la resolució espacial d'entrada a `256×256` només fa perdre **`-1,86 dB`** respecte a `×1` (`36,51 dB`) i manté un SAM gairebé idèntic (`10,14°` vs `9,91°`), demostrant que `SSRNet` generalitza bé a la tasca conjunta espacial+espectral. *(L'ERGAS baixa a `11,84` pel factor $100 / r$ amb $r=2$.)*
- **Diagnòstic de difusió (`diff_sr3_x1` i `diff_sr3_x2`)**: tot i que `loss/train` baixa bé (`0,76 → 0,114`) i en 1 pas des de `q_sample` el model recupera `25–42 dB`, en mostreig invers des de soroll pur (`t=999 → 0`) la combinació de `beta_schedule="cosine"` ($\sqrt{\bar{\alpha}_{999}} = 5\times 10^{-5}$) amb `eps`-prediction explota en dividir per $\sqrt{\bar{\alpha}_{999}}$, deixa la sortida enganxada al gris mitjà (`mean ≈ 0,48`), i queda com a línia clara de millora futura (p. ex. `v`-prediction o ajust de l'esquema de mostreig DDIM).

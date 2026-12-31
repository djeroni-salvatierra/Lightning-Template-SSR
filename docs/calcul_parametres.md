# Càlcul del nombre de paràmetres (pesos) dels models del projecte

Guia completa per consultar i calcular el nombre de paràmetres dels **tres models** del repositori (**`SRNet`**, **`SSRNet`** i **`SR3UNet`**), tant **des de la terminal** com **a mà**.

---

## Resum comparatiu de tots els models

| Model | Configuració | Tasca / Dataset | Paràmetres totals | Mida `fp32` / `fp16` |
| :--- | :--- | :--- |---:|---:|
| **`SRNet`** | `x2`, `features=128`, `blocks=3` *(defecte)* | SR RGB (DIV2K) | **892.775** | `3,41 MB` / `1,70 MB` |
| **`SRNet`** | `x4`, `features=128`, `blocks=8` (`srnet_x4_deep`) | SR RGB (DIV2K) | **2.369.119** | `9,04 MB` / `4,52 MB` |
| **`SSRNet`** | `features=96`, `blocks=8`, `use_ca=true` | SSR / LSSR (CAVE) | **1.377.563** | `5,25 MB` / `2,63 MB` |
| **`SR3UNet`** | `ch=32`, `[1,2,4,8]`, `rb=2`, `in=34`, `out=31` *(defecte)* | Difusió SSR/LSSR (CAVE) | **15.197.023** | `57,97 MB` / `28,99 MB` |
| **`SR3UNet`** | `ch=32`, `[1,2,4,8]`, `rb=2`, `in=6`, `out=3` | Difusió SR RGB (DIV2K) | **15.180.867** | `57,91 MB` / `28,96 MB` |
| **`SR3UNet`** | `ch=32`, `[1,2,4,8,8]`, `rb=3`, `ng=32` *(default Janspiry)* | Difusió SSR/LSSR (CAVE) | **32.246.847** | `123,01 MB` / `61,51 MB` |

---

## 1. Des de la terminal (`src/count_params.py`)

La comanda [`src/count_params.py`](../src/count_params.py) funciona igual per a **`SRNet`**, **`SSRNet`** i **`SR3UNet`**. Accepta un fitxer `hparams.yaml`, un `.hydra/config.yaml` o directament la carpeta d'una execució:

```bash
# SSRNet sobre CAVE
python -m src.count_params logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr/hparams.yaml

# SR3UNet (difusió) sobre CAVE
python -m src.count_params logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1/.hydra/config.yaml

# SRNet sobre DIV2K (passant directament la carpeta)
python -m src.count_params logs/DIV2K/x2/YYYY-MM-DD/SRNet/default
```

També accepta sobrescriptures opcionals per simular com canviarien els pesos abans d'entrenar:
```bash
python -m src.count_params logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr/hparams.yaml \
  model.net.features=128 model.net.blocks=12

python -m src.count_params logs/CAVE/x1/YYYY-MM-DD/SR3UNet/diff_sr3_x1/hparams.yaml \
  model.net.inner_channel=64
```

En Python pur (sobre qualsevol `nn.Module`):
```python
sum(p.numel() for p in net.parameters() if p.requires_grad)
```

---

## 2. Com es calculen a mà? (explicació intuïtiva i fórmules)

Un **paràmetre** és simplement un número que la xarxa pot ajustar mentre entrena (com una rodeta de volum).

### `nn.Linear(D_in, D_out)` — Tots connectats amb tots
Imagina que tens `D_in` entrades i `D_out` neurones de sortida:
- Cada neurona de sortida rep un cable de **totes** les `D_in` entrades (`D_in` pesos) + **`1` pes extra** per al seu nivell base (*bias*).
- Si tens `D_out` neurones:
  $$\text{pesos} = (D_{\text{in}} \cdot D_{\text{out}}) + D_{\text{out}}$$
- *Exemple*: `Linear(3, 2)` $\rightarrow$ $3 \cdot 2 + 2 = 8$ pesos.

### `nn.Conv2d(C_in, C_out, k)` — Una lupa que es passeja
En lloc de connectar tots els píxels, fa servir una **lupa quadrada de mida `k × k`** (ex. `3 × 3 = 9` caselles) que es passeja per tota la imatge:
- Com que la imatge té `C_in` canals (ex. `3` per a R, G, B), cada filtre ha de mirar les `C_in` capes alhora: un paquet de $C_{\text{in}} \cdot k^2$ pesos + `1` *bias*.
- Si volem `C_out` filtres diferents (ex. `96` detectors de textures/colors):
  $$\text{pesos} = (C_{\text{in}} \cdot C_{\text{out}} \cdot k^2) + C_{\text{out}}$$
- *Exemple (`in_proj` d'`SSRNet`: `Conv2d(3, 96, k=3)`)*: $3 \cdot 96 \cdot 3^2 + 96 = 2.592 + 96 = 2.688$ pesos.
- **Per què no depèn de la mida de la imatge?** Perquè és la mateixa lupa `k × k` passejant-se per més o menys posicions (`128×128` i `512×512` tenen exactament els mateixos pesos). *(Si `k=1`, és una `Linear` aplicada píxel a píxel.)*

### Altres capes del projecte
- **`ConvTranspose2d(C_in, C_out, k)`**: mateixa fórmula que `Conv2d`, $(C_{\text{in}} \cdot C_{\text{out}} \cdot k^2) + C_{\text{out}}$.
- **`GroupNorm(groups, C)`**: $2 \cdot C$ (un paràmetre d'escala $\gamma$ i un de desplaçament $\beta$ per canal).
- **`ReLU` / `GELU` / `Swish` / `Sigmoid` / `Upsample` / `F.interpolate` / `AdaptiveAvgPool2d`**: **`0`** paràmetres.

---

## 3. Desglossament de `SRNet` (`src/models/srnet.py`)

Configuració per defecte ([`conf/model/srnet.yaml`](../conf/model/srnet.yaml)): `channels=3`, `features=128`, `kernel_size=3`, `blocks=3`, `sampling=2`.

1. **`upsample`** — `ConvTranspose2d(3, 3, k = 2*s + 1)`:
   - Per a `sampling=2` ($k=5$): $3 \cdot 3 \cdot 5^2 + 3 = 225 + 3 = 228$
   - Per a `sampling=4` ($k=9$): $3 \cdot 3 \cdot 9^2 + 3 = 729 + 3 = 732$
   - *(A diferència d'`SSRNet`, en `SRNet` el nombre de pesos **sí que depèn lleugerament de `sampling`** perquè la capa `upsample` és entrenable.)*
2. **`add_features`** — `Conv2d(3, 128, k=3)`:
   $$3 \cdot 128 \cdot 3^2 + 128 = 3.456 + 128 = 3.584$$
3. **`residual`** — `blocks` blocs [`ResBlock`](../src/models/layers/residual.py) (2 `Conv2d(128, 128, k=3)` per bloc):
   - 1 `Conv2d`: $128 \cdot 128 \cdot 9 + 128 = 147.584$
   - 1 `ResBlock`: $2 \cdot 147.584 = 295.168$
   - Amb `blocks=3`: $3 \cdot 295.168 = 885.504$ *(amb `blocks=8`: $8 \cdot 295.168 = 2.361.344$)*
4. **`obtain_channels`** — `Conv2d(128, 3, k=3)`:
   $$128 \cdot 3 \cdot 3^2 + 3 = 3.456 + 3 = 3.459$$

| Submòdul (`SRNet`) | `x2, blocks=3` | % | `x4, blocks=8` (`srnet_x4_deep`) | % |
|---|---:|---:|---:|---:|
| `upsample` | 228 | 0,03% | 732 | 0,03% |
| `add_features` | 3.584 | 0,40% | 3.584 | 0,15% |
| `residual` | 885.504 | 99,19% | 2.361.344 | 99,67% |
| `obtain_channels` | 3.459 | 0,39% | 3.459 | 0,15% |
| **Total** | **892.775** | **100,00%** | **2.369.119** | **100,00%** |

---

## 4. Desglossament de `SSRNet` (`src/models/ssrnet.py`)

Configuració baseline ([`conf/model/ssrnet.yaml`](../conf/model/ssrnet.yaml)): `in_channels=3`, `out_channels=31`, `features=96`, `blocks=8`, `kernel_size=3`, `use_ca=true`, `reduction=8`.

1. **`spectral_skip`** — `Conv2d(3, 31, k=1)`: $3 \cdot 31 \cdot 1^2 + 31 = 124$
2. **`in_proj`** — `Conv2d(3, 96, k=3)`: $3 \cdot 96 \cdot 3^2 + 96 = 2.688$
3. **`body`** — `8` blocs [`SpectralResBlock`](../src/models/ssrnet.py#L30-L50):
   - `conv1` + `conv2` (`Conv2d(96, 96, k=3)` cadascuna): $2 \cdot (96 \cdot 96 \cdot 9 + 96) = 166.080$
   - `ChannelAttention` (`hidden = 96 // 8 = 12`): $(96 \cdot 12 + 12) + (12 \cdot 96 + 96) = 1.164 + 1.248 = 2.412$
   - **1 bloc**: $168.492$ $\Rightarrow$ **8 blocs**: $8 \cdot 168.492 = 1.347.936$
4. **`out_proj`** — `Conv2d(96, 31, k=3)`: $96 \cdot 31 \cdot 3^2 + 31 = 26.815$

| Submòdul (`SSRNet`) | Paràmetres | % del total |
|---|---:|---:|
| `spectral_skip` | 124 | 0,01% |
| `in_proj` | 2.688 | 0,20% |
| `body` (`8` blocs) | 1.347.936 | 97,85% |
| `out_proj` | 26.815 | 1,95% |
| **Total** | **1.377.563** | **100,00%** |

- **Nota sobre `sampling`**: en `SSRNet`, canviar `sampling=1` a `2`, `4` o `8` **no altera el nombre de paràmetres**, perquè `F.interpolate(..., mode="bicubic")` no té pesos entrenables.

---

## 5. Desglossament de `SR3UNet` (`src/models/sr3_unet.py`)

Configuració per defecte ([`conf/model/sr3_unet.yaml`](../conf/model/sr3_unet.yaml)): `in_channel=34`, `out_channel=31`, `inner_channel=32`, `norm_groups=16`, `channel_mults=[1, 2, 4, 8]` (canals `32, 64, 128, 256`), `res_blocks=2`, `attn_res=[16]`.

| Submòdul (`SR3UNet`) | CAVE (`34 → 31`) | % | DIV2K (`6 → 3`) | Janspiry def. (`[1,2,4,8,8]`, `rb=3`) |
|---|---:|---:|---:|---:|
| `noise_level_mlp` (`32 → 128 → 32`) | 8.352 | 0,05% | 8.352 | 8.352 |
| `downs` (Encoder + `Downsample`) | 3.556.224 | 23,40% | 3.548.160 | 9.563.552 |
| `mid` (2 blocs a `256` canals + `SelfAttention`) | 2.642.176 | 17,39% | 2.642.176 | 2.642.176 |
| `ups` (Decoder + *skip connections* + `Upsample`) | 8.981.248 | 59,10% | 8.981.248 | 20.023.744 |
| `final_conv` (`GroupNorm + Conv3×3`) | 9.023 | 0,06% | 931 | 9.023 |
| **Total** | **15.197.023** | **100,00%** | **15.180.867** | **32.246.847** |

### Per què `SR3UNet` té ~11× més paràmetres que `SSRNet` i per què `ups` en concentra el 59%?
1. **Canals creixents en profunditat**: als nivells profunds (`mult=4, 8`), la UNet treballa amb **`128` i `256` canals** (`256 × 256 × 9 ≈ 590k` pesos per una sola `Conv3×3`, enfront de `83k` a `SSRNet`).
2. **Per què `ups` pesa més del doble que `downs` (`8,98 M` vs `3,56 M`)**:
   - Cada nivell del decoder té **`res_blocks + 1 = 3` blocs residuals** (en lloc de `2` a l'encoder) per absorbir les connexions *skip*.
   - Com que cada bloc concatena l'activació que puja amb la de l'encoder (`torch.cat((x, feats.pop()), dim=1)`), el nombre de canals d'entrada de `block1` i de `res_conv` es **duplica** (ex. `512 → 256` al nivell més profund).
3. **Diferència mínima entre CAVE (`34 → 31`) i DIV2K (`6 → 3`)**: només canvien la primera convolució (`downs[0]`) i l'última (`final_conv`), una diferència de només `16.156` pesos (`0,1%`).
4. **Igual que a `SSRNet`**, el nombre de paràmetres d'`SR3UNet` és **independent de `sampling`**, perquè `DiffusionExperiment.prepare_condition` reescala la condició amb interpolació bicúbica sense pesos entrenables.

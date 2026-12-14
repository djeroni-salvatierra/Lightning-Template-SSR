# Càlcul del nombre de paràmetres (pesos) d'un model

Guia ràpida per consultar el nombre de paràmetres d'un model tant **des de la terminal** com **a mà** a partir de la seva configuració (`hparams.yaml` o `.hydra/config.yaml`).

---

## 1. Des de la terminal (`src/count_params.py`)

S'ha afegit la comanda [`src/count_params.py`](../src/count_params.py), a la qual li pots passar indistintament:
- un fitxer `hparams.yaml`,
- un fitxer `.hydra/config.yaml`,
- o directament la carpeta d'una execució.

```bash
# A partir de hparams.yaml
/home/diego/MIA/TAMI-template/venv/bin/python -m src.count_params \
  logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/hparams.yaml

# A partir de .hydra/config.yaml
/home/diego/MIA/TAMI-template/venv/bin/python -m src.count_params \
  logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/.hydra/config.yaml

# O directament la carpeta de l'execució
/home/diego/MIA/TAMI-template/venv/bin/python -m src.count_params \
  logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr
```

També accepta sobrescriptures opcionals al final per provar com canviarien els pesos amb altres hiperparàmetres:
```bash
/home/diego/MIA/TAMI-template/venv/bin/python -m src.count_params \
  logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/hparams.yaml \
  model.net.features=128 model.net.blocks=12
```

En Python pur (dins d'un script o notebook), qualsevol mòdul de PyTorch `net` es pot consultar en una línia:
```python
sum(p.numel() for p in net.parameters() if p.requires_grad)
```

---

## 2. Càlcul a mà (desglossament de `SSRNet`)

Per a una capa convolucional `nn.Conv2d(C_in, C_out, k)` (amb `bias=True`, que és el valor per defecte a PyTorch), cada filtre té $C_{\text{in}} \cdot k^2$ pesos i $1$ biaix, i hi ha $C_{\text{out}}$ filtres:

$$\text{pesos} = (C_{\text{in}} \cdot C_{\text{out}} \cdot k^2) + C_{\text{out}}$$

Prenent com a exemple la configuració de [`baseline_ssr/hparams.yaml`](../logs/CAVE/x1/2026-12-04/SSRNet/baseline_ssr/hparams.yaml) (`in_channels=3`, `out_channels=31`, `features=96`, `blocks=8`, `kernel_size=3`, `use_ca=true`, `reduction=8`):

1. **`spectral_skip`** — `Conv2d(3, 31, kernel_size=1)`:
   $$3 \cdot 31 \cdot 1^2 + 31 = 93 + 31 = 124$$

2. **`in_proj`** — `Conv2d(3, 96, kernel_size=3)`:
   $$3 \cdot 96 \cdot 3^2 + 96 = 2.592 + 96 = 2.688$$

3. **`body`** — `8` blocs [`SpectralResBlock`](../src/models/ssrnet.py#L30-L50):
   - `conv1` (`Conv2d(96, 96, k=3)`): $96 \cdot 96 \cdot 9 + 96 = 83.040$
   - `conv2` (`Conv2d(96, 96, k=3)`): $83.040$
   - `ChannelAttention` (`hidden = 96 // 8 = 12`):
     - `Conv2d(96, 12, k=1)`: $96 \cdot 12 + 12 = 1.164$
     - `Conv2d(12, 96, k=1)`: $12 \cdot 96 + 96 = 1.248$
     - Subtotal `CA`: $2.412$
   - **1 bloc**: $83.040 + 83.040 + 2.412 = 168.492$
   - **8 blocs**: $8 \cdot 168.492 = 1.347.936$

4. **`out_proj`** — `Conv2d(96, 31, kernel_size=3)`:
   $$96 \cdot 31 \cdot 3^2 + 31 = 26.784 + 31 = 26.815$$

### Resum total

| Submòdul | Paràmetres | % del total |
|---|---:|---:|
| `spectral_skip` | 124 | 0,01% |
| `in_proj` | 2.688 | 0,20% |
| `body` (`8` blocs) | 1.347.936 | 97,85% |
| `out_proj` | 26.815 | 1,95% |
| **Total** | **1.377.563** | **100,00%** |

- **Mida dels pesos**: ~`5,25 MB` en `float32` (`4` bytes/pes) o ~`2,63 MB` en `float16` (`2` bytes/pes).
- **Nota sobre `sampling`**: en `SSRNet`, canviar `sampling=1` a `2`, `4` o `8` **no altera el nombre de paràmetres**, perquè `F.interpolate(..., mode="bicubic")` no té pesos entrenables.

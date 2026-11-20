# Dubtes Resolts sobre el Projecte

Recull de preguntes i respostes clau sobre el funcionament de `Lightning-Template`.

---

## 1. Quin és el millor valor per a `tile_size`?
**`512`** és el punt òptim per a una GPU de 6 GiB (RTX 3060):
- Més **gran** (`768` o `1024`) → fa menys rajoles (una mica més ràpid), però consumeix més VRAM.
- Més **petit** (`256`) → menys VRAM, però més rajoles i més càlcul repetit als marges solapats.
- Amb `512` (múltiple de `2`, `4` i `8`), una imatge `2040×2040` només fa servir **`~1,1 GiB`** de VRAM (< 20% de la GPU), deixant marge de sobres fins i tot si puges `blocks=8`.

---

## 2. Per què serveix `conf/experiment/`? Cal eliminar el guardat de `.hydra/config.yaml`?
- **`conf/experiment/`** (per exemple `conf/experiment/srnet_x4_deep.yaml`) serveix per guardar **receptes predefinides** abans d'entrenar (només posant-hi els paràmetres que canvien respecte a la configuració base) i llançar-les amb:
  ```bash
  python -m src.train +experiment=srnet_x4_deep
  ```
- **No s'ha d'eliminar el guardat de `.hydra/config.yaml`**: ja el fa **Hydra automàticament** des de l'inici de la plantilla i **`src/test.py` el necessita** per reconstruir el model i el dataset exactes en avaluar qualsevol execució antiga.

---

## 3. Per què `train.py` té `cfg.get("tile_size", 512)` i `cfg.get("tile_overlap", None)` si ja són a `config.yaml`?
Quan les claus existeixen a `conf/config.yaml`, **`cfg.get(...)` llegeix exactament el valor de `config.yaml`**. El segon argument (`512`, `None`) és només un valor de seguretat (*fallback*) perquè el codi no falli si s'avalua a `src/test.py` una execució antiga que encara no tenia aquelles claus al seu `.hydra/config.yaml`.

---

## 4. Què fa `logger.log_hyperparams(...)` a `src/train.py`?
Converteix tota la configuració `cfg` en un diccionari (resolent variables com `${sampling}` o `${oc.env:DATA_DIR}`) i l'escriu a TensorBoard. Això genera el fitxer `hparams.yaml` dins la carpeta de l'execució i omple la pestanya **HPARAMS** de TensorBoard per poder comparar experiments entre si.

---

## 5. A `DIV2K.__getitem__`, s'extreu un *crop* aleatori per imatge i en acabar tornem a començar?
**Exacte.** Amb `patches_per_image=1` i `shuffle=True`, cada època recorre totes les sub-imatges de `512×512` (en ordre barrejat), extreu **1 pegat aleatori de `128×128`** de cadascuna, i en acabar torna a començar la següent època amb nous pegats i orientacions aleatòries.

---

## 6. Com sabem quan s'assignen `augment` i `random_crop` al *training*?
Es defineix explícitament dins `DIV2KDataModule.setup()` a `src/data/div2k.py`:
- **`train_set`**: rep `random_crop=True` i `augment=self.augment` (`True` per defecte a `conf/dataset/div2k.yaml`).
- **`validation_set` i `test_set`**: tenen fixats `random_crop=False` i `augment=False` perquè l'avaluació sigui sempre determinista i reproduïble.

---

## 7. Hauríem de canviar `lr` per defecte a `1e-4`?
**Sí, és molt recomanable.** El valor per defecte de `lr` es troba a **`conf/optimizer/adam.yaml`** (no a `conf/config.yaml`). Baixar-lo de `1.0e-3` a `1.0e-4` evita que les neurones `ReLU` de `ResBlock` morin a l'època 0 quan es treballa amb `128` canals sense `BatchNorm`.

---

## 8. Qui crida a qui en `train` i `test`?
Els diagrames complets de crides són a [flux_execucio.md](./flux_execucio.md).

---

## 9. Diferència entre `batch` i `epoch`
- **Batch**: el grup de mostres que la GPU processa **alhora** per fer **1 sola actualització** dels pesos (`batch_size = 8` pegats).
- **Epoch**: **una passada completa** per tot el conjunt de dades de `train/`. Amb ~610 sub-imatges de `512×512` i `batch_size = 8`, `1 epoch = 77 batches` (77 actualitzacions de pesos).

---

## 10. Com sabem quin és el nucli de `ConvTranspose2d`?
Està definit explícitament dins `SRNet.__init__` a `src/models/srnet.py`:
```python
up_kernel = 2 * sampling + 1
```
És a dir, `5×5` per a `sampling=2`, `9×9` per a `sampling=4` i `17×17` per a `sampling=8`. A `src/models/tiling.py`, la funció `estimate_receptive_radius` inspecciona directament `module.kernel_size` per calcular el marge necessari de forma automàtica.

---

## 11. Si `lr=1e-4` manté el 70,5% de neurones actives, no seria millor que el 100% ho estiguessin?
**No.** Que entre un **50% i un 70%** de les activacions siguin positives (`> 0`) i la resta `0` és **el comportament sa d'una `ReLU`**:
- Si el **100%** fossin sempre positives, la `ReLU` no filtraria mai res ($\text{ReLU}(x) = x$) i la xarxa actuaria com una funció purament **lineal**, perdent capacitat per aprendre patrons no lineals.
- El problema (*Dying ReLU*) només passa quan una neurona dona **`0` per a totes les imatges i tots els píxels sempre** (com passava amb `lr=1e-3`, on el residu mitjà queia a `~2e-5`). Un 70,5% indica que la xarxa és ben viva i s'activa selectivament.

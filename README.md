# Super Resolution & Spectral Super-Resolution (Lightning + Hydra)

Repositori per entrenar i avaluar models de *deep learning* per a **Superresolució Espectral (SSR / LSSR)** sobre **CAVE** (3 canals RGB $\rightarrow$ 31 bandes `400–700 nm`, tant amb **CNN residual `SSRNet`** com amb **Difusió condicional `SR3 UNet`** amb **DDPM / DDIM**) i **Superresolució espacial RGB** sobre **DIV2K** (**`SRNet`**), implementat amb [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) i [Hydra](https://hydra.cc/).

---

## Configuració en un ordinador nou (què cal adaptar)

El codi no conté rutes absolutes del nostre ordinador, però per executar-lo en una altra màquina cal configurar aquests **4 punts**:

1. **Entorn virtual i dependències** (Python 3.12 recomanat):
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate          # en Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Fitxer `.env` obligatori** (no es puja a Git):
   ```bash
   cp .env.example .env
   ```
   Edita `.env` amb les teves rutes locals (`LOG_DIR=logs` i `DATA_DIR=/ruta/al/dataset/DIV2K`).
   > **Important**: encara que només executis experiments amb **CAVE**, Hydra resol `${oc.env:DATA_DIR}` i `${oc.env:LOG_DIR}` dins `conf/config.yaml`, per tant totes dues variables han d'existir al `.env`.
3. **Ubicació del dataset CAVE (`complete_ms_data/`)**:
   Per defecte, [`conf/dataset/cave.yaml`](./conf/dataset/cave.yaml) busca la carpeta `complete_ms_data` a l'arrel del repositori (`root: complete_ms_data`). Si la tens en una altra ubicació:
   - Opció A: crea un enllaç simbòlic `ln -s /ruta/a/complete_ms_data complete_ms_data`
   - Opció B: passa la ruta per terminal: `dataset.datamodule.root=/ruta/a/complete_ms_data`
   *(En la primera execució es generarà automàticament una caché `.pt` dins `complete_ms_data/cache/` per accelerar càrregues futures.)*
4. **Si s'executa en CPU (sense GPU NVIDIA) o en Windows**:
   - Sense GPU CUDA: afegeix `trainer.precision=32-true` a les comandes (els experiments tenen `precision: 16-mixed` pensat per a GPU).
   - En Windows (si hi ha errors de *multiprocessing* amb DataLoader): afegeix `dataset.datamodule.num_workers=0`.

---

## 1. Superresolució Espectral sobre CAVE (SSR / LSSR)

### A) Baseline CNN residual (`SSRNet`)
```bash
# SSR pura (x1: RGB 512x512 -> 31 bandes 512x512)
python -m src.train +experiment=ssr_cave_cnn nickname=baseline_ssr

# Variant de pèrdua (L1 o MSE pura)
python -m src.train +experiment=ssr_cave_cnn loss=l1 nickname=ssr_l1
python -m src.train +experiment=ssr_cave_cnn loss=mse nickname=ssr_mse

# LSSR conjunta espacial + espectral (x2 o x4; requereix task=lssr)
python -m src.train +experiment=ssr_cave_cnn sampling=2 dataset.datamodule.task=lssr nickname=lssr_x2_baseline
```

### B) Difusió condicional amb UNet d'SR3 (`DiffusionExperiment`: DDPM i DDIM)
```bash
# Entrenament SSR pura (x1) amb DDIM per a validació ràpida
python -m src.train +experiment=diffusion_cave_sr3 nickname=diff_sr3_x1

# Entrenament LSSR (x2, reescalat bicúbic de la condició abans de concatenar)
python -m src.train +experiment=diffusion_cave_sr3 sampling=2 dataset.datamodule.task=lssr nickname=diff_sr3_x2
```

### Avaluació en test i inspecció de les 31 bandes
Substitueix `<RUN_DIR>` per la carpeta generada dins `logs/` (ex. `logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr`):

```bash
# Avaluació estàndard (genera test_metrics_best.json i test_images/)
python -m src.test <RUN_DIR>

# En difusió, es pot triar entre DDIM (accelerat) i DDPM (complet) sobre el mateix checkpoint
python -m src.test <RUN_DIR> lightning.test_sampler=ddim lightning.ddim_steps=50
python -m src.test <RUN_DIR> lightning.test_sampler=ddpm

# Inspecció visual i quantitativa de totes les 31 bandes (PSNR per banda + corbes espectrals)
python -m src.inspect_bands <RUN_DIR>

# Recompte detallat de paràmetres des d'hparams.yaml o .hydra/config.yaml
python -m src.count_params <RUN_DIR>/hparams.yaml
```

Per seguir les corbes en directe:
```bash
tensorboard --logdir logs
```

---

## 2. Superresolució RGB sobre DIV2K (`SRNet`)

El pipeline original RGB 2K continua plenament operatiu:
1. Prepara el dataset (`train/` en sub-imatges `512×512`, `validation/` i `test/` en 2K):
   ```bash
   python -m src.data.prepare_dataset /ruta/originals /ruta/preparat --symlink-eval
   ```
2. Entrena i avalua:
   ```bash
   python -m src.train sampling=2 nickname=srnet_x2
   python -m src.test logs/DIV2K/x2/YYYY-MM-DD/SRNet/srnet_x2
   ```

---

## 3. Documentació tècnica (`docs/`)

- [`docs/guia_codi_ssrnet.md`](./docs/guia_codi_ssrnet.md) — Guia completa del pipeline SSR/LSSR (`SSRNet`, `CAVE`, `SSRLoss`, mètriques i precisió `16-mixed`).
- [`docs/esbos_ssrnet.md`](./docs/esbos_ssrnet.md) — Esquemes visuals (Mermaid i ASCII) de `SSRNet`, `SpectralResBlock` i `ChannelAttention`.
- [`docs/conclusions_baseline_ssr.md`](./docs/conclusions_baseline_ssr.md) — Anàlisi de resultats banda a banda (`400–700 nm`) i comparativa entre `SSRNet` (`SSRLoss`, `L1`, `MSE`, `LSSR ×2`) i `SR3 UNet`.
- [`docs/guia_codi_difusio_sr3.md`](./docs/guia_codi_difusio_sr3.md) — Guia del model de difusió condicional (`DiffusionExperiment` + `SR3 UNet`, DDPM vs DDIM i benchmark de VRAM).
- [`docs/notes_intuicio_difusio.md`](./docs/notes_intuicio_difusio.md) — Notes intuïtives i matemàtiques de difusió (Tweedie, *score*, SDE vs ODE/DDIM i mida de CAVE).
- [`docs/calcul_parametres.md`](./docs/calcul_parametres.md) — Càlcul de paràmetres a mà i amb `src/count_params.py` per a tots els models (`SRNet`, `SSRNet` i `SR3 UNet`).
- [`docs/guia_codi_srnet.md`](./docs/guia_codi_srnet.md), [`docs/flux_execucio_srnet.md`](./docs/flux_execucio_srnet.md), [`docs/dubtes_projecte_srnet.md`](./docs/dubtes_projecte_srnet.md) — Documentació del pipeline original RGB (`SRNet` + DIV2K).

---

## 4. Crèdits i referències

- **Plantilla base**: aquest projecte parteix del repositori [`MIA-UIB/Lightning-Template`](https://github.com/MIA-UIB/Lightning-Template) (autor original: `ipereira-uib`), del qual s'ha aprofitat l'arquitectura modular amb PyTorch Lightning i Hydra (`src/base.py`, `src/train.py`, `src/test.py`, `src/models/srnet.py`, `src/data/div2k.py` i `src/callbacks/images.py`).
- **Extensions implementades en aquest treball**: adaptació del pipeline 2K amb *tiling* (`src/models/tiling.py`, `src/data/prepare_dataset.py`), pipeline complet de Superresolució Espectral (CAVE, `SSRNet`, `SSRLoss`, mètriques espectrals), esquema de difusió condicional DDPM/DDIM (`src/diffusion.py`) i eines d'inspecció (`src/inspect_bands.py`, `src/count_params.py`).
- **UNet de difusió (SR3)**: [`src/models/sr3_unet.py`](./src/models/sr3_unet.py) és una adaptació fidel de [`Janspiry/Image-Super-Resolution-via-Iterative-Refinement`](https://github.com/Janspiry/Image-Super-Resolution-via-Iterative-Refinement) (*Saharia et al., "Image Super-Resolution via Iterative Refinement", IEEE TPAMI 2022*).

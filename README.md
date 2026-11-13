# Deep Learning for Super Resolution - Template (Lightning + Hydra)

> **Branca `opcion-b-inyeccion`**: injecció de dependències. Hydra construeix les peces
> (xarxa, loss, optimitzador) i les passa ja fetes a `SuperResolutionTask`. Només
> `train.py` i `test.py` llegeixen la configuració. Vegeu `docs/opciones-arquitectura.md`.

Exemple de codi per entrenar i testejar un model de deep learning per a super resolució
amb [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) i [Hydra](https://hydra.cc/).

## Entorn

```plaintext
> python3.12 -m venv venv
> source venv/bin/activate
> pip install -e ".[dev]"
```

`pip install -e .` instal·la el paquet `superres` (la carpeta `src/superres`) en mode
editable: es pot importar des de qualsevol lloc i els canvis al codi s'apliquen a l'acte.

## Dataset

Descarregau [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) i organitzau imatges d'alta
resolució tallades a 512x512 així (les de baixa resolució les genera el codi):

```plaintext
dataset/
├── train/
├── validation/
└── test/
```

## Estructura

```plaintext
conf/                      configuració de Hydra: una carpeta per cada peça intercanviable
├── config.yaml            tria una opció de cada carpeta + sampling, seed, nickname
├── model/  dataset/  optimizer/  loss/  trainer/
└── experiment/            combinacions amb nom
src/superres/
├── train.py  test.py      els únics fitxers que llegeixen la configuració
├── task.py                SuperResolutionTask: què és un pas d'entrenament i de validació
├── data/                  dataset, datamodule i degradació
├── models/                SRNet i les seves capes (nn.Module purs)
└── callbacks/images.py    comparació d'imatges a tensorboard i guardat en test
tests/
```

La regla del repositori: **cap classe rep `cfg`**. Cada una demana al constructor
exactament el que necessita, i per això es pot usar a mà:

```python
from torch import nn, optim
from superres.models.srnet import SRNet
from superres.task import SuperResolutionTask

task = SuperResolutionTask(net=SRNet(sampling=2), loss=nn.MSELoss(), optimizer=optim.Adam)
```

## Entrenament

```plaintext
> python -m superres.train data_dir=${RUTA_DEL_DATASET} sampling=2 nickname=prova
> python -m superres.train data_dir=... model.net.blocks=8 optimizer.lr=5e-4 loss=l1
> python -m superres.train data_dir=... +experiment=srnet_x4_deep
```

Qualsevol valor de `conf/` es pot canviar des de la terminal. Si no teniu GPU no cal fer
res: `accelerator: auto` tria el dispositiu. Per veure la configuració final sense
entrenar, afegiu `--cfg job`.

Cada execució es guarda a `logs/DIV2K/x{sampling}/YYYY-MM-DD/SRNet/{nickname}/`:

```plaintext
├── .hydra/config.yaml     la configuració exacta que s'ha fet servir
├── checkpoints/best.ckpt  pesos amb la loss de validació més baixa
├── checkpoints/last.ckpt
├── events.out.tfevents.*  tensorboard: losses, PSNR, SSIM i imatges Ref ~ Bic ~ Pred
└── train.log
```

```plaintext
> tensorboard --logdir logs
```

Si repetiu una execució el mateix dia amb el mateix `nickname`, se sobreescriu.

## Testeig

Només cal la carpeta de l'execució; els hiperparàmetres es llegeixen de `.hydra/config.yaml`:

```plaintext
> python -m superres.test logs/DIV2K/x2/YYYY-MM-DD/SRNet/prova
```

Escriu el PSNR i el SSIM mitjans i guarda les imatges (`_out`, `_low`, `_bic`) a
`test_images/` dins la mateixa carpeta.

## Tests i estil

```plaintext
> pytest          # comprova les mides, el dataset i un entrenament complet en miniatura
> ruff check .    # errors d'estil
> ruff format .   # format automàtic
```

## Com afegir coses

| Vull afegir...          | Fitxers nous                                   | Fitxers que modific |
|-------------------------|------------------------------------------------|---------------------|
| Un model                | `models/nou.py` + `conf/model/nou.yaml`        | cap                 |
| Una loss                | `conf/loss/nova.yaml` (i la classe, si no és de torch) | cap         |
| Un optimitzador         | `conf/optimizer/nou.yaml`                      | cap                 |
| Una degradació          | una funció a `data/degradation.py`             | cap                 |
| Un dataset              | `data/nou.py` + `conf/dataset/nou.yaml`        | cap                 |
| Una mètrica             | —                                              | `task.py` (una línia) |
| Una altra tasca (denoising...) | una altra classe com `SuperResolutionTask` | `build_task` a `train.py` |

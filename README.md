# Deep Learning for Super Resolution - Template (Lightning + Hydra)

Aquest repositori és un exemple de codi per entrenar i testejar un model de deep learning per a super resolució, fet amb [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) i [Hydra](https://hydra.cc/).

## Configuració de l'entorn virtual

Assegura't que tens instal·lat python3.12 i virtualenv (es pot fer amb qualsevol gestor d'entorns virtuals).

### Instal·lació de Python 3.12

1. **Instal·la Python 3.12**: Si no tens Python 3.12, pots instal·lar-lo seguint les instruccions del seu lloc web [Python](https://www.python.org/downloads/).
2. Assegura't d'afegir el python al teu PATH.

### Instal·lació de virtualenv
```plaintext
> pip install virtualenv
```
### Creació, activació i instal·lació dels requisits de l'entorn virtual
```plaintext
> python3.12 -m venv venv
> source ${RUTA_DE_LENTORN_VIRTUAL}/venv/bin/activate
> pip install -r requirements.txt
```

## Dataset

Us podeu descarregar les imatges d'alta resolució (HR) del dataset a [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (les de baixa resolució es generen automàticament).

El projecte segueix una arquitectura escalable (**Opció D + *tiling***) apta tant per a 50 imatges com per a milers d'imatges 2K:
1. Col·loca les imatges HR originals (`.png`, `.jpg` o `.jpeg`, de qualsevol resolució) dins `train/`, `validation/` i `test/`.
2. Executa l'script de preparació per pre-tallar `train/` en sub-imatges de `512x512` (lectura ràpida de disc amb consum de RAM constant) i conservar `validation/` i `test/` en 2K senceres:
```plaintext
> python -m src.data.prepare_dataset ${RUTA_ORIGINALS} ${RUTA_PREPARAT}
```
*(Opcionalment pots afegir `--symlink-eval` per enllaçar `validation/` i `test/` sense duplicar fitxers.)*

Durant l'entrenament, [`./src/data/div2k.py`](./src/data/div2k.py) llegeix les sub-imatges sota demanda amb *data augmentation* ($D_4$) i pegats de `128x128`. En validació i test, avalua les imatges 2K senceres mitjançant inferència per rajoles solapades ([`./src/models/tiling.py`](./src/models/tiling.py)) per no superar la VRAM de la GPU sense deixar costures.

```plaintext
dataset_preparat/
├── train/                  # sub-imatges 512x512 generades per prepare_dataset
│   ├── 0001_s000.png
│   ├── 0001_s001.png
│   └── ...
├── validation/             # imatges 2K senceres originals
│   ├── 0801.png
│   └── ...
└── test/                   # imatges 2K senceres originals
    ├── img1.png
    └── ...
```

## Fitxer .env

Les rutes que depenen de cada ordinador no s'escriuen a la comanda: es llegeixen d'un fitxer `.env` a l'arrel del repositori. Copiau la plantilla i posau-hi les vostres rutes:

```plaintext
> cp .env.example .env
```

```plaintext
DATA_DIR=${RUTA_DEL_DATASET}
LOG_DIR=logs
```

`DATA_DIR` és la carpeta del dataset i `LOG_DIR` la carpeta on es guarden els pesos i els logs de tensorboard. Les dues són obligatòries. El `.env` no es puja a git.

## Entrenament

Per entrenar heu d'executar la següent comanda en una terminal on tingueu l'entorn virtual activat. Suposant que esteu dintre de la carpeta del repositori.
```plaintext
> python -m src.train sampling=2 nickname=${NICKNAME}
```
Recordeu que a la carpeta `conf/` hi ha molts de valors que podeu editar, o bé canviar des de la mateixa comanda, per exemple `model.net.blocks=8 optimizer.lr=5e-4 loss=l1`. Si no teniu gpu no cal fer res: el dispositiu es tria automàticament.

Per seguir l'entrenament:
```plaintext
> tensorboard --logdir ${LOG_DIR}
```

## Testeig

Per executar l'script de test no cal repetir els arguments d'instanciació del model: es llegeixen de la configuració que es va guardar durant l'entrenament.

L'script de test només ens demana la carpeta de l'execució que volem avaluar.

Per defecte es guarden els darrers pesos i els que han assolit la millor loss (la més baixa) en el conjunt de validació.

Utilitzem els pesos del best per obtenir les mètriques que millor funcionen en validació.
Cada execució es guarda a la següent ruta:

```plaintext
RUN_DIR="${LOG_DIR}/DIV2K/x2/YYYY-MM-DD/SRNet/${NICKNAME}"
```
o bé,
```plaintext
RUN_DIR="${LOG_DIR}/DIV2K/x2/YYYY-MM-DD/SRNet/default"
```
si no heu introduït cap nickname durant l'entrenament. Els pesos són dins `${RUN_DIR}/checkpoints/`.

Exemple d'execució del testing:
```plaintext
> python -m src.test ${RUN_DIR}
```
Les imatges resultants es guarden a `${RUN_DIR}/test_images/`. Per avaluar els darrers pesos en lloc dels millors, afegiu `--checkpoint last`.

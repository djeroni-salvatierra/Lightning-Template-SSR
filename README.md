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

Us podeu descarregar les dades del dataset en la següent plana web [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).

En aquest exemple s'han agafat imatges d'alta resolució tallades de 512x512 i generam les imatges de baixa resolució nosaltres mateixos.
Si voleu entrenar en condicions diferents haureu d'editar l'script ./src/data/div2k.py.

```plaintext
dataset/
├── train/
│   ├── img1.png
│   ├── img2.png
│   └── ...
├── validation/
│   ├── img1.png
│   ├── img2.png
│   └── ...
└── test/
    ├── img1.png
    ├── img2.png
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

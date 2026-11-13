# Opciones de arquitectura para la plantilla Lightning + Hydra

Documento de decisión. Todavía no hay nada implementado: aquí se comparan tres
formas de construir el repositorio para elegir una.

## Punto de partida

**Qué tiene que hacer** (lo mismo que [TAMI-template](https://github.com/MIA-UIB/TAMI-template)):

- Entrenar una red de superresolución (`SRNet`: convolución transpuesta +
  bloques residuales, sumada a la interpolación bicúbica) sobre DIV2K.
- Generar la imagen de baja resolución promediando bloques de ×2, ×4 o ×8.
- Pérdida MSE, optimizador Adam.
- TensorBoard: pérdida de train y validación, número de parámetros y una
  comparativa de imágenes Referencia ~ Bicúbica ~ Predicción por epoch.
- Guardar los pesos `last` y `best` (menor pérdida de validación).
- Script de test que guarda las imágenes (salida, baja, bicúbica) y da el PSNR
  medio.

**Con qué** : PyTorch Lightning + Hydra, tomando
[MARNet](https://github.com/MIA-UIB/MARNet) como referencia de estilo.

**Criterios, por orden de prioridad:**

1. Pedagógico: un alumno tiene que poder leerlo de arriba abajo.
2. Que enseñe buenas prácticas de programación.
3. Que escale sin volverse un monstruo: añadir algo debe ser añadir ficheros,
   no modificar los que ya hay.
4. La optimización (velocidad, memoria) es secundaria.

Las tres opciones comparten el esqueleto de MARNet: carpeta `conf/` con grupos
de configuración, clases instanciadas con `_target_`, un `LightningDataModule`
y la ruta de logs `logs/{dataset}/x{sampling}/{día}/{modelo}/{nickname}`. Lo
que cambia es **quién conoce la configuración** y **cuántas piezas hay**.

---

## Opción A — Calco de MARNet

### Idea

Un único `LightningModule` genérico, `Experiment`, recibe la configuración
completa y construye dentro todo lo que necesita. Las pérdidas y las métricas
se acumulan y se escriben desde callbacks.

### Estructura

```
conf/
  config.yaml
  dataset/div2k.yaml
  model/SRNet.yaml
  model/train/loss/MSE.yaml
  model/train/optimizer/ADAM.yaml
src/
  train.py
  test.py
  base.py                        # Experiment(cfg)
  data/div2k.py                  # Dataset + DataModule
  models/srnet.py
  models/layers/residual.py
  utils/metrics_calculator.py    # diccionario nombre -> función de métrica
  utils/callbacks/loss_logger.py
  utils/callbacks/metric_logger.py
  utils/callbacks/image_logger.py
.project-root                    # marcador para rootutils
requirements.txt
```

### Cómo se ve el código

```python
# src/base.py
class Experiment(pl.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.model = instantiate(cfg.model.module)
        self.loss_criterion = instantiate(cfg.model.train.loss)
        self.loss = {"train": 0, "validation": 0}   # lo lee LossLogger

    def training_step(self, batch, idx):
        gt, low = batch
        output = self.model(low)
        loss = self.loss_criterion(output, gt)
        self.loss["train"] += loss.item()
        return {"loss": loss, "output": output}

    def configure_optimizers(self):
        return instantiate(self.cfg.model.train.optimizer, params=self.parameters())

    def on_save_checkpoint(self, checkpoint):
        checkpoint["cfg"] = self.cfg                # el test lo recupera de aquí
```

```python
# src/utils/callbacks/metric_logger.py (fragmento)
def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_id, dataloader_idx=0):
    gt, _ = batch                                   # el callback conoce la forma del batch
    self.metrics["validation"].update(preds=outputs, targets=gt)
```

### Qué hay que tocar para crecer

| Quiero añadir… | Ficheros nuevos | Ficheros existentes que modifico |
|---|---|---|
| Un modelo | `models/x.py`, `conf/model/X.yaml` | ninguno |
| Una pérdida | clase + `conf/model/train/loss/x.yaml` | ninguno |
| Una métrica | — | `metrics_calculator.py` (diccionario y `match`) |
| Un dataset con otro formato de batch | dataset + yaml | `base.py` y **todos** los callbacks |
| Otra tarea (p. ej. denoising) | — | `base.py`, con `if` según la tarea |

### A favor

- Idéntico a lo que ya usa el grupo: quien pase de la asignatura a MARNet no
  nota el cambio.
- Pocas clases, y el `Experiment` es realmente genérico mientras el batch tenga
  siempre la misma forma.
- El checkpoint es autosuficiente: lleva la configuración dentro.

### En contra

- **Todo depende de `cfg`.** No se puede crear un `Experiment` en un notebook
  ni en un test sin montar el árbol de configuración entero. Para entender una
  clase hay que ir a leer tres YAML.
- **Acoplamiento oculto.** Los callbacks leen `pl_module.loss`, `pl_module.cfg`
  y la forma del batch. Nada lo declara; se rompe en ejecución cuando alguien
  cambia el dataset.
- **Reinventa lo que Lightning ya da.** Acumular la pérdida a mano y escribirla
  con el `SummaryWriter` es justo lo que hace `self.log`. Además el valor
  acumulado es una suma, no una media, y depende del tamaño del batch.
- El optimizador y la pérdida cuelgan de `model/train/`, así que no se pueden
  combinar libremente desde la línea de comandos sin tocar el YAML del modelo.
- Guardar un `DictConfig` dentro del checkpoint obliga a cargar con
  `weights_only=False`.
- Es el diseño que peor cumple el criterio 3: las dos últimas filas de la tabla
  son las que hacen crecer `base.py` sin control.

---

## Opción B — Inyección de dependencias (recomendada)

### Idea

Mismo esqueleto que MARNet, con una regla: **solo `train.py` y `test.py` leen
la configuración.** Hydra construye la red, la pérdida y el optimizador, y se
los pasa ya hechos al módulo de Lightning. Ninguna otra clase sabe que Hydra
existe.

El módulo deja de llamarse `Experiment` genérico y pasa a ser una **tarea**
concreta (`SuperResolutionTask`): sabe qué es un batch de superresolución y qué
métricas tienen sentido. La red (`SRNet`) sigue siendo un `nn.Module` puro.

### Estructura

```
conf/
  config.yaml             # defaults + sampling, seed, nickname
  model/srnet.yaml
  dataset/div2k.yaml
  optimizer/adam.yaml
  loss/mse.yaml
  trainer/default.yaml
  experiment/             # combinaciones con nombre, opcional
    srnet_x4.yaml
src/
  train.py                # ~40 líneas
  test.py                 # ~40 líneas
  task.py                 # SuperResolutionTask(net, loss, optimizer)
  data/
    div2k.py              # Dataset + DataModule
    degradation.py        # función que genera la baja resolución
  models/
    srnet.py
    layers/residual.py
  callbacks/
    image_logger.py       # comparativa Ref ~ Bic ~ Pred
tests/
  test_srnet.py           # formas de salida para x2, x4, x8
  test_degradation.py
  test_train_smoke.py     # un fast_dev_run con datos sintéticos
pyproject.toml
```

### Cómo se ve el código

```yaml
# conf/config.yaml
defaults:
  - model: srnet
  - dataset: div2k
  - optimizer: adam
  - loss: mse
  - trainer: default
  - _self_

sampling: 2
seed: 42
nickname: default

hydra:
  run:
    dir: logs/${dataset.name}/x${sampling}/${now:%Y-%m-%d}/${model.name}/${nickname}
```

```yaml
# conf/model/srnet.yaml
name: SRNet
net:
  _target_: src.models.srnet.SRNet
  sampling: ${sampling}
  features: 128
  kernel_size: 3
  blocks: 3
```

```yaml
# conf/optimizer/adam.yaml
_target_: torch.optim.Adam
_partial_: true      # faltan los parámetros de la red; los pone la tarea
lr: 1.0e-3
```

```python
# src/task.py
class SuperResolutionTask(L.LightningModule):
    """Define qué significa entrenar y evaluar un modelo de superresolución."""

    def __init__(self, net: nn.Module, loss: nn.Module, optimizer: Callable):
        super().__init__()
        self.net = net
        self.loss = loss
        self.optimizer_factory = optimizer
        self.val_psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.test_psnr = PeakSignalNoiseRatio(data_range=1.0)

    def forward(self, low: Tensor) -> Tensor:
        return self.net(low)

    def training_step(self, batch, batch_idx):
        gt, low = batch
        loss = self.loss(self(low), gt)
        self.log("loss/train", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        gt, low = batch
        pred = self(low)
        self.log("loss/validation", self.loss(pred, gt), prog_bar=True)
        self.val_psnr(pred, gt)
        self.log("PSNR/validation", self.val_psnr)

    def configure_optimizers(self):
        return self.optimizer_factory(self.parameters())
```

```python
# src/train.py
@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)
    run_dir = HydraConfig.get().runtime.output_dir

    datamodule = instantiate(cfg.dataset.datamodule)
    task = SuperResolutionTask(
        net=instantiate(cfg.model.net),
        loss=instantiate(cfg.loss),
        optimizer=instantiate(cfg.optimizer),
    )
    trainer = instantiate(
        cfg.trainer,
        logger=TensorBoardLogger(run_dir, name="", version=""),
        callbacks=[
            ModelCheckpoint(dirpath=f"{run_dir}/checkpoints", filename="best",
                            monitor="loss/validation", mode="min", save_last=True),
            ImageLogger(),
        ],
    )
    trainer.fit(task, datamodule=datamodule)
```

Uso desde la terminal:

```bash
python src/train.py dataset.path=/datos/DIV2K sampling=4 nickname=prueba
python src/train.py model.net.blocks=8 optimizer.lr=5e-4
python src/test.py run_dir=logs/DIV2K/x4/2026-11-13/SRNet/prueba
```

El test no pide hiperparámetros: lee `run_dir/.hydra/config.yaml` (Hydra lo
guarda solo en cada ejecución), reconstruye la misma red y carga
`checkpoints/best.ckpt`.

### Qué hay que tocar para crecer

| Quiero añadir… | Ficheros nuevos | Ficheros existentes que modifico |
|---|---|---|
| Un modelo | `models/x.py`, `conf/model/x.yaml` | ninguno |
| Una pérdida | clase + `conf/loss/x.yaml` | ninguno |
| Un optimizador o scheduler | `conf/optimizer/x.yaml` | ninguno |
| Una métrica | — | `task.py`, dos líneas |
| Un dataset de superresolución | `data/x.py`, `conf/dataset/x.yaml` | ninguno |
| Otra tarea (p. ej. denoising) | `tasks/denoising.py` + su yaml | ninguno (la tarea pasa a elegirse por config) |

### A favor

- **Cada pieza se entiende y se prueba sola.** `SRNet(sampling=2)` funciona en
  un notebook; `SuperResolutionTask(net, nn.MSELoss(), Adam)` también. Los
  tests no necesitan Hydra.
- **Las dependencias están a la vista** en la firma del constructor, con tipos.
  Es la buena práctica que más se transfiere fuera de este repo.
- Pérdida, optimizador y modelo son grupos independientes: se combinan desde la
  línea de comandos sin editar ningún YAML.
- Usa Lightning como está pensado (`self.log`, `torchmetrics`), así que hay
  menos código propio que mantener y las medias por epoch salen bien.
- La forma del batch solo la conoce la tarea; los callbacks reciben lo que
  necesitan.
- Escala por adición: cuando haga falta una segunda tarea se añade una clase,
  no un `if`.

### En contra

- Se aparta de MARNet: los nombres (`Experiment` → `SuperResolutionTask`) y la
  disposición de `conf/` no coinciden exactamente.
- Hay que explicar `_partial_: true`, que es el concepto menos intuitivo de
  Hydra.
- Las métricas viven en la tarea y no en la configuración. Añadir una es editar
  código, aunque sean dos líneas. Es deliberado, para no tener un registro de
  nombres como en A, pero es menos "configurable".
- La configuración no viaja dentro del checkpoint sino en la carpeta de la
  ejecución: si alguien copia solo el `.ckpt` a otro sitio, pierde los
  hiperparámetros.

---

## Opción C — Estilo lightning-hydra-template

### Idea

Seguir la plantilla pública más extendida
([ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)).
Es la opción B llevada al extremo: **todo** es un grupo de configuración,
incluidos callbacks, loggers, rutas y búsqueda de hiperparámetros. `train.py`
no nombra ninguna clase.

### Estructura

```
configs/
  train.yaml  eval.yaml
  data/div2k.yaml
  model/srnet.yaml
  callbacks/default.yaml  model_checkpoint.yaml  early_stopping.yaml
            image_logger.yaml  rich_progress_bar.yaml  model_summary.yaml
  logger/tensorboard.yaml  csv.yaml  wandb.yaml  many_loggers.yaml
  trainer/default.yaml  cpu.yaml  gpu.yaml  ddp.yaml
  paths/default.yaml
  hydra/default.yaml
  experiment/srnet_x4.yaml
  hparams_search/optuna.yaml
  debug/default.yaml  fdr.yaml  overfit.yaml  profiler.yaml
  extras/default.yaml
  local/
src/
  train.py  eval.py
  data/div2k_datamodule.py  components/div2k.py
  models/sr_module.py       components/srnet.py  components/residual.py
  utils/instantiators.py  logging_utils.py  pylogger.py  rich_utils.py  utils.py
tests/
Makefile  pyproject.toml  .pre-commit-config.yaml  .env.example
```

### Cómo se ve el código

```python
# src/train.py
def train(cfg: DictConfig):
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    logger = instantiate_loggers(cfg.get("logger"))
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)
    log_hyperparameters({"cfg": cfg, "model": model, "trainer": trainer})
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))
```

```bash
python src/train.py experiment=srnet_x4 trainer=gpu logger=wandb
python src/train.py -m hparams_search=optuna experiment=srnet_x4
```

### Qué hay que tocar para crecer

Igual que en B, y además un logger, un callback o una búsqueda de
hiperparámetros nuevos son solo un YAML. Nunca se modifica `train.py`.

### A favor

- Es un estándar reconocible: quien lo aprende entiende media comunidad de
  investigación.
- Es el techo de escalabilidad: multi-GPU, barridos, varios loggers y modos de
  depuración vienen resueltos.
- Muy buenas prácticas de serie (tests, pre-commit, Makefile, `.env`).

### En contra

- **Unos 40 ficheros YAML antes de entrenar nada.** Para un alumno, saber qué
  clase se ejecuta exige seguir cuatro niveles de `defaults`. Falla el
  criterio 1.
- `src/utils/` trae varios cientos de líneas de infraestructura que nadie del
  curso va a leer ni necesita.
- La mayoría de grupos (ddp, optuna, wandb, profiler) no se usarán en una
  asignatura. Es complejidad pagada por adelantado.
- Se aleja de MARNet mucho más que B.
- "No volverse un monstruo" es difícil de defender si se empieza siéndolo.

---

## Comparativa

| | A — Calco MARNet | B — Inyección | C — Plantilla completa |
|---|---|---|---|
| Ficheros YAML iniciales | 5 | 6–7 | ~40 |
| Clases que dependen de `cfg` | todas | ninguna (solo los scripts) | ninguna |
| Se puede probar una clase sin Hydra | no | sí | sí |
| Añadir un modelo | fichero + yaml | fichero + yaml | fichero + yaml |
| Añadir una tarea distinta | editar `base.py` | clase nueva | clase nueva |
| Parecido con MARNet | total | alto | bajo |
| Curva de entrada para un alumno | baja | baja-media | alta |
| Riesgo de crecer mal | alto | bajo | bajo (ya nace grande) |

**Recomendación: B.** A es la más familiar, pero concentra el crecimiento en un
solo fichero. C resuelve problemas que la asignatura no tiene. B se queda con
el vocabulario de MARNet y añade una regla que se explica en una frase: la
configuración se lee solo en los scripts de entrada. Si algún día hace falta
algo de C (barridos, más loggers), se añade como un grupo más sin rehacer nada.

---

## Mejoras independientes de la opción

Se pueden aceptar o descartar una a una. Las marcadas con (B/C) ya van
implícitas en esas opciones; en A serían un cambio respecto a MARNet.

### 1. Métricas con `torchmetrics` y `self.log` (B/C)

Sustituye la acumulación manual y el `LossLogger`. Lightning promedia por
epoch, respeta el tamaño de batch y escribe en TensorBoard.
*Coste:* se pierde la gráfica combinada `loss/comparison` de `add_scalars`; en
TensorBoard se consigue lo mismo superponiendo `loss/train` y
`loss/validation`.

### 2. Una carpeta por ejecución con su configuración guardada (B/C)

Hydra crea la carpeta de la ejecución y deja dentro `.hydra/config.yaml`. El
test recibe solo `run_dir`. Elimina la clase de error que hoy tiene
TAMI-template, donde `features` vale 128 por defecto al entrenar y 64 al
testear.
*Coste:* dos ejecuciones el mismo día con el mismo `nickname` comparten
carpeta. Se puede añadir la hora a la ruta o exigir un `nickname` distinto.

### 3. Paquete instalable con `pyproject.toml`

`pip install -e .` en lugar de `rootutils` + `.project-root`. Las dependencias
se declaran con rangos (`torch>=2.4`, `lightning>=2.4`, `hydra-core>=1.3`) y no
como salida de `pip freeze`: el `requirements.txt` de MARNet contiene rutas
locales de conda y no se puede instalar en otra máquina.
*Coste:* un concepto más que explicar (instalación editable). Alternativa
intermedia: mantener `rootutils` y limpiar solo el `requirements.txt`.

### 4. Dispositivo automático

`accelerator: auto` en `conf/trainer/default.yaml`. El mismo comando funciona
con y sin GPU, y desaparecen los `cuda:0` escritos en el código.
*Coste:* ninguno.

### 5. Degradación separada del dataset

`degradation.py` con una función `average_pool_downsample(gt, sampling)`; el
dataset la recibe como argumento. Cambiar a bicúbica o añadir ruido es crear
otra función, y es un buen primer ejercicio para los alumnos.
*Coste:* un fichero más.

### 6. Carga perezosa de DIV2K

Leer cada imagen al pedirla y recortar un parche aleatorio, en vez de trocear
todo el dataset en RAM al arrancar.
*Coste:* cambia el comportamiento (parches aleatorios en lugar de una rejilla
fija; validación con recorte central) y es más lento por epoch sin caché. Es
optimización de memoria, así que por los criterios acordados **yo la dejaría
fuera** y mantendría la carga en memoria del original, que además es más fácil
de leer.

### 7. `ruff`, `pre-commit`, tipos, docstrings y tests mínimos

Formato y lint automáticos, anotaciones de tipos en las firmas públicas y tres
tests: formas de salida de `SRNet`, la degradación, y un `fast_dev_run`
completo con imágenes sintéticas.
*Coste:* más ficheros en la raíz y un paso más de instalación. Versión
reducida: tipos, docstrings y tests, sin `pre-commit`.

### 8. Semilla en la configuración

`seed: 42` en `config.yaml` y `seed_everything` dentro de `main`, no como
constante a nivel de módulo.
*Coste:* ninguno.

---

## Decisiones pendientes

1. Opción: A, B o C.
2. Mejoras que se descartan (dudosas: la 6, y el alcance de la 7).
3. Idioma de comentarios, docstrings y README: catalán como el original, o
   castellano/inglés.
4. Si se mantiene el nombre `Experiment` de MARNet aunque se elija B.

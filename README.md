# openPit_proyect

Planificación de la extracción de una mina a cielo abierto con **Q-learning tabular**
como línea base, comparado con Dyna-Q, Prioritized Sweeping, DQN y Double DQN.
El agente recorre el modelo de bloques y decide qué bloques extraer para maximizar el
VAN del plan, respetando las precedencias del talud. La formulación se basa en
Quelopana & Navarra (2021).

## Resultados nominales con diez semillas

El [cierre experimental](docs/cambios-desde-86796b0.md#nominal-10) reúne 150 entrenamientos
de 20.000 transiciones con las semillas 0–9. La tabla presenta el **VAN medio de la política
final con prioridad de STOP**, incluidos los recorridos vacíos y las pérdidas. La entrega
del mejor plan visto durante el entrenamiento se mide aparte.

| Modelo | 105 bloques | 495 sin límite | 495 en dos períodos |
| --- | ---: | ---: | ---: |
| Q-learning | 336.000 | 835.842 | 46.782 |
| Dyna-Q | 336.000 | 835.842 | 661.408 |
| Prioritized Sweeping | 336.000 | 835.842 | 664.303 |
| DQN | 336.000 | −5.737.045 | −5.773.557 |
| Double DQN | 332.000 | −3.704.604 | −5.089.675 |
| **Óptimo MILP** | **336.000** | **835.842** | **705.436,52** |

En 495 bloques y dos períodos, Prioritized Sweeping obtuvo el 94,17 % del óptimo y
Dyna-Q el 93,76 %. Ambos terminaron con ganancias en sus 200 recorridos. El VAN de
669.664 de Dyna-Q se repitió en ocho semillas. La media de las diez fue 661.408.
Q-learning guardó planes por un VAN medio de 666.497, aunque su política con STOP
dejó vacíos 180 de 200 recorridos.

El [desempate económico de R3](#desempate-r3) está activo en los tabulares con conos.
En estos casos nominales, la estimación del CSV coincide con el valor realizado.
Los [resultados por semilla y las huellas de los datos](docs/cambios-desde-86796b0.md#nominal-10)
permiten identificar qué se evaluó y reproducir la comparación.

### Tiempo medio de ajuste por semilla (s)

| Modelo | 105 bloques | 495 sin límite | 495 en dos períodos |
|---|---:|---:|---:|
| Q-learning | 1,52 | 6,98 | 11,14 |
| Dyna-Q | 5,70 | 25,37 | 27,10 |
| Prioritized Sweeping | 1,90 | 19,31 | 20,68 |
| DQN | 10,70 | 19,83 | 20,18 |
| Double DQN | 12,83 | 26,10 | 24,35 |

El ajuste incluye las evaluaciones periódicas. El equipo entró en reposo durante parte
de la ejecución. Los tiempos del cronómetro excluyeron pausas de suspensión y son
orientativos. El [cierre del pipeline](docs/cambios-desde-86796b0.md#cierre-pipeline)
detalla la dispersión, los milisegundos por plan y las brechas de entrega y política
frente al óptimo MILP. La referencia del cliente coincidió con el óptimo de dos períodos.

### Piloto de incertidumbre R1–R4

La [prueba con perturbaciones sintéticas](docs/cambios-desde-86796b0.md#resultados-r1-r4)
se ejecutó por separado con tres semillas. En dos períodos y con variación de ±20 %,
Prioritized Sweeping con entrenamiento variable promedió 215.843 en 60 recorridos.
Hubo 20 rentables, 39 vacíos y una pérdida. Los tabulares se abstuvieron en todas las
pruebas con capacidad fuera del rango entrenado. El piloto no acredita que los agentes
puedan operar de forma autónoma en una faena real.

> **R5 es opcional.** La agrupación de capacidades y el ajuste de hiperparámetros quedan
> fuera de la referencia final.

## Modelos disponibles

| Clave | Archivo | Qué hace | Presupuesto (`cost_unit`) |
|---|---|---|---|
| `q_learning` | `src/models/q_learning.py` | Q-learning tabular (línea base): una actualización por paso real | `transitions` (pasos reales) |
| `dyna_q` | `src/models/dyna_q.py` | Q-learning + modelo aprendido de las transiciones vividas: `planning_steps` actualizaciones simuladas por paso real, con pares sorteados | `transitions`; además `planning_updates` |
| `prioritized_sweeping` | `src/models/prioritized_sweeping.py` | Como Dyna-Q, pero actualiza primero los pares de mayor \|error TD\| (> `theta`) y propaga hacia sus predecesores | `transitions`; además `planning_updates`, `queue_pushes` |
| `dqn` | `src/models/dqn.py` | Q-learning con una red neuronal pequeña en vez de la tabla: la red recibe atributos del cono de cada acción, así que generaliza entre bloques; memoria de repetición y red objetivo | `transitions` (acciones de cono); además `updates` (de la red) |
| `double_dqn` | `src/models/double_dqn.py` | La red online selecciona la acción siguiente y la red objetivo la evalúa | `transitions` y `updates`, como DQN |

**Espacio de acciones (`action_space`, en el YAML de cada modelo).** Los cinco modelos pueden
recorrer la mina de dos formas:

- `cursor` (predeterminado en los constructores tabulares): caminan con el cursor de 6 direcciones desde el
  bloque inicial (réplica de Quelopana & Navarra); cada paso extrae el cono pendiente del
  bloque al que llega, y en el primer paso pueden detenerse sin extraer nada.
- `cone` (configurado en los cinco YAML de comparación): elección libre: cada acción extrae el cono completo de
  cualquier bloque cuyo cono pendiente quepa en la capacidad, sin cursor ni bloque inicial.

Con `action_space: cone` los tabulares exploran igual que DQN, lo que permite compararlos con
las mismas acciones (requiere `state: physical`). DQN con `cursor` describe cada movimiento con
el cono del bloque al que llega. Las transiciones solo se comparan entre modelos con el mismo
`action_space`. Con `planning_steps: 0`, Dyna-Q y Prioritized Sweeping son exactamente
Q-learning, con cualquiera de los dos.

La comparación en `configs/cone/` incluye los cinco modelos con `action_space: cone`, el mismo
presupuesto (20.000 transiciones), la misma exploración y 10 semillas:
`python main.py experiments --config configs/cone/config.yml`.

**Potencial de estéril repartido** (`src/training/potential.py`): estimación del valor que
queda por ganar. Cada bloque de mineral paga el estéril de su cono, pero un estéril que está
en los conos de varios minerales se reparte en partes iguales entre ellos; el potencial es la
suma de lo que le queda positivo a cada mineral aún en el suelo. Los tabulares lo usan como
valor inicial de Q con `initial_q: shared_waste` (equivale a *reward shaping* por potencial,
Wiewiora 2003); DQN lo usa como atributo. Los hiperparámetros de cada uno, con su justificación,
están comentados en `configs/<clave>.yml`.

## Estructura

```
.
├── main.py                    # Punto de entrada: train, experiments, milp, evaluate-plan y optimize-plan
├── configs/                   # Un YAML + un módulo de lectura por tema (ver Configuración)
│   ├── __init__.py            # PROJECT_ROOT, rutas y lectura estricta común
│   ├── config.yml             # Común a todos los modelos: datos, problema, entorno, semillas, modelos a correr
│   ├── config_settings.py
│   ├── model_settings.py      # Lector genérico del YAML de cualquier modelo (params + distribuciones)
│   ├── q_learning.yml         # Hiperparámetros de Q-learning y sus distribuciones (convención: <clave>.yml)
│   ├── dyna_q.yml, prioritized_sweeping.yml, dqn.yml, double_dqn.yml
├── environment.yml            # Entorno conda (Python 3.12)
├── data/                      # Datos (no se versionan, salvo los ejemplos)
│   ├── raw/                   # Archivos de origen (p. ej. el Excel del cliente)
│   └── processed/             # CSV estándar que lee el pipeline (+ *.example.csv versionados)
├── tools/                     # Conversión de archivos de origen a CSV estándar (ver tools/README.md)
├── src/
│   ├── runner.py              # Bucle común de los modos que entrenan: una corrida por semilla y
│   │                          # comparación con la referencia, sin conocer el modelo
│   ├── data/
│   │   ├── dataset.py         # Lectura de bloques y planes; bloques alcanzables
│   │   ├── instance.py        # MineInstance: mina, precedencias, problema y entorno que recibe cada modelo
│   │   └── precedences.py     # Regla de precedencia del talud
│   ├── envs/mine_env.py       # Entorno: simulador puro (transition), episodio vivo (reset/step) y vista
│   │                          # por conos (cone_actions, extract, cone_step); action_space elige cuál
│   │                          # usan view_actions/view_step y el episodio vivo
│   ├── models/
│   │   ├── base.py            # MineEstimator: contrato común (estimador de scikit-learn, costo y traza)
│   │   ├── register.py        # @register y REGISTRY: clave -> estimador y dataclass de hiperparámetros;
│   │                          # importa solo src/models/<clave>.py de los modelos pedidos
│   │   ├── tabular.py         # TabularQ: base de los modelos tabulares (bucle de entrenamiento, gancho observe)
│   │   ├── q_learning.py      # Q-learning tabular (línea base): TabularQ sin planificación
│   │   ├── dyna_q.py          # Dyna-Q: TabularQ + modelo aprendido y planificación uniforme
│   │   ├── prioritized_sweeping.py  # Prioritized sweeping: TabularQ + cola de prioridades
│   │   ├── double_dqn.py      # Selección online y evaluación con la red objetivo
│   │   ├── dqn.py             # DQN: red pequeña sobre atributos del cono de cada acción
│   │   └── exploration.py     # Curvas de epsilon (exploración)
│   ├── training/
│   │   ├── rewards.py         # Recompensa: VAN incremental de lo extraído
│   │   └── potential.py       # Potencial de estéril repartido (initial_q de los tabulares, atributo de DQN)
│   └── evaluation/
│       ├── metrics.py         # Verificador independiente de planes (factibilidad y VAN)
│       ├── reporter.py        # report.json, planes CSV y trazabilidad
│       ├── plots.py           # Curva de aprendizaje (SVG)
│       ├── milp.py            # Óptimo por períodos con capacidad y precedencias
│       ├── benchmark.py       # Óptimo exacto por máximo cierre (caso de 1 período, usado en tests)
│       └── tiny_oracle.py     # Mina de 6 bloques con óptimo por enumeración (usado en tests)
├── tests/                     # Tests automatizados (unittest): test_estimator_contract.py revisa a todo
│                              # modelo registrado y test_<modelo>.py su comportamiento propio;
│                              # golden/ guarda las huellas de Q-learning (test_golden_q_learning.py)
└── artifacts/                 # Resultados: ejecuciones locales (no se versionan)
```

## Instalación

```bash
conda env create -f environment.yml
conda activate openpit
python -m unittest discover -s tests -v
```

Dependencias: Python 3.12, `pyyaml`, `scikit-learn`, `scipy` (intervalos de confianza),
`pandas` y `openpyxl` (estas dos últimas solo para `tools/`). GitHub Actions corre los tests en cada push y pull request.

## Datos

El pipeline solo lee dos CSV estándar:

- **Bloques** (`data/processed/data.csv`): `id,x,y,z,value[,tonnes]`, con **Z mayor = superficie**.
- **Plan o solución** (`data/processed/solution.csv`): `order,id,period`. `order` puede ir
  vacío si la solución es solo un conjunto de bloques.

Los archivos de origen se convierten con los scripts de `tools/`. Por ejemplo, para los
Excel del cliente (caso de 105 bloques y 1 período, y caso de 495 bloques y 2 períodos):

```bash
python -m tools.prepare_blocks data/raw/data.xlsx --surface z-max --sheet "105 Bloques" \
    --map ID=id X=x Y=y Z=z Valor=value
python -m tools.extract_solution data/raw/data.xlsx
```

Para reproducir el caso de **495 bloques**, obtén el Excel del cliente de dos períodos
y guárdalo como `data/raw/Bloques495_2p.xlsx`. Git ignora los datos del cliente. Desde
la raíz del repositorio, en el entorno definido en `environment.yml`, ejecuta:

```bash
python -m tools.prepare_blocks data/raw/Bloques495_2p.xlsx --surface z-max --sheet "495 Bloques" \
    --map ID=id X=x Y=y Z=z Valor=value
python -m tools.extract_solution data/raw/Bloques495_2p.xlsx
python main.py experiments --config configs/config.yml
```

El YAML común usa rutas relativas al repositorio, semillas de 0 a 9, capacidad de 108
bloques por período y descuento del 8 %. Los presupuestos y recorridos de evaluación
están en el YAML de cada modelo. La solución de VAN 705.437 citada en el informe es
la referencia del cliente. El reporte recalcula su VAN y verifica la factibilidad
del plan. Para certificar el óptimo de forma independiente, ejecuta
`python main.py milp --config configs/config.yml`. El modelo binario decide en qué período
extraer cada bloque, como máximo una vez. Impone precedencias acumuladas, capacidad y
alcanzabilidad, con descuento desde el período cero. El óptimo corresponde al problema
minero, sin restricciones de movimiento del cursor ni límite de pasos del agente.
El certificado en `artifacts/milp/` incluye la cota superior, la brecha y el VAN verificado
de `plan.csv`. La solución del cliente se compara después de resolver. Con los 495 bloques
del caso de dos períodos se obtuvo 705.436,518519 y brecha cero.

`extract_solution` lee la solución pintada en la hoja `Resultado`, sea cual sea el tamaño de
la grilla, y asigna a cada bloque el período de su color según la leyenda (Período 1 del
Excel = `period` 0). No fija las variables del problema: `periods`, `capacity` y
`discount_rate` se escriben a mano en `configs/config.yml`. Como ayuda, el `solution.meta.json`
guarda los bloques por período y los valores que el Excel informa junto a la solución
(valor máximo y capacidad), para compararlos con `evaluate-plan`.

Detalle de formatos y validaciones: [`tools/README.md`](tools/README.md). Hay ejemplos
versionados en `data/processed/*.example.csv`.

## Configuración

Toda ejecución se define en el YAML común que recibe `--config` (por defecto
`configs/config.yml`). Ese archivo indica qué modelos correr; los hiperparámetros del modelo
`<clave>` están, por convención, en `configs/<clave>.yml` (junto al YAML común). Todo lo que
define la tarea va en el común y lo que define cómo aprende un modelo va en el YAML del
modelo. Una clave desconocida, en cualquiera de los dos, es un error.

`configs/config.yml` (común):

| Sección | Parámetros |
|---|---|
| raíz | `data`, `solution` (`null` = sin referencia), `output` (carpeta raíz de resultados), `seeds`, `name` (opcional: se agrega al nombre de cada carpeta de resultados) |
| `problem` | `periods`, `discount_rate`, `capacity` (`null` = sin límite), `capacity_unit` (`blocks` \| `tonnes`) |
| `environment` | `max_steps` (corte de seguridad por episodio), `horizon` (`external` \| `finite`) |
| `train` | modelo del modo `train` (una clave; su YAML es `configs/<clave>.yml`) |
| `experiments` | lista de modelos del modo `experiments`, todos con las mismas `seeds` |
| `tuning` | búsqueda aleatoria del modo tuning (aún no implementado), igual para todos los modelos: `n_iter` (configuraciones sorteadas), `search_seed` (semilla del sorteo), `seeds` (semillas de entrenamiento de cada configuración; no pueden repetir `seeds`) |

`configs/q_learning.yml`:

| Sección | Parámetros |
|---|---|
| `params` | `state` (`physical` \| `position`), `alpha`, `gamma`, `epsilon`, `epsilon_schedule` (`linear` \| `constant`), `transitions` (presupuesto por semilla), `policy_rollouts` (planes construidos con la política aprendida), `initial_q` (`zero` \| `shared_waste`: valor inicial de Q), `action_space` (`cursor` \| `cone`: movimientos desde el bloque inicial o elección libre de conos; `cone` requiere `state: physical`) |
| `tuning.distributions` | distribución de cada parámetro de `params` a ajustar: `uniform` y `loguniform` (`low`, `high`), `randint` (`low`, `high` enteros, ambos incluidos) o `choice` (`values`); un parámetro entero solo acepta `randint` o `choice`. Los que no aparecen quedan fijos. Se valida al leer el archivo. `transitions` y `policy_rollouts` no se ajustan |

`configs/dyna_q.yml` y `configs/prioritized_sweeping.yml`: los mismos `params` que Q-learning
(con `state: physical` obligatorio) más `planning_steps` (actualizaciones de planificación por
paso real; 0 = Q-learning) y, en Prioritized Sweeping, `theta` (prioridad mínima para entrar a
la cola, en unidades de VAN). `configs/dqn.yml`: `gamma`, `epsilon`, `epsilon_schedule`,
`transitions` (acciones por semilla) y `policy_rollouts` como los tabulares, `action_space`
(`cone` por defecto \| `cursor`), más la red
(`hidden_units`, `hidden_layers`, `learning_rate`) y el entrenamiento (`batch_size`,
`replay_size`, `warmup` transiciones al azar antes de entrenar, `train_every`, `target_update`
transiciones entre copias de la red objetivo).

La comparación usa `cone`, horizonte externo, 20.000 transiciones y ε constante de 0,3.
Para aislar el efecto de cada variante, copia la carpeta de configuración y cambia únicamente
`initial_q` a `shared_waste` en los tabulares o `epsilon_schedule` a `linear` en todos.
Mantén las semillas, datos, presupuesto y demás parámetros. El modo `experiments` rechaza
mezclas de `cursor` y `cone` antes de entrenar.

Para comparar solo las redes usa `experiments: [dqn, double_dqn]`. Tienen archivos YAML,
carpetas y filas independientes. Comparten el entrenamiento y difieren en el cálculo
del valor futuro. En Double DQN, si la mejor acción online vale cero o menos se usa STOP.
Si la red online elige extraer, se conserva incluso una evaluación negativa de la red objetivo.
STOP cuenta para el calendario de entrenamiento y sincronización. La primera actualización
crea la red objetivo y después se copia en cada múltiplo de `target_update`.

<a id="desempate-r3"></a>
### Desempate económico en los tabulares

Q-learning, Dyna-Q y Prioritized Sweeping usan `cone_tie_break: economic` por defecto
con `action_space: cone`. La opción está en `params` de los YAML de `configs/` y
`configs/cone/`. Para repetir la línea base anterior, usa `cone_tie_break: random`.

1. En explotación se consideran solo las acciones factibles con la Q máxima. En la
   evaluación con prioridad de STOP, si STOP está entre ellas se detiene la operación.
2. El sorteo original conserva la probabilidad de parar o avanzar de período. Si toca
   extraer, gana el cono de mayor valor neto entre las extracciones empatadas en Q.
3. Se suma el valor del CSV de los bloques pendientes, incluidos los predecesores
   necesarios. Cada bloque ya extraído aporta cero. Si varios conos tienen el mismo
   valor máximo, el desempate entre ellos es aleatorio.

La exploración ε conserva su distribución uniforme. La regla no modifica la recompensa,
la actualización de Q, el modo `cursor` ni las redes. En el caso nominal el CSV también
determina la recompensa, por lo que la política cuenta con información económica previa.

Los YAML incluidos usan las diez semillas del cierre nominal. Consulta
`stop_policy_mean` en `summary.csv` del modo `experiments` para los cinco modelos.
En las redes, STOP gana cuando ninguna acción tiene Q positiva. En la ejecución histórica
las dos modalidades coincidieron en las redes. Para contrastar el piloto fijo de tres semillas, usa `seeds: [0, 1, 2]`
en una copia de la configuración con sus YAML de modelos.

### Atributos económicos de DQN y Double DQN

La configuración principal usa `feature_set: base`, que reproduce las diez entradas originales y es el valor
predeterminado cuando se omite la clave. En `configs/cone/`, con `feature_set: economic`, las dos redes usan
las mismas siete entradas adicionales. Los pesos de una variante requieren el mismo
conjunto de atributos al volver a evaluar la política.

| Columna | Información al evaluar la acción |
|---|---|
| 10 | Costo del estéril extraído que pertenece al cono de al menos un bloque de valor positivo alcanzable. Cada bloque se cuenta una vez. |
| 11 | Costo del estéril extraído fuera de esos conos. Vale cero para un movimiento sin extracción. |
| 12 | Valor del mineral que queda directamente accesible al retirar sus últimos predecesores. Excluye lo ya extraído y lo que ya era accesible. |
| 13 | Fracción de capacidad libre tras la acción. Avanzar de período la restablece. |
| 14 | Capacidad adicional que exigiría extraer todo el mineral pendiente y sus predecesores, en unidades de capacidad por período. |
| 15 | Valor del mineral accesible que cabe individualmente en la capacidad restante del período resultante. |
| 16 | Pérdida estimada por postergar el mineral accesible que antes cabía y ahora queda desplazado. En el último período se pierde todo su valor. |

Las entradas monetarias se descuentan y normalizan por el valor positivo alcanzable.
Las columnas 13 y 14 valen cero sin límite de capacidad. La demanda de la columna 14
considera la unión de los conos pendientes. Las columnas 15 y 16 evalúan cada oportunidad
por separado, sin garantizar que todas quepan juntas. Al avanzar de período se estima el
costo de diferir un período las oportunidades actuales. En modo cursor la accesibilidad
se refiere a las precedencias físicas, con independencia de la distancia de movimiento.
Estos atributos usan solo el estado y los datos de la mina. Las acciones legales, las
recompensas y la selección del mejor plan conservan sus reglas.

## Ejecución

```bash
# Entrena el modelo de train, una vez por semilla, y exporta sus resultados
python main.py train --config configs/config.yml

# Entrena cada modelo de experiments con las mismas semillas y los resume
python main.py experiments --config configs/config.yml

# Verifica un plan y recalcula su VAN (sin --plan evalúa la solución del YAML)
python main.py evaluate-plan --config configs/config.yml [--plan RUTA.csv]

# Optimiza las fechas de un plan ya entregado con la misma configuración
python main.py optimize-plan --config configs/config.yml --plan RUTA.csv
```

**Optimización temporal opcional.** Con dos períodos, `optimize-plan` busca intercambios de
bloques que aumenten el VAN manteniendo la selección, las precedencias y la capacidad.
Con un período o descuento cero conserva el calendario. Rechaza entradas inviables y
horizontes de más de dos períodos. Requiere un CSV explícito e ignora la solución del YAML.
Guarda el plan de entrada ordenado en `original.csv`, el resultado en `plan.csv` y la ganancia
en `report.json` bajo `optimized.gain`. La búsqueda es local y posterior al entrenamiento.
Su ganancia se reporta separada del rendimiento de la política.

Carpetas de resultados (hora local; si el nombre ya existe se agrega `_2`, `_3`…; `name`
del YAML, si está, va al final):

```
artifacts/train/2026-11-26_16-02_train_q_learning/      config.yml, q_learning.yml, report.json, seed-<n>/
artifacts/experiments/2026-11-26_15-30_experiments/     config.yml, summary.csv, summary.json,
                                                        <modelo>/{<modelo>.yml, report.json, seed-<n>/}
artifacts/optimize-plan/2026-11-26_16-11_optimize-plan/ config.yml, report.json, original.csv, plan.csv
artifacts/evaluate-plan/2026-11-26_16-10_evaluate-plan/ config.yml, report.json, plan.csv
```

`config.yml` es una copia exacta del YAML usado, y `<modelo>.yml` la del YAML del modelo.

**Modo experiments.** Antes de entrenar, lee y valida el YAML de todos los modelos de la
lista: un error ahí aborta sin entrenar nada. Después entrena los modelos en orden; cada uno
escribe su `report.json` apenas termina. Si un modelo falla al entrenar, su error (tipo,
mensaje y traceback) queda en `summary.json` y en su `report.json`, y se sigue con el
siguiente. Un modelo **determinista** (atributo de clase `deterministic = True`: su resultado
no depende de la semilla) se ejecuta solo con la primera semilla, así que su resumen tiene
n = 1 y no tiene desviación estándar ni IC. `summary.csv` tiene una fila por modelo: estado,
semillas, VAN medio y desviación estándar, IC 95 %, brecha media, semillas que alcanzan la
referencia, costo hasta la referencia y hasta el mejor plan (media y desviación, en la
unidad del modelo, `cost_unit`), presupuesto gastado e hiperparámetros.

### Tiempo de cómputo

Para comparar los modelos con el mismo presupuesto, usa los siguientes campos de
`report.json → summary`. En `experiments` también están en `summary.csv` y en el resumen
de cada modelo en `summary.json`. Se miden segundos de tiempo transcurrido con un reloj
monotónico. La consola muestra el tiempo por plan en milisegundos.

| Campo | Interpretación |
|---|---|
| `fit_seconds_mean` | Tiempo medio de `fit` por semilla, incluidas las evaluaciones periódicas. |
| `fit_seconds_std` | Desviación estándar muestral entre semillas. Queda vacía con una sola semilla. |
| `fit_seconds_total` | Suma de los tiempos de `fit` de todas las semillas del modelo. |
| `stop_rollout_seconds_mean` | Tiempo medio por plan completo con STOP en la última evaluación, promediado entre semillas. |

El tiempo por plan incluye simulación y validación, también para planes vacíos. Ya está
incluido en el tiempo de ajuste. Interprétalo junto con `stop_policy_mean` y
`stop_policy_empty_rate`, porque detenerse inmediatamente acorta el recorrido.
Para comparar tiempos usa el mismo equipo, carga similar y los mismos presupuestos.

El campo histórico `seeds[].seconds` de `report.json` mide el ajuste individual.
`seeds[].diagnostics.stop_policy.seconds_per_rollout` mide los segundos por plan de esa
semilla. En `summary.csv`, `seconds` sigue midiendo la ejecución completa del modelo,
incluida la escritura de sus archivos.

### Reporte por modelo

Contenido de `report.json` (uno por modelo):

- Configuración común, modelo y sus hiperparámetros (`model`), versión del código y hash de
  los datos. Por semilla, los campos comunes a todo modelo (`score`: VAN del plan entregado,
  `blocks`, `seconds`, `artifacts`, y `cost`: todos los contadores gastados y sus valores en
  el momento en que encontró el plan entregado, con `unit` = la unidad del presupuesto del
  modelo) y los propios del modelo (`diagnostics`).
- El resumen agrega media, desviación estándar e IC 95 % del VAN (t de Student; nulos con 1
  semilla) y el costo hasta el mejor plan.
- La solución de referencia (`reference.kind: provided_plan`) se evalúa después de
  entrenar y guardar todas las semillas. El reporte indica si el plan entregado la
  iguala (`matches_reference`), su
  brecha (`gap_percent` = 100·(ref − VAN)/|ref|), los contadores en el momento en que la
  alcanzó (`cost_to_reference`, nulo si nunca) y los conteos propios del modelo
  (`reference`). En el resumen, `cost_to_reference_mean` y `_std` promedian **solo** las
  semillas que la alcanzaron (`reached_reference`); los valores por semilla están en
  `cost_to_reference_by_seed`.
- `seed-<n>/`: los archivos de cada modelo (por defecto, `plan.csv`). En los cinco modelos:
  - `best_observed.csv`: mejor plan observado durante el entrenamiento (el plan entregado).
  - `policy_best.csv` y `stop_policy_best.csv` contienen el mejor recorrido de la última
    evaluación ordinaria y con prioridad de STOP, respectivamente.
  - `training.json`: historial de episodios y detalle de cada recorrido de evaluación,
    con el plan completo, su VAN, factibilidad y motivo de término. Un plan vacío tiene
    la lista `plan.extractions` vacía.
  - `q-table.json`: tabla Q para los modelos tabulares.
  - `training.svg` muestra los episodios, el mejor plan desde cero (incluidas las mejoras
    dentro del episodio) y el VAN medio de la política por transiciones.
  - `checkpoint.json` guarda los pesos con mayor VAN medio ordinario. `checkpoint_stop.json`
    selecciona los pesos por VAN medio con prioridad de STOP. El campo `stop_on_tie`
    indica qué regla aplicar en inferencia. En empate se conserva la primera evaluación. Para las redes
    se guardan matrices y sesgos por capa con ReLU oculta y salida lineal. Las listas vacías
    representan Q inicial cero. Para los tabulares se guarda la tabla con su inicialización.
    Este archivo permite recuperar la política y excluye el optimizador y la memoria de replay.

El monitor evalúa al 20, 40, 60, 80 y 100 % del presupuesto (redondeo hacia abajo,
sin repetir pasos), en otro simulador y con los mismos desempates por semilla y recorrido.
En `training.json`, `trace` registra mejoras y `policy_evaluations` incluye el VAN, los
recorridos negativos, Q medio y el error TD absoluto medio de las actualizaciones desde
la evaluación anterior, en unidades de VAN. En redes se registra también la última pérdida
en escala normalizada. Los tiempos incluyen las evaluaciones, sus pasos quedan fuera del presupuesto.

En `summary.csv`, `score_mean` mide la entrega y `best_observed_mean` el mejor plan observado.
Por diseño coinciden en los cinco modelos. `policy_final_mean` mide la política final sin piso
y `policy_checkpoint_mean` promedia los mejores checkpoints ordinarios de las semillas.
Con prioridad de STOP, los campos equivalentes son `stop_policy_mean` y
`stop_policy_checkpoint_mean`. Para comparar modelos usa **`stop_policy_mean`**.
Ambas métricas de checkpoint están sujetas a sesgo de selección. En `report.json`, `delivered.periods` y
`diagnostics.policy.best_periods` detallan la entrega y el mejor recorrido final ordinario.
`diagnostics.stop_policy.best_periods` detalla el mejor recorrido final con STOP. El
mineral se cuenta por valor positivo y el estéril por valor no positivo. `runtime.dependencies`
identifica las versiones instaladas.

En Q-learning, el presupuesto (`cost_unit`) son las transiciones reales; `cost` también
reporta `simulator_calls` (llamadas a la transición del entorno; no cuentan las consultas
de acciones disponibles) y `updates` (actualizaciones de Q).

En Q-learning, los conteos contra la referencia son `policy_matches` (rollouts de la política
que la igualan), `policy_rollouts` y `policy_always_matches` (semillas en que todos la igualan).

## Cómo añadir un modelo

Basta con dos archivos; no se edita nada más (en `config.yml` solo se nombra el modelo en
`train` o en `experiments`):

1. `src/models/<clave>.py`: la dataclass de hiperparámetros (con sus reglas en
   `__post_init__`) y el estimador, registrado con `@register`:

   ```python
   @dataclass(frozen=True)
   class MiModeloParams:
       width: int = 10
       FIXED: ClassVar[tuple] = ("max_calls",)    # opcional: campos que el tuning no ajusta
       SMOKE: ClassVar[dict] = {"width": 2}       # valores baratos para el test de contrato

   @register("mi_modelo", params=MiModeloParams)
   class MiModelo(MineEstimator):
       cost_unit = "simulator_calls"   # contador en que se mide el presupuesto (default: transitions)
       deterministic = True            # opcional: no depende de la semilla
       def __init__(self, width=10, random_state=0): ...   # mismos nombres y defaults que Params
       def fit(self, instance): ...    # guarda instance_, counters_ y trace_ (ver src/models/base.py)
       def predict(self, instance): ...
       def diagnostics(self): ...
   ```

   La clave, el nombre del módulo y el del YAML coinciden. Un modelo tabular puede heredar de
   `TabularQ` (`src/models/tabular.py`) y redefinir solo `observe`.
2. `configs/<clave>.yml`: `params` (y, si se quiere, `tuning.distributions`).

`tests/test_estimator_contract.py` lo revisa solo (se descubre por su archivo): parámetros
iguales a la dataclass, clonado, `fit`/`predict`/`score` con planes factibles en dos
instancias (una con 2 períodos, capacidad y horizonte external), `counters_` y `trace_`
válidos, reproducibilidad por semilla y que su YAML de `configs/` cargue.

## Tests

```bash
python -m unittest discover -s tests -v
```

`tests/test_golden_q_learning.py` compara Q-learning con huellas guardadas en
`tests/golden/q_learning.json`: mismos resultados por semilla tras cualquier cambio. Las
huellas dependen de la versión de Python, así que ese test solo corre con Python 3.12 (la
del proyecto) y se omite en otra versión.

Incluyen una mina de 6 bloques cuyo óptimo se obtiene por enumeración exhaustiva: en
10 semillas, el mejor plan observado debe alcanzarlo en todas las combinaciones de estado
y horizonte, y la política también, con `state: physical`.

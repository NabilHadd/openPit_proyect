# openPit_proyect

Pipeline en Python para generar y comparar planes de extracción de una mina a cielo abierto
con aprendizaje por refuerzo. Cada modelo decide qué bloques extraer y en qué período para
maximizar el VAN del plan, respetando las precedencias del talud y la capacidad por período.
Se comparan cinco modelos de aprendizaje por refuerzo y dos estrategias sin aprendizaje en el mismo entorno.

- Random Search y Greedy, que permiten comparar la búsqueda al azar y el beneficio inmediato.
- Q-learning tabular, la línea base, adaptada de Quelopana y Navarra (2021).
- Dyna-Q y Prioritized Sweeping, que reutilizan la experiencia con actualizaciones simuladas.
- DQN y Double DQN, que estiman Q con una red neuronal.

Un optimizador exacto (MILP) calcula el plan óptimo de cada caso, que sirve como referencia.

## Contenido

- [Instalación](#instalación)
- [Uso rápido](#uso-rápido)
- [Datos](#datos)
- [Configuración](#configuración)
- [Modelos](#modelos)
- [Resultados de una ejecución](#resultados-de-una-ejecución)
- [Resultados del proyecto](#resultados-del-proyecto)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Cómo añadir un modelo](#cómo-añadir-un-modelo)
- [Documentación adicional](#documentación-adicional)

## Instalación

```bash
conda env create -f environment.yml
conda activate openpit
python -m unittest discover -s tests
```

Requiere Python 3.12. Las dependencias están en `environment.yml` (PyYAML, scikit-learn,
SciPy, y pandas y openpyxl para convertir los Excel). GitHub Actions ejecuta las pruebas en
cada push y pull request.

## Uso rápido

Los comandos se ejecutan desde la raíz del repositorio y leen la configuración de
`configs/config.yml`.

```bash
# 1. Convertir el Excel del cliente a los CSV estándar (ver Datos)
python -m tools.prepare_blocks data/raw/Bloques495_2p.xlsx --surface z-max --sheet "495 Bloques" \
    --map ID=id X=x Y=y Z=z Valor=value
python -m tools.extract_solution data/raw/Bloques495_2p.xlsx

# 2. Calcular el plan óptimo
python main.py milp --config configs/config.yml

# 3. Entrenar y comparar los modelos de la lista experiments
python main.py experiments --config configs/config.yml

# 4. Verificar un plan y recalcular su VAN (sin --plan evalúa la solución del YAML)
python main.py evaluate-plan --config configs/config.yml --plan RUTA.csv
```

Para entrenar un solo modelo, el indicado en `train`, usa
`python main.py train --config configs/config.yml`.

## Datos

El pipeline lee dos archivos CSV.

| Archivo | Columnas | Contenido |
|---|---|---|
| `data/processed/data.csv` | `id,x,y,z,value[,tonnes]` | Bloques de la mina. La superficie es el Z mayor. |
| `data/processed/solution.csv` | `order,id,period` | Plan de referencia, opcional. `order` puede ir vacío. |

Los datos del cliente no se versionan. El Excel se copia en `data/raw/` y se convierte con
las herramientas de `tools/`:

- `prepare_blocks` convierte la tabla de bloques. Para el caso de 105 bloques se usa la hoja
  `"105 Bloques"`.
- `extract_solution` lee la solución pintada en la hoja `Resultado`. El Período 1 del Excel
  queda como `period` 0.

Ambas guardan un `.meta.json` con la huella SHA-256 del archivo de origen y del resultado.
Las opciones de cada herramienta se ven con `--help`, y hay ejemplos en
`data/processed/*.example.csv`.

## Configuración

Cada ejecución usa dos niveles de YAML.

- `configs/config.yml` define la tarea y es común a todos los modelos: datos, problema,
  entorno, semillas y modelos a correr.
- `configs/<modelo>.yml` define los parámetros de cada método. Cada hiperparámetro está comentado
  en el mismo archivo.

Una clave desconocida en cualquiera de los dos detiene la ejecución antes de entrenar.

| Clave de `config.yml` | Uso |
|---|---|
| `data`, `solution` | Rutas de los CSV. `solution: null` si no hay referencia. |
| `seeds` | Semillas de evaluación, de 0 a 9 por defecto. |
| `problem` | `periods`, `discount_rate`, `capacity` (`null` = sin límite) y `capacity_unit`. |
| `environment` | `max_steps` (corte de seguridad por episodio) y `horizon` (`external` o `finite`). |
| `train`, `experiments` | Modelo del modo `train` y lista de modelos del modo `experiments`. |

Los valores de `problem` se escriben a mano según el caso. Para el caso de 495 bloques con dos
períodos son 2 períodos, 108 bloques por período y descuento de 0,08.

Estas son las opciones de los modelos que más cambian el resultado.

| Clave | Modelos | Valores |
|---|---|---|
| `action_space` | Modelos de RL | `cone`, elegir cualquier cono (usado en la comparación), o `cursor`, recorrido de seis direcciones del artículo original. |
| `cone_tie_break` | Tabulares | `economic`, entre acciones empatadas prueba el cono de mayor valor, o `random`. |
| `initial_q` | Tabulares | `zero` o `shared_waste` (potencial de estéril repartido). |
| `feature_set` | Redes | `base` (10 atributos) o `economic` (17 atributos). |

Random Search y Greedy requieren `cone`. La carpeta `configs/cone/` conserva la comparación
de los cinco modelos de RL con 17 atributos para las redes.

## Modelos

| Clave | Modelo |
|---|---|
| `random_search` | Sortea acciones legales, incluidos avance y STOP, y conserva el mejor prefijo o el plan vacío. |
| `greedy` | Elige el cono pendiente de mayor valor neto positivo. Puede avanzar para recuperar capacidad o detenerse. |
| `q_learning` | Q-learning tabular, línea base. Una actualización por paso real. |
| `dyna_q` | Q-learning más un modelo de las transiciones vividas, con `planning_steps` actualizaciones simuladas por paso. |
| `prioritized_sweeping` | Como Dyna-Q, pero actualiza primero los pares con mayor error, mediante una cola de prioridad. |
| `dqn` | Red neuronal pequeña que estima Q a partir de atributos de cada cono, con memoria de repetición y red objetivo. |
| `double_dqn` | Variante de DQN en que la red en línea elige la acción siguiente y la red objetivo la valora. |

Los siete métodos usan acciones de cono. Los cinco modelos de RL y Random Search usan
20.000 transiciones por semilla y 20 recorridos por regla de evaluación. Greedy es
determinista y en `experiments` solo usa la primera semilla. Para ejecutar solo las
estrategias simples, configura `experiments: [random_search, greedy]` en el YAML común.

## Resultados de una ejecución

Cada ejecución crea en `artifacts/` una carpeta con la fecha y la hora.

```
artifacts/experiments/<fecha>_experiments/
├── config.yml          # copia del YAML usado
├── summary.csv         # una fila por modelo
├── summary.json
└── <modelo>/
    ├── <modelo>.yml    # copia del YAML del modelo
    ├── report.json     # resultados, versión del código y huella de los datos
    └── seed-<n>/       # planes, traza y curva de aprendizaje cuando corresponde
```

Estas son las columnas más útiles de `summary.csv`.

| Columna | Significado |
|---|---|
| `score_mean`, `ci95_low`, `ci95_high` | VAN medio del plan entregado (mejor plan observado) y su IC 95 %. |
| `gap_percent_mean` | Brecha media respecto de la solución de referencia. |
| `policy_final_mean` | VAN de la ejecución directa de las estrategias simples o de la política ordinaria de RL. |
| `stop_policy_mean` | VAN medio de la política aprendida, evaluada con prioridad de STOP. |
| `stop_policy_empty_rate` | Fracción de recorridos de la política que terminan con el plan vacío. |
| `fit_seconds_mean` | Segundos de búsqueda o entrenamiento por semilla, incluidas las evaluaciones. |

Los modos `milp`, `train` y `evaluate-plan` crean carpetas equivalentes en `artifacts/milp/`,
`artifacts/train/` y `artifacts/evaluate-plan/`. Si un modelo falla, su error queda en
`summary.json` y la ejecución sigue con el siguiente.

## Resultados del proyecto

Caso de 495 bloques con dos períodos, capacidad de 108 bloques y descuento del 8 %, con 10
semillas por método salvo Greedy, que usa una. El óptimo certificado por el MILP es 705.436,52 y coincide con la
solución del cliente.

| Método | Plan entregado | Brecha de entrega | VAN directo | Ajuste por semilla |
|---|---:|---:|---:|---:|
| Random Search | 0 | 100 % | −13.240.785 | 4,394 s |
| Greedy | 0 | 100 % | 0 | 0,006 s |
| Q-learning | 666.497 | 5,52 % | 46.782 | 11,1 s |
| Dyna-Q | 666.319 | 5,55 % | 661.408 | 27,1 s |
| Prioritized Sweeping | 664.303 | 5,83 % | 664.303 | 20,7 s |
| DQN | 623.373 | 11,63 % | −5.773.557 | 20,2 s |
| Double DQN | 634.610 | 10,04 % | −5.089.675 | 24,4 s |

El VAN directo usa la política con prioridad de STOP en RL y la regla sin selección
posterior en las estrategias simples. La [comparación de los siete métodos](docs/comparacion-estrategias.md)
incluye los tres escenarios, las brechas y los tiempos de cómputo.

En 105 bloques y 495 sin límite de capacidad, los cinco modelos de RL entregan
el óptimo en todas las semillas. Los resultados por semilla quedan en el `report.json` de cada
modelo al ejecutar `experiments` (ver [cómo leer los resultados](docs/referencia.md#cómo-leer-los-resultados)).

## Estructura del repositorio

```
.
├── main.py           # Punto de entrada: train, experiments, milp y evaluate-plan
├── configs/          # YAML común, YAML por modelo y su lectura
├── data/             # raw/ (Excel del cliente, no versionado) y processed/ (CSV estándar)
├── tools/            # Conversión de Excel a CSV estándar
├── src/
│   ├── data/         # Lectura de bloques y planes, precedencias e instancia del problema
│   ├── envs/         # Entorno de la mina, con acciones de cursor o de conos
│   ├── models/       # Los siete métodos, su base común y el registro de modelos
│   ├── training/     # Recompensa y potencial de estéril repartido
│   ├── evaluation/   # Verificador de planes, MILP, reportes y gráficos
│   └── runner.py     # Entrenamiento por semilla, común a todos los modelos
├── tests/            # Pruebas automatizadas (unittest)
├── docs/             # Documentación técnica
└── artifacts/        # Resultados locales, no versionados
```

## Cómo añadir un modelo

Se necesitan dos archivos y no hay que modificar nada más.

1. `src/models/<clave>.py`, con la dataclass de hiperparámetros y el estimador registrado con
   `@register("<clave>", params=...)`. Un modelo tabular puede heredar de `TabularQ` y
   redefinir solo `observe`.
2. `configs/<clave>.yml`, con sus `params`.

Después basta con nombrarlo en `train` o en `experiments`. La prueba
`tests/test_estimator_contract.py` lo revisa automáticamente: interfaz común, planes factibles
y reproducibilidad por semilla. El ejemplo completo está en la
[referencia técnica](docs/referencia.md#cómo-añadir-un-modelo).

## Documentación adicional

La [referencia técnica](docs/referencia.md) detalla todos los parámetros, el desempate
económico, los atributos de las redes, los campos de cada reporte y la estructura del código.

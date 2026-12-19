# Referencia técnica del pipeline

Este documento detalla los modelos, la configuración y los archivos que produce el pipeline.
Para instalar el entorno y ejecutar los comandos, consulta el [README](../README.md).

## Contenido

1. [Modelos](#modelos)
2. [Configuración](#configuración)
3. [Espacio de acciones](#espacio-de-acciones)
4. [Información económica que reciben los modelos](#información-económica-que-reciben-los-modelos)
5. [Datos y óptimo exacto](#datos-y-óptimo-exacto)
6. [Modo experiments](#modo-experiments)
7. [Archivos de salida](#archivos-de-salida)
8. [Cómo leer los resultados](#cómo-leer-los-resultados)
9. [Cómo añadir un modelo](#cómo-añadir-un-modelo)
10. [Pruebas](#pruebas)
11. [Estructura detallada](#estructura-detallada)

## Modelos

Cada modelo tiene una clave, que es también el nombre de su archivo de código y de su YAML.

| Clave | Archivo | Qué hace |
|---|---|---|
| `random_search` | `src/models/random_search.py` | Búsqueda uniforme entre acciones legales con conservación del mejor prefijo. Es independiente del ajuste de hiperparámetros. |
| `greedy` | `src/models/greedy.py` | Selecciona la extracción de mayor ganancia inmediata positiva. Desempata en el orden del entorno. |
| `q_learning` | `src/models/q_learning.py` | Q-learning tabular, la línea base. Hace una actualización de Q por cada paso real. |
| `dyna_q` | `src/models/dyna_q.py` | Q-learning con un modelo de las transiciones ya vividas. Tras cada paso real hace `planning_steps` actualizaciones simuladas con pares sorteados al azar. |
| `prioritized_sweeping` | `src/models/prioritized_sweeping.py` | Como Dyna-Q, pero actualiza primero los pares con mayor error TD (sobre `theta`) y propaga el cambio hacia los estados anteriores. |
| `dqn` | `src/models/dqn.py` | Reemplaza la tabla por una red neuronal pequeña que recibe atributos del cono de cada acción, así que puede generalizar entre bloques. Usa memoria de repetición y red objetivo. |
| `double_dqn` | `src/models/double_dqn.py` | Como DQN, pero la red online elige la acción siguiente y la red objetivo la valora. |

El presupuesto de entrenamiento se mide en transiciones reales en los cinco modelos de RL. Los
contadores de cada uno se describen en [Presupuesto y contadores](#presupuesto-y-contadores).

## Configuración

Cada ejecución se define con dos tipos de YAML:

- el **YAML común**, que recibe `--config` (por defecto `configs/config.yml`), define la tarea: datos, problema, entorno, semillas y qué modelos correr;
- el **YAML de cada modelo**, `configs/<clave>.yml` junto al común, define cómo aprende ese modelo.

Una clave desconocida en cualquiera de los dos es un error.

### YAML común (`configs/config.yml`)

| Sección | Parámetros |
|---|---|
| raíz | `data` (CSV de bloques), `solution` (plan de referencia; `null` si no hay), `output` (carpeta de resultados), `seeds`, `name` (opcional; se agrega al nombre de cada carpeta de resultados) |
| `problem` | `periods`, `discount_rate`, `capacity` (`null` es sin límite), `capacity_unit` (`blocks` o `tonnes`) |
| `environment` | `max_steps` (corte de seguridad por episodio), `horizon` (`external` o `finite`) |
| `train` | el modelo que entrena el modo `train` (una clave) |
| `experiments` | la lista de modelos del modo `experiments`; todos usan las mismas `seeds` |
| `tuning` | búsqueda aleatoria de hiperparámetros, todavía no implementada: `n_iter` (configuraciones sorteadas), `search_seed` (semilla del sorteo) y `seeds` (semillas de entrenamiento, distintas de las de evaluación) |

Las rutas son relativas al repositorio. La configuración incluida usa las semillas 0 a 9,
capacidad de 108 bloques por período y descuento del 8 %.

### YAML de Q-learning (`configs/q_learning.yml`)

| Sección | Parámetros |
|---|---|
| `params` | `state` (`physical` o `position`), `alpha`, `gamma`, `epsilon`, `epsilon_schedule` (`linear` o `constant`), `transitions` (presupuesto por semilla), `policy_rollouts` (planes que se construyen con la política aprendida), `initial_q` (`zero` o `shared_waste`), `action_space` (`cursor` o `cone`; `cone` exige `state: physical`), `cone_tie_break` (`economic` o `random`) |
| `tuning.distributions` | distribución de cada parámetro que se quiera ajustar: `uniform` o `loguniform` (con `low` y `high`), `randint` (enteros `low` y `high`, ambos incluidos) o `choice` (con `values`). Un parámetro entero solo acepta `randint` o `choice`. Los parámetros que no aparecen quedan fijos, y `transitions` y `policy_rollouts` nunca se ajustan. |

### YAML de los demás modelos

- **Dyna-Q y Prioritized Sweeping.** Usan los mismos `params` que Q-learning, con `state: physical` obligatorio, más `planning_steps` (actualizaciones simuladas por paso real; con 0 son exactamente Q-learning). Prioritized Sweeping agrega `theta`, la prioridad mínima para entrar a la cola, en unidades de VAN.
- **DQN y Double DQN.** Comparten con los tabulares `gamma`, `epsilon`, `epsilon_schedule`, `transitions` y `policy_rollouts`, y usan `action_space` (`cone` por defecto, o `cursor`) y `feature_set` (`base` o `economic`). Además tienen parámetros de la red y del entrenamiento:
  - red: `hidden_units`, `hidden_layers`, `learning_rate`;
  - entrenamiento: `batch_size`, `replay_size`, `warmup` (transiciones al azar antes de entrenar), `train_every` y `target_update` (transiciones entre copias de la red objetivo).

Los hiperparámetros de cada modelo, con su justificación, están comentados en su YAML.

### Configuración de la comparación

La comparación entre modelos de RL usa acciones de cono, horizonte externo, 20.000 transiciones por
semilla y ε constante de 0,3. Para medir el efecto de una variante, copia la carpeta de
configuración y cambia un solo parámetro, por ejemplo `initial_q: shared_waste` en los
tabulares o `epsilon_schedule: linear` en todos. Mantén iguales las semillas, los datos, el
presupuesto y el resto de los parámetros.

- Para comparar las [estrategias sin aprendizaje](comparacion-estrategias.md), usa `experiments: [random_search, greedy]`. Random Search consume 20.000 transiciones por semilla. Greedy ejecuta una trayectoria determinista con la primera semilla.
- Para comparar solo las redes, usa `experiments: [dqn, double_dqn]`.
- Para repetir el piloto de tres semillas, usa `seeds: [0, 1, 2]` en una copia de la configuración.
- La carpeta `configs/cone/` incluye solo los cinco modelos de RL, con las redes en `feature_set: economic` (17 atributos). Se ejecuta con `python main.py experiments --config configs/cone/config.yml`.

### Detalle de Double DQN

Para calcular el valor futuro, la red online elige la mejor acción siguiente y la red objetivo
la valora. Si esa mejor acción vale cero o menos según la red online, se toma STOP, que vale
cero. Si la red online elige extraer, se usa la valoración de la red objetivo aunque sea
negativa. Los pasos con STOP cuentan para el calendario de entrenamiento y de copia de la red
objetivo. La red objetivo se crea en la primera actualización y después se copia cada
`target_update` transiciones.

## Espacio de acciones

El parámetro `action_space` del YAML de cada modelo define cómo recorre la mina.

| Valor | Cómo se mueve el agente |
|---|---|
| `cursor` | Camina con un cursor de seis direcciones desde un bloque inicial, como en Quelopana y Navarra (2021). Cada paso extrae el cono pendiente del bloque al que llega. En el primer paso puede detenerse sin extraer nada. Es el valor por defecto de los constructores tabulares. |
| `cone` | Elige libremente qué extraer. Cada acción extrae el cono completo de cualquier bloque cuyo cono pendiente quepa en la capacidad, sin cursor ni bloque inicial. Es el valor de los siete YAML de la comparación principal y la única opción para Random Search y Greedy. |

Con `cone`, los tabulares exploran con las mismas acciones que DQN, y eso permite
compararlos. Las transiciones solo son comparables entre modelos con el mismo `action_space`,
por eso el modo `experiments` rechaza, antes de entrenar, una lista que mezcle `cursor` y
`cone`. DQN con `cursor` describe cada movimiento con el cono del bloque al que llega.

## Información económica que reciben los modelos

### Desempate económico en los tabulares

Toda acción que el agente no ha probado vale Q = 0, así que los empates en el mayor valor son
muy frecuentes. Con `action_space: cone`, Q-learning, Dyna-Q y Prioritized Sweeping resuelven
esos empates con `cone_tie_break: economic`, que es el valor por defecto. Para repetir la
línea base anterior, con empates al azar, usa `cone_tie_break: random`.

La regla funciona así:

1. Al explotar, el agente considera solo las acciones factibles con la Q máxima.
2. Se sortea entre ellas con la misma probabilidad de siempre de detenerse o avanzar de período. Si el sorteo cae en una extracción, gana el cono de mayor valor neto entre las extracciones empatadas.
3. El valor neto de un cono es la suma del valor en el CSV de sus bloques pendientes, incluidos los predecesores necesarios. Un bloque ya extraído aporta cero. Si varios conos empatan en valor neto, se sortea entre ellos.

Al evaluar la política con prioridad de STOP, si STOP está entre las acciones empatadas, el
agente se detiene. La exploración con ε sigue siendo uniforme, y la regla no cambia la
recompensa, la actualización de Q, el modo `cursor` ni las redes.

En los casos del proyecto, la recompensa también sale del valor de los bloques en el CSV, así
que el desempate le entrega a la política información económica antes de aprenderla.

En las redes, STOP gana cuando ninguna acción tiene Q positiva. En las ejecuciones registradas,
la política de las redes dio lo mismo con y sin prioridad de STOP.

### Atributos de DQN y Double DQN

Con `feature_set: base`, el valor por defecto, cada acción se describe con las diez entradas
originales. Con `feature_set: economic` (carpeta `configs/cone/`), las dos redes reciben
además estas siete entradas:

| Columna | Qué informa sobre la acción |
|---|---|
| 10 | Costo del estéril extraído que está en el cono de al menos un bloque de valor positivo alcanzable. Cada bloque se cuenta una vez. |
| 11 | Costo del estéril extraído fuera de esos conos. Vale cero si la acción no extrae nada. |
| 12 | Valor del mineral que queda directamente accesible al retirar sus últimos predecesores, sin contar lo ya extraído ni lo que ya era accesible. |
| 13 | Fracción de capacidad libre tras la acción. Avanzar de período la restablece. |
| 14 | Capacidad adicional que exigiría extraer todo el mineral pendiente con sus predecesores, en unidades de capacidad por período. |
| 15 | Valor del mineral accesible que cabe, bloque por bloque, en la capacidad restante del período. |
| 16 | Pérdida estimada por postergar el mineral accesible que antes cabía y ahora queda desplazado. En el último período se pierde todo su valor. |

Detalles de cálculo:

- Las entradas monetarias se descuentan y se normalizan por el valor positivo alcanzable.
- Las columnas 13 y 14 valen cero si no hay límite de capacidad.
- La columna 14 considera la unión de los conos pendientes. Las columnas 15 y 16 evalúan cada oportunidad por separado, sin garantizar que todas quepan juntas.
- Al avanzar de período, la columna 16 estima el costo de postergar un período las oportunidades actuales.
- En modo `cursor`, la accesibilidad se refiere a las precedencias físicas, sin importar la distancia que tenga que recorrer el cursor.

Estos atributos usan solo el estado y los datos de la mina, y no cambian las acciones legales,
las recompensas ni la selección del mejor plan. Los pesos guardados de una red solo sirven con
el mismo `feature_set` con que se entrenó.

### Potencial de estéril repartido

El potencial (`src/training/potential.py`) estima el valor que queda por ganar. Cada bloque de
mineral paga el estéril de su cono, pero un bloque de estéril que está en los conos de varios
minerales se reparte en partes iguales entre ellos. El potencial es la suma de lo que le queda
positivo a cada mineral que sigue en el suelo.

- Los tabulares pueden usarlo como valor inicial de Q con `initial_q: shared_waste`, lo que equivale a *reward shaping* por potencial (Wiewiora, 2003).
- DQN lo usa como uno de sus atributos.

## Datos y óptimo exacto

### Planilla de solución del cliente

`tools.extract_solution` lee la solución pintada en la hoja `Resultado` del Excel, sea cual sea
el tamaño de la grilla, y asigna a cada bloque el período de su color según la leyenda. El
Período 1 del Excel queda como `period` 0.

La herramienta no fija las condiciones del problema. Los valores de `periods`, `capacity` y
`discount_rate` se escriben a mano en `configs/config.yml`. Como ayuda, el archivo
`solution.meta.json` guarda los bloques por período y los valores que el Excel informa junto a
la solución (valor máximo y capacidad), para compararlos con `evaluate-plan`.

Hay ejemplos versionados en `data/processed/*.example.csv`.

### Solución de referencia

La solución de VAN 705.437 citada en el informe es la del cliente. El reporte recalcula su VAN
y verifica que el plan sea factible.

### Óptimo exacto (modo `milp`)

Para certificar el óptimo de forma independiente, ejecuta
`python main.py milp --config configs/config.yml`.

- El modelo binario decide en qué período se extrae cada bloque, como máximo una vez.
- Impone precedencias acumuladas, capacidad y alcanzabilidad, con descuento desde el período cero.
- Resuelve el problema minero puro, sin las restricciones de movimiento del cursor ni el límite de pasos del agente.
- La solución del cliente se compara después de resolver.

El certificado queda en `artifacts/milp/` e incluye la cota superior, la brecha y el VAN
verificado de `plan.csv`. En el caso de 495 bloques con dos períodos se obtuvo 705.436,518519,
con brecha cero.

## Modo experiments

El modo `experiments` entrena todos los modelos de la lista en las mismas condiciones.

1. Lee y valida el YAML de todos los modelos. Un error en cualquiera aborta la ejecución antes de entrenar.
2. Entrena los modelos en orden. Cada uno escribe su `report.json` apenas termina.
3. Si un modelo falla, su error (tipo, mensaje y traceback) queda en `summary.json` y en su `report.json`, y la ejecución sigue con el siguiente.
4. Al final escribe `summary.csv`, con una fila por modelo.

Un modelo **determinista** (atributo de clase `deterministic = True`) no depende de la semilla,
así que se ejecuta solo con la primera. Su resumen tiene n = 1, sin desviación estándar ni
intervalo de confianza.

## Archivos de salida

### Carpetas

Cada ejecución crea una carpeta con la fecha y hora local. Si el nombre ya existe, se agrega
`_2`, `_3`, etc., y si el YAML tiene `name`, va al final.

```
<output>/train/<AAAA-MM-DD_HH-MM>_train_<modelo>[_name]/
    config.yml, <modelo>.yml, report.json, seed-N/
<output>/experiments/<AAAA-MM-DD_HH-MM>_experiments[_name]/
    config.yml, summary.csv, summary.json, <modelo>/{<modelo>.yml, report.json, seed-N/}
<output>/evaluate-plan/<AAAA-MM-DD_HH-MM>_evaluate-plan[_name]/
    config.yml, report.json, plan.csv
```

`config.yml` y `<modelo>.yml` son copias exactas de los YAML usados.

### `report.json` (uno por modelo)

| Parte | Contenido |
|---|---|
| Procedencia | Configuración común, modelo y sus hiperparámetros (`model`), versión del código, huella de los datos y versiones de las librerías instaladas (`runtime.dependencies`) |
| `seeds[]` | Una entrada por semilla con `score` (VAN del plan entregado), `blocks`, `seconds`, `artifacts`, `cost` (contadores gastados) y `diagnostics` (datos propios del modelo) |
| `summary` | Media, desviación estándar e intervalo de confianza al 95 % del VAN (t de Student; nulos con una semilla), costo hasta el mejor plan, métricas de la política y tiempos |
| Referencia | Comparación con la solución de referencia; ver [Comparación con la referencia](#comparación-con-la-referencia) |
| Detalle por período | `delivered.periods` desglosa el plan entregado; `diagnostics.policy.best_periods` y `diagnostics.stop_policy.best_periods` desglosan el mejor recorrido final de la política, sin y con prioridad de STOP. Cuentan como mineral los bloques de valor positivo y como estéril los de valor cero o negativo. |

### Archivos de cada semilla (`seed-<n>/`)

Random Search y Greedy guardan `best_observed.csv`, `policy_best.csv` y `training.json`
con los contadores de búsqueda, la traza y los recorridos directos. Sus campos de
checkpoints y de evaluación adicional con STOP quedan vacíos. La tabla completa
corresponde a los cinco modelos de RL.

| Archivo | Contenido |
|---|---|
| `best_observed.csv` | El mejor plan visto durante el entrenamiento, que es el plan entregado |
| `policy_best.csv` | El mejor recorrido de la última evaluación de la política, sin prioridad de STOP |
| `stop_policy_best.csv` | Lo mismo, con prioridad de STOP |
| `training.json` | Historial de episodios, mejoras (`trace`) y evaluaciones de la política (`policy_evaluations`), con cada recorrido completo: plan, VAN, factibilidad y motivo de término. Un plan vacío tiene `plan.extractions` vacía. |
| `training.svg` | Gráfico del VAN de cada episodio, del mejor plan observado (que parte en cero e incluye las mejoras dentro de un episodio) y del VAN medio de la política según las transiciones |
| `q-table.json` | La tabla Q, solo en los modelos tabulares |
| `checkpoint.json` | Los pesos de la evaluación con mayor VAN medio sin prioridad de STOP |
| `checkpoint_stop.json` | Los pesos de la evaluación con mayor VAN medio con prioridad de STOP |

Sobre los checkpoints:

- El campo `stop_on_tie` indica qué regla aplicar al usar los pesos. Si dos evaluaciones empatan, se conserva la primera.
- En las redes se guardan las matrices y sesgos de cada capa (ReLU en las capas ocultas y salida lineal). Las listas vacías representan una Q inicial de cero.
- En los tabulares se guarda la tabla con su inicialización.
- El archivo permite recuperar la política, pero no incluye el optimizador ni la memoria de repetición.

### Evaluaciones de la política durante el entrenamiento

Durante el entrenamiento, un monitor prueba la política aprendida cinco veces, al 20, 40, 60,
80 y 100 % del presupuesto. Con 20.000 transiciones, eso es en las transiciones 4.000, 8.000,
12.000, 16.000 y 20.000. Si el presupuesto es tan chico que un porcentaje no da un número
entero, se redondea hacia abajo, y si dos porcentajes caen en la misma transición se evalúa
una sola vez.

- Cada prueba usa una copia aparte del entorno, así que evaluar no altera el entrenamiento.
- Los sorteos de los empates están fijos por semilla y por recorrido. El recorrido 3 de la semilla 5 sortea igual en todas las evaluaciones, así que si la política mejora es porque aprendió y no por suerte.
- Los pasos de estas pruebas no se descuentan del presupuesto de entrenamiento, pero su tiempo sí queda incluido en el tiempo medido.

Cada evaluación agrega una fila a `policy_evaluations` en `training.json`:

| Campo | Qué mide |
|---|---|
| `transitions` | Transición de entrenamiento en que se hizo la evaluación |
| `npv_mean`, `npv_min`, `npv_max` | VAN medio, mínimo y máximo de los recorridos de la política |
| `negative_rollouts` | Cuántos recorridos terminaron con pérdidas |
| `policy`, `stop_policy` | Resumen completo de los recorridos sin y con prioridad de STOP |
| `q_mean` | Valor Q promedio de las actualizaciones desde la evaluación anterior, en unidades de VAN |
| `td_mae` | Error TD absoluto medio de esas actualizaciones, en unidades de VAN. Mide cuánto se corrigieron los valores Q; si baja, el modelo se está estabilizando. |
| `loss` | Solo en las redes: la última pérdida de entrenamiento, en escala normalizada (no en VAN) |

## Cómo leer los resultados

### Métricas de `summary.csv`

En el modo `experiments`, `summary.csv` tiene una fila por modelo. Los valores son promedios
entre semillas.

**El plan entregado**

| Campo | Qué mide |
|---|---|
| `score_mean`, `score_std` | VAN medio del plan entregado y su desviación estándar |
| `ci95_low`, `ci95_high` | Intervalo de confianza al 95 % del VAN medio entregado |
| `gap_percent_mean` | Brecha media frente a la referencia, en porcentaje |
| `best_observed_mean` | VAN medio del mejor plan visto durante el entrenamiento. Siempre coincide con `score_mean`, porque el plan entregado es justamente el mejor plan visto. |

**La política aprendida**

| Campo | Qué mide |
|---|---|
| `stop_policy_mean` | VAN medio de la política final con prioridad de STOP. Para las estrategias sin aprendizaje se compara con `policy_final_mean`. |
| `policy_final_mean` | VAN medio de la política final sin prioridad de STOP. Se promedia tal cual, aunque sea negativo: a diferencia del plan entregado, que nunca baja de cero porque el plan vacío siempre está disponible, la política sí puede perder dinero. |
| `policy_empty_rate`, `stop_policy_empty_rate` | Fracción de recorridos que terminaron en el plan vacío, sin y con prioridad de STOP |
| `policy_checkpoint_mean`, `stop_policy_checkpoint_mean` | Promedio, entre semillas, de la mejor de las cinco evaluaciones del monitor, sin y con prioridad de STOP. Salen optimistas por sesgo de selección, porque eligen la mejor evaluación con los mismos datos con que la miden. No sirven para comparar modelos. |

**Diagnóstico de los tabulares**

| Campo | Qué mide |
|---|---|
| `single_visit_pair_rate` | Fracción de pares de estado y acción visitados una sola vez. Si es alta, la tabla casi nunca reutiliza lo aprendido. |
| `repeat_transition_rate` | Fracción de transiciones que repiten un par de estado y acción ya visitado |
| `first_profitable_prefix_seeds`, `first_profitable_prefix_transition_mean` | En cuántas semillas apareció un plan parcial rentable que mejoró el mejor plan visto, y en qué transición en promedio |
| `first_profitable_episode_seeds`, `first_profitable_episode_transition_mean` | En cuántas semillas un episodio completo terminó con VAN positivo, y en qué transición en promedio |

**Referencia, costo y tiempo**

| Campo | Qué mide |
|---|---|
| `reached_reference` | Semillas cuyo plan entregado iguala la referencia, como `alcanzadas/total` |
| `cost_unit` | Unidad en que se mide el presupuesto |
| `cost_to_reference_mean`, `cost_to_reference_std` | Costo hasta alcanzar la referencia, solo entre las semillas que la alcanzaron |
| `cost_to_best_mean`, `cost_to_best_std` | Costo hasta encontrar el plan entregado |
| `cost_spent_mean` | Presupuesto gastado |
| `fit_seconds_*`, `stop_rollout_seconds_mean`, `seconds` | Tiempos; ver [Tiempo de cómputo](#tiempo-de-cómputo) |
| `params`, `status`, `error` | Hiperparámetros, estado de la ejecución y error si lo hubo |

### Presupuesto y contadores

El campo `cost` de cada semilla, en `report.json`, guarda todos los contadores gastados y sus
valores en el momento en que el modelo encontró el plan entregado. `unit` indica cuál de ellos
es el presupuesto.

| Contador | Qué cuenta | Modelos |
|---|---|---|
| `transitions` | Pasos reales del agente en el entorno. Es la unidad de costo de los siete métodos. | Todos |
| `simulator_calls` | Llamadas a la función que avanza el entorno. Consultar qué acciones están disponibles no cuenta. | Todos |
| `updates` | Actualizaciones de la tabla Q o de la red | Todos |
| `planning_updates` | Actualizaciones simuladas con el modelo de transiciones | Dyna-Q y Prioritized Sweeping |
| `queue_pushes` | Pares agregados a la cola de prioridades | Prioritized Sweeping |

### Comparación con la referencia

La solución de referencia (`reference.kind: provided_plan`) se evalúa después de entrenar y
guardar todas las semillas.

| Campo | Qué indica |
|---|---|
| `matches_reference` | Si el plan entregado iguala el VAN de la referencia |
| `gap_percent` | Brecha frente a la referencia, 100 × (referencia − VAN) / \|referencia\| |
| `cost_to_reference` | Contadores en el momento en que alcanzó la referencia; nulo si nunca la alcanzó |
| `policy_matches` | Cuántos recorridos de la política igualan el VAN de la referencia |
| `policy_rollouts` | Total de recorridos de la política |
| `policy_always_matches` | 1 si todos los recorridos de la semilla igualan la referencia, 0 si no |

En el resumen, `cost_to_reference_mean` y `cost_to_reference_std` promedian solo las semillas
que alcanzaron la referencia (`reached_reference`). Los valores de cada semilla están en
`cost_to_reference_by_seed`.

### Tiempo de cómputo

Los tiempos se miden en segundos transcurridos, con un reloj monotónico. Están en
`report.json → summary`, y en `experiments` también en `summary.csv` y `summary.json`. La
consola muestra el tiempo por plan en milisegundos.

| Campo | Qué mide |
|---|---|
| `fit_seconds_mean` | Tiempo medio de entrenamiento (`fit`) por semilla, incluidas las evaluaciones del monitor |
| `fit_seconds_std` | Desviación estándar entre semillas; vacía con una sola semilla |
| `fit_seconds_total` | Suma del tiempo de entrenamiento de todas las semillas |
| `policy_rollout_seconds_mean` | Tiempo medio por recorrido directo de Random Search o Greedy, incluida la validación. |
| `stop_rollout_seconds_mean` | Tiempo medio por plan completo con prioridad de STOP en la última evaluación, promediado entre semillas |
| `seconds` (en `summary.csv`) | Tiempo de la ejecución completa del modelo, incluida la escritura de sus archivos |

El tiempo por plan incluye la simulación y la validación, también para planes vacíos, y ya está
contado dentro del tiempo de entrenamiento. Conviene leerlo junto con `stop_policy_mean` y
`stop_policy_empty_rate`, porque una política que se detiene de inmediato construye planes más
rápido. Para comparar tiempos, usa el mismo equipo, con carga similar y los mismos
presupuestos.

En `report.json`, `seeds[].seconds` mide el entrenamiento de cada semilla y
`seeds[].diagnostics.stop_policy.seconds_per_rollout` sus segundos por plan.

## Cómo añadir un modelo

Basta con dos archivos y no hay que modificar nada más. En `config.yml` solo se nombra el
modelo en `train` o en `experiments`.

1. `src/models/<clave>.py`, con la dataclass de hiperparámetros (sus reglas van en `__post_init__`) y el estimador registrado con `@register`:

   ```python
   @dataclass(frozen=True)
   class MiModeloParams:
       width: int = 10
       FIXED: ClassVar[tuple] = ("max_calls",)    # opcional: campos que el tuning no ajusta
       SMOKE: ClassVar[dict] = {"width": 2}       # valores baratos para el test de contrato

   @register("mi_modelo", params=MiModeloParams)
   class MiModelo(MineEstimator):
       cost_unit = "simulator_calls"   # contador en que se mide el presupuesto (por defecto, transitions)
       deterministic = True            # opcional: no depende de la semilla
       def __init__(self, width=10, random_state=0): ...   # mismos nombres y valores por defecto que Params
       def fit(self, instance): ...    # guarda instance_, counters_ y trace_ (ver src/models/base.py)
       def predict(self, instance): ...
       def diagnostics(self): ...
   ```

   La clave, el nombre del módulo y el del YAML deben coincidir. Un modelo tabular puede heredar de `TabularQ` (`src/models/tabular.py`) y redefinir solo `observe`.
2. `configs/<clave>.yml`, con sus `params` y, si se quiere, `tuning.distributions`.

La prueba `tests/test_estimator_contract.py` descubre el modelo por su archivo y revisa que:

- sus parámetros coincidan con la dataclass y se pueda clonar;
- `fit`, `predict` y `score` entreguen planes factibles en dos instancias, una de ellas con dos períodos, capacidad y horizonte externo;
- `counters_` y `trace_` sean válidos;
- sea reproducible por semilla;
- su YAML de `configs/` se pueda leer.

## Pruebas

```bash
python -m unittest discover -s tests -v
```

- `tests/test_golden_q_learning.py` compara Q-learning con huellas guardadas en `tests/golden/q_learning.json`, para asegurar que los resultados por semilla no cambien. Las huellas dependen de la versión de Python, así que esta prueba solo corre con Python 3.12, la del proyecto, y se omite en otras versiones.
- Hay una mina de 6 bloques cuyo óptimo se obtiene por enumeración exhaustiva. En 10 semillas, el mejor plan observado debe alcanzarlo en todas las combinaciones de estado y horizonte, y la política también, con `state: physical`.

## Estructura detallada

```
.
├── main.py                    # Punto de entrada: train, experiments, milp y evaluate-plan
├── configs/                   # YAML y módulos de lectura (ver Configuración)
│   ├── __init__.py            # PROJECT_ROOT, rutas y lectura estricta común
│   ├── config.yml             # YAML común: datos, problema, entorno, semillas y modelos a correr
│   ├── config_settings.py     # Lectura del YAML común
│   ├── model_settings.py      # Lector genérico del YAML de cualquier modelo (params y distribuciones)
│   ├── q_learning.yml         # Hiperparámetros de Q-learning (convención: <clave>.yml)
│   ├── dyna_q.yml, prioritized_sweeping.yml, dqn.yml, double_dqn.yml
│   └── cone/                  # Misma configuración, con las redes en feature_set: economic
├── environment.yml            # Entorno conda (Python 3.12)
├── data/                      # Datos (no se versionan, salvo los ejemplos)
│   ├── raw/                   # Archivos de origen, como el Excel del cliente
│   └── processed/             # CSV estándar que lee el pipeline y *.example.csv versionados
├── tools/                     # Conversión de archivos de origen a CSV estándar (ver --help de cada herramienta)
├── src/
│   ├── runner.py              # Bucle común de los modos que entrenan: una corrida por semilla y
│   │                          # comparación con la referencia, sin conocer el modelo
│   ├── data/
│   │   ├── dataset.py         # Lectura de bloques y planes; bloques alcanzables
│   │   ├── instance.py        # MineInstance: mina, precedencias, problema y entorno que recibe cada modelo
│   │   └── precedences.py     # Regla de precedencia del talud
│   ├── envs/mine_env.py       # Entorno: simulador puro (transition), episodio (reset/step) y vista
│   │                          # por conos (cone_actions, extract, cone_step); action_space elige cuál
│   │                          # usan view_actions, view_step y el episodio
│   ├── models/
│   │   ├── base.py            # MineEstimator: contrato común (estimador de scikit-learn, costo y traza)
│   │   ├── register.py        # @register y REGISTRY (clave -> estimador y dataclass de hiperparámetros);
│   │   │                      # importa solo src/models/<clave>.py de los modelos pedidos
│   │   ├── tabular.py         # TabularQ: base de los tabulares (bucle de entrenamiento y gancho observe)
│   │   ├── q_learning.py      # Q-learning tabular (línea base): TabularQ sin planificación
│   │   ├── dyna_q.py          # Dyna-Q: TabularQ con modelo aprendido y planificación uniforme
│   │   ├── prioritized_sweeping.py  # Prioritized Sweeping: TabularQ con cola de prioridades
│   │   ├── dqn.py             # DQN: red pequeña sobre atributos del cono de cada acción
│   │   ├── double_dqn.py      # Double DQN: selección online y evaluación con la red objetivo
│   │   └── exploration.py     # Curvas de épsilon (exploración)
│   ├── training/
│   │   ├── rewards.py         # Recompensa: VAN incremental de lo extraído
│   │   ├── potential.py       # Potencial de estéril repartido (initial_q de los tabulares, atributo de DQN)
│   │   └── monitor.py         # Evaluaciones de la política durante el entrenamiento y checkpoints
│   └── evaluation/
│       ├── metrics.py         # Verificador independiente de planes (factibilidad y VAN)
│       ├── reporter.py        # report.json, planes CSV y trazabilidad
│       ├── plots.py           # Curva de aprendizaje (SVG)
│       ├── milp.py            # Óptimo por períodos con capacidad y precedencias
│       ├── benchmark.py       # Óptimo exacto por máximo cierre (caso de un período, usado en las pruebas)
│       └── tiny_oracle.py     # Mina de 6 bloques con óptimo por enumeración (usado en las pruebas)
├── tests/                     # Pruebas automatizadas (unittest): test_estimator_contract.py revisa todo
│                              # modelo registrado y test_<modelo>.py su comportamiento propio;
│                              # golden/ guarda las huellas de Q-learning
└── artifacts/                 # Resultados de ejecuciones locales (no se versionan)
```

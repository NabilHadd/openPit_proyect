# Planificación minera de 495 bloques en 2 períodos con aprendizaje por refuerzo y MILP

**Caso de estudio · 495 bloques, 2 períodos, capacidad de 108 bloques por período y descuento del 8 %.**

El punto de partida es el commit `86796b0`. Este documento explica qué cambió desde entonces, qué evidencia motivó cada cambio y cómo interpretar los resultados de los cinco modelos y del optimizador exacto.

## Resumen para el equipo

**Actualización con diez semillas.** La [investigación puntual V1–V6](#investigacion-v) encontró que una búsqueda uniforme entre objetivos minerales ya entrega 655.005 de VAN medio sin aprender. Q-learning alcanzó 692.813 y Prioritized Sweeping obtuvo la política final más rentable en el caso de 108 bloques por período. Al reducir la capacidad a 65, todas las políticas tuvieron pérdidas en promedio.

Los resultados originales corresponden a la etapa cerrada en `c1dfc1a`. El [piloto posterior con objetivos minerales](#piloto-mineral) incluye los cinco cambios experimentales y un control con el mismo presupuesto.

| Pregunta | Resultado | Implicación |
|---|---|---|
| ¿Era correcto el VAN de 705.437 del cliente? | El optimizador certificó **705.436,52** con brecha cero. | Podemos medir cuánto pierde cada plan respecto del óptimo para esta instancia. |
| ¿Por qué aparecían pérdidas con el plan cero? | En el experimento original, DQN entregó 10 planes rentables, pero 164 de sus 200 recorridos finales perdieron dinero. | El plan guardado y la política que decide paso a paso requieren métricas distintas. |
| ¿Por qué los tabulares entregaron cero? | Todas las extracciones iniciales daban pérdidas. En el piloto base, el 98,18 % de los pares estado–acción se visitó una sola vez en promedio. | El agente rara vez vuelve a encontrar los estados en los que necesita relacionar una inversión inicial con ganancias posteriores. |
| ¿Qué mejoró en las redes? | Double DQN con atributos económicos y exploración decreciente obtuvo el mejor VAN medio entregado del piloto, **651.750**. | Quedó a un 7,61 % del óptimo, aunque sus 60 recorridos finales perdieron dinero. |

**Para elegir un plan antes de operar**, interesa el VAN del archivo que se va a ejecutar. **Para evaluar un agente que decide durante la operación**, interesa el VAN de sus recorridos completos. Una extracción física ya realizada no se puede deshacer recuperando un plan anterior.

## Registro de cambios desde `86796b0`

Cada identificador enlaza con su fundamento y la evidencia disponible. **Ejecutado** indica que se probó una opción que ya existía. **Certificado** se refiere al óptimo de esta instancia concreta.

| ID | Cambio | Para qué sirve | Estado |
|---|---|---|---|
| [P0.1](#p0-1) | Sincronización de la red objetivo | Evitar que una parada deje desactualizada la red de referencia. | Corregido |
| [P0.2](#p0-2) | Entrenamiento desde la memoria | Respetar la frecuencia de aprendizaje al cerrar episodios. | Corregido |
| [P0.3](#p0-3) | Gráfico y plan cero | Mostrar el mejor plan aunque el episodio termine con pérdidas. | Corregido |
| [P0.4](#p0-4) | Pruebas de regresión | Detectar si reaparecen los fallos o cambian las garantías. | Implementado |
| [P1.1](#p1-1) | Separación de métricas de VAN | Distinguir lo encontrado, lo entregado y lo que la política reproduce. | Implementado |
| [P1.2](#p1-2) | Evaluación periódica | Identificar cuándo mejora o empeora la política. | Implementado |
| [P1.3](#p1-3) | Mejor punto de control | Conservar los pesos o la tabla con mayor VAN medio evaluado. | Implementado |
| [P1.4](#p1-4) | Q, error TD y pérdida neuronal | Relacionar las estimaciones del modelo con los resultados económicos. | Implementado |
| [P1.5](#p1-5) | Desglose económico por período | Separar el efecto de elegir bloques del efecto de postergar ingresos. | Implementado |
| [P1.6](#p1-6) | Espacio de acciones | Evitar comparaciones entre movimientos de cursor y extracciones de conos. | Implementado |
| [P1.8](#p1-8) | Versiones y dependencias | Identificar diferencias de entorno al repetir un experimento. | Implementado |
| [P2.1](#p2-1) | Inicialización con estéril compartido | Evaluar si un valor inicial optimista ayuda a superar los primeros costos. | Ejecutado |
| [P2.2](#p2-2) | Exploración decreciente | Medir el efecto de reducir la exploración al avanzar el entrenamiento. | Ejecutado |
| [P2.3](#p2-3) | Double DQN independiente | Separar la selección y la valoración de la acción siguiente. | Implementado |
| [P2.4](#p2-4) | Estéril y mineral desbloqueado | Distinguir los costos que abren acceso al mineral. | Implementado |
| [P2.5](#p2-5) | Capacidad y costo de oportunidad | Representar el valor que puede perderse al diferir una extracción. | Implementado |
| [P3.1](#p3-1) | Certificación mediante MILP | Determinar si el plan del cliente alcanza el óptimo. | Certificado |
| [P1.7-B](#p1-7-b) | Mejor prefijo rentable | Conservar el máximo de cada recorrido y medir también su cierre real. | Experimental |
| [T1](#t1) | Objetivos minerales | Reducir las acciones sin omitir predecesores. | Experimental |
| [T2](#t2) | Prioridad de STOP | Evitar extracciones sin ventaja estimada al evaluar. | Experimental |
| [T3](#t3) | Exploración económica | Orientar una parte de la exploración hacia conos complementarios. | Experimental |
| [T5](#t5) | Q inicial por acción | Distinguir costos y oportunidades desde la primera visita. | Experimental |

Al final de cada apartado se incluye una conclusión breve que resume el resultado y su alcance.

## 1. De dónde sale el VAN y por qué importa el orden

Un **cono** contiene el bloque elegido y todos los bloques superiores que deben retirarse para respetar el talud. Al elegirlo se extraen únicamente sus bloques pendientes. Dos conos pueden compartir estéril, por lo que el costo de extraer el segundo depende de lo que ya se retiró.

De los 495 bloques, 215 son alcanzables y 43 tienen valor positivo. En este análisis llamamos *mineral* a los bloques de valor positivo y *estéril* a los demás. El plan óptimo extrae los 43 bloques de mineral y 89 de estéril. Los 83 restantes están fuera de la unión de los conos del mineral alcanzable.

La capacidad total es de 216 bloques. La restricción por período obliga a decidir cuándo extraer, pero por sí sola permite extraer los 215 bloques alcanzables. El agente también debe aprender cuáles dejar en el terreno.

### El óptimo comienza con una pérdida

El primer período es P0 y no lleva descuento. Si V₀ y V₁ son los valores netos antes del descuento en cada período, el cálculo es **VAN = V₀ + V₁ / 1,08**.

| Período del plan óptimo | Mineral | Estéril | Capacidad utilizada | Valor sin descuento | Aporte al VAN |
|---|---:|---:|---:|---:|---:|
| P0 | 34 | 73 | 107 de 108 | −924.632 | −924.632,00 |
| P1 | 9 | 16 | 25 de 108 | 1.760.474 | 1.630.068,52 |
| **Total** | **43** | **89** | **132 de 216** | **835.842** | **705.436,52** |

Una regla que impidiera todo VAN acumulado negativo descartaría el propio plan óptimo.

<a id="p1-5"></a>

### P1.5 · Desglose económico por período

Un VAN total bajo puede tener dos causas distintas. El agente puede elegir bloques poco rentables o puede postergar los ingresos de una buena selección. Para distinguirlas, el reporte separa por período el valor bruto, el aporte descontado, los bloques de mineral y estéril, la capacidad utilizada y su unidad.

En `report.json`, comparar `delivered.periods` con `reference.periods` cuando la referencia sea factible. Para revisar qué hizo la política al terminar el entrenamiento, consultar `diagnostics.policy.best_periods`. Este último campo corresponde al mejor recorrido final de cada semilla, no al promedio de los recorridos.

**Conclusión P1.5.** El desglose hace visible que la brecha del caso estudiado se debe principalmente a la distribución temporal de los mismos bloques. Esta comprobación identifica dónde aparece la diferencia económica, aunque por sí sola no mejora la política.

#### DQN encontraba los bloques correctos y aun así perdía valor

En las diez semillas del experimento original, los mejores planes de DQN contenían exactamente los mismos 132 identificadores que la referencia. Todos sumaban 835.842 sin descuento. La diferencia del VAN se explica por la asignación de esos bloques a los dos períodos.

| Plan original | Bloques en P0 | Valor en P0 | Valor en P1 | VAN |
|---|---:|---:|---:|---:|
| Referencia | 107 | −924.632 | 1.760.474 | 705.437 |
| DQN, semilla 2 | 96 | −1.614.512 | 2.450.354 | 654.334 |
| DQN, semilla 1 | 107 | −1.857.212 | 2.693.054 | 636.357 |
| DQN, semilla 0 | 84 | −2.787.866 | 3.623.708 | 567.419 |

La semilla 1 utilizó los mismos 107 cupos iniciales que la referencia, pero postergó 932.580 de valor neto. El descuento de ese monto explica los **69.080 de diferencia**. Por eso el reporte ahora desglosa capacidad, mineral, estéril y VAN por período.

## 2. Qué cambió en cada modelo

| Modelo | Antes | Después | Fundamento |
|---|---|---|---|
| Q-Learning | Actualizaba una tabla Q con cada transición real. La configuración principal usaba cursor. | Conserva la actualización tabular. La comparación principal usa conos y mide la política durante el entrenamiento. | Separar el efecto del espacio de acciones del efecto del aprendizaje. |
| Dyna-Q | Reutilizaba transiciones observadas para simular actualizaciones adicionales. | Conserva diez actualizaciones simuladas por paso real en la configuración base. Ahora se observa la evolución de su política con el mismo calendario que los demás. | Comprobar si reutilizar experiencias genera planes rentables. |
| Prioritized Sweeping | Daba prioridad a los mayores errores de predicción y propagaba los cambios a estados anteriores. | Conserva la cola de prioridades y el máximo de diez actualizaciones de planificación por paso. Comparte la evaluación periódica. | Distinguir la propagación de valor de la capacidad para descubrir trayectorias útiles. |
| DQN | La red objetivo elegía y valoraba la siguiente acción. Algunas transiciones de cierre saltaban tareas programadas. | Se corrigieron los calendarios de entrenamiento y sincronización. Puede usar 10 o 17 atributos. | Mantener el algoritmo clásico como referencia y medir el efecto de la información económica. |
| Double DQN | No existía. | La red principal elige la acción y la red objetivo la evalúa. Tiene configuración, resultados y pesos propios. | Evaluar si separar ambas decisiones reduce el efecto de estimaciones demasiado optimistas. |
| MILP | El verificador exacto disponible cubría un período sin límite de capacidad. | Un modelo binario resuelve la planificación por períodos con capacidad y precedencias. | Certificar un óptimo independiente de la solución del cliente y del aprendizaje. |

<a id="p1-6"></a>

### P1.6 · Validación del espacio de acciones

Un paso de `cursor` mueve al agente desde su posición actual y puede llevarlo a un bloque ya extraído. Una acción de extracción en `cone` permite elegir cualquier cono pendiente que quepa en el período. Contabilizar ambos como una transición mezcla dos niveles de libertad distintos.

Antes, la configuración principal mezclaba 100.000 movimientos de cursor en los tabulares y 20.000 decisiones de cono en DQN. La configuración alternativa de conos ya igualaba los presupuestos. Ahora ambas usan 20.000 transiciones por semilla. El modo `experiments` rechaza mezclas de `cursor` y `cone` antes de entrenar. Igualar transiciones permite comparar el uso del simulador, aunque los modelos consumen tiempos de cómputo distintos.

En [la ejecución de experimentos](../main.py) se validan las configuraciones antes de entrenar la primera semilla. La prueba de [espacios incompatibles](../tests/test_experiments.py) comprueba que se rechace la mezcla sin crear resultados parciales. Los YAML igualan los presupuestos. Si se editan, hay que comprobar también `transitions`, porque la validación de espacio de acciones solo compara `action_space`.

**Conclusión P1.6.** Las comparaciones configuradas ahora usan conos y el mismo presupuesto de transiciones. Esto corrige la incompatibilidad principal entre los experimentos, aunque transiciones iguales no implican tiempos de cómputo iguales.

## 3. El plan cero, STOP y los resultados negativos

<a id="p1-1"></a>

### P1.1 · Separación del VAN observado, entregado y de la política

| Medida | Pregunta que responde | Dónde se registra |
|---|---|---|
| Mejor VAN observado | ¿Cuál fue el mejor plan parcial encontrado durante el entrenamiento? | `diagnostics.best_observed.npv` |
| VAN entregado | ¿Cuánto vale el plan que devuelve el modelo después de verificarlo? | `score` y `delivered.npv` |
| VAN de la política final | ¿Qué resultado obtiene el agente al volver a decidir desde el inicio con lo aprendido? | `diagnostics.policy.npv_mean`, `npv_min` y `npv_max` |

Antes, para comparar estos resultados había que cruzar el puntaje con diagnósticos por semilla. Ahora `summary.csv` reúne sus medias por modelo. En los cinco modelos, el mejor VAN observado y el entregado coinciden por diseño. Mantener ambos permite comprobar que el plan exportado conserva el valor registrado durante el entrenamiento.

**Conclusión P1.1.** El reporte separa tres preguntas que antes podían confundirse. Esto explica por qué una entrega puede tener VAN positivo mientras los recorridos completos de la política terminan en pérdida.

El plan vacío ya existía antes de estos cambios. El entrenamiento comienza con un plan factible de VAN cero. Cada vez que una extracción mejora el VAN acumulado, guarda la secuencia hasta ese punto. Esa secuencia parcial se llama **prefijo**. Al finalizar, `predict()` entrega el mejor prefijo observado entre todos los episodios, incluido el plan vacío.

En cambio, `STOP` significa que desde ese instante se ganarán cero unidades adicionales. Si el agente ya perdió dinero, detenerse conserva esa pérdida. La política final se evalúa siguiendo sus decisiones hasta el término del recorrido y registra el resultado íntegro.

<a id="p0-3"></a>

### P0.3 · Gráfico de mejor VAN y plan cero

El caso de la semilla 0 de DQN muestra por qué el máximo de los episodios completos podía quedar por debajo del plan entregado.

| Momento de la semilla 0 | VAN | Qué registró el sistema |
|---|---:|---|
| Inicio | 0 | Plan vacío disponible. |
| Episodio 86, paso 4, transición 2.308 | 567.419 | Guardó un plan rentable de 132 bloques. |
| Final del mismo episodio | −11.387.414 | El agente continuó extrayendo y perdió la rentabilidad. |
| Mejor cierre entre los 410 episodios | −1.643.955 | Era el máximo que mostraba el gráfico anterior. |
| Plan entregado | **567.419** | Se conservó el prefijo del paso 4. |

En [el gráfico de entrenamiento](../src/evaluation/plots.py), el eje horizontal cuenta transiciones reales. Así se puede ubicar una mejora aunque los episodios tengan longitudes distintas. La curva anterior calculaba el máximo de los cierres de episodio. Ahora utiliza la secuencia real de mejoras desde cero, incluidos los pasos intermedios. También muestra el VAN final de cada episodio y la media de la política evaluada durante el entrenamiento.

En los 200 recorridos finales originales, **163 extrajeron los 132 bloques de referencia más estéril adicional**. Todos ellos tuvieron pérdidas. Otro recorrido terminó en negativo únicamente por la distribución temporal. Los 36 restantes fueron rentables. El estéril adicional se extrajo antes de completar los 132 bloques, por lo que detenerse al agotar el mineral habría llegado tarde.

**Conclusión P0.3.** El gráfico anterior no reflejaba el mejor plan que realmente se entregaba. La curva corregida presenta el plan cero y las mejoras dentro del episodio, y permite leer junto a ellas el resultado final de la política.

## 4. Por qué los tres tabulares devolvieron el plan vacío

### La dificultad de descubrir una trayectoria rentable

Desde el estado inicial hay 212 acciones de extracción factibles. La mejor recompensa inmediata es **−215.187**. En la configuración base, las acciones desconocidas parten de Q = 0. Con tasa de aprendizaje 1 y valor futuro estimado en cero, probar esa extracción deja Q en −215.187. Las alternativas desconocidas y `STOP` siguen valiendo cero.

Además, cada conjunto diferente de bloques extraídos genera un estado físico distinto. Una experiencia útil en una combinación de bloques no actualiza automáticamente las demás.

| Modelo, piloto base de tres semillas | Estados distintos por semilla, media | Pares estado–acción visitados una sola vez |
|---|---:|---:|
| Q-Learning | 17.155 | 98,25 % |
| Dyna-Q | 17.008 | 98,16 % |
| Prioritized Sweeping | 17.016 | 98,13 % |

Estos porcentajes cuentan interacciones reales. Dyna-Q realizó además 200.000 actualizaciones simuladas por semilla. Repetir las experiencias disponibles no le permitió descubrir una secuencia rentable en este piloto.

### Cuán escasas son las ganancias tempranas

Se enumeraron secuencias ordenadas de tres extracciones de conos, descontando los bloques compartidos y comprobando la capacidad tras cada acción. El avance de período se cuenta aparte. P0–P0–P1 significa extraer dos conos, avanzar y extraer el tercero.

| Períodos de las tres extracciones | Secuencias factibles | Secuencias con VAN positivo |
|---|---:|---:|
| P0–P0–P0 | 7.547.630 | 0 |
| P0–P0–P1 | 7.699.693 | 2 |
| P0–P1–P1 | 7.686.640 | 6 |

Solo **8 de 15.386.333** secuencias de tres extracciones repartidas entre ambos períodos fueron rentables. Esta proporción describe el espacio enumerado. La probabilidad de encontrarlas depende de cómo el agente elige acciones. También hay planes rentables más largos.

### Prueba controlada de aprendizaje

Para separar descubrimiento y aprendizaje, se tomó una trayectoria rentable observada en DQN y se pasaron sus transiciones a los métodos de actualización de los tres tabulares. Se usó la semilla 0. Esta prueba estuvo aislada de los entrenamientos comparativos.

| Decisión | Recompensa | VAN acumulado |
|---|---:|---:|
| Extraer el cono 138 | −3.052.160 | −3.052.160 |
| Extraer el cono 251 | 1.153.807 | −1.898.353 |
| Avanzar a P1 | 0 | −1.898.353 |
| Extraer el cono 136 | 2.531.662 | 633.309 |
| Detenerse | 0 | **633.309** |

Así evolucionó la estimación Q de la **primera acción** al repetir la secuencia completa.

| Repeticiones | Q-Learning | Dyna-Q | Prioritized Sweeping |
|---:|---:|---:|---:|
| 1 | −3.052.160 | 633.309 | 633.309 |
| 2 | −1.898.353 | 633.309 | 633.309 |
| 3 | −1.898.353 | 633.309 | 633.309 |
| 4 | 633.309 | 633.309 | 633.309 |

Los tres mecanismos lograron propagar la ganancia hasta la decisión inicial cuando recibieron la experiencia adecuada. En este ensayo, los dos métodos con planificación lo hicieron en una pasada. El resultado mide la capacidad de valorar una ruta conocida. Descubrirla autónomamente sigue siendo otra dificultad.

Hay un segundo problema al terminar la ruta. En ese estado concreto, `STOP` quedó empatado en cero con 83 extracciones desconocidas. Con desempate uniforme, la probabilidad de parar era **1 de 84**, aproximadamente 1,19 %. La prueba explica cómo una tabla puede valorar correctamente el inicio de una ruta y aun así continuar más de lo conveniente al final.

<a id="p2-1"></a>

### P2.1 · Evaluación de la inicialización con estéril compartido

La hipótesis era que asignar un valor inicial al mineral que queda por extraer ayudaría al agente a aceptar los primeros costos. Comparamos `initial_q: zero` con `initial_q: shared_waste`, manteniendo la exploración constante. La tercera variante cambió únicamente el calendario de exploración. Ambas opciones ya existían en el código.

Las tres configuraciones devolvieron VAN cero en los tres tabulares. Al observar la política final se aprecia una diferencia que el plan vacío oculta.

| VAN medio de la política final | Base | Exploración decreciente | Inicialización `shared_waste` |
|---|---:|---:|---:|
| Q-Learning | 0 | 0 | −15.778.366 |
| Dyna-Q | 0 | 0 | −15.778.366 |
| Prioritized Sweeping | 0 | 0 | −16.005.741 |

`shared_waste` reparte el costo de un bloque de estéril entre los minerales que lo requieren. La inicialización asigna el potencial del estado a cualquier acción aún desconocida salvo `STOP`. Por eso dos decisiones con costos muy distintos pueden partir del mismo valor. El piloto muestra que esta variante empeoró los recorridos finales. No permite atribuir toda la pérdida a una única causa.

**Conclusión P2.1.** En este piloto, `shared_waste` no ayudó a los modelos tabulares: los planes entregados siguieron en cero y las políticas finales empeoraron. El resultado desaconseja activarlo como configuración base para esta instancia.

<a id="p2-2"></a>

### P2.2 · Evaluación de la exploración decreciente

El parámetro ε controla la probabilidad de explorar al elegir una acción. Con `constant` permanece en 0,3. Con `linear` se calcula como **ε(t) = 0,3 × (1 − t / 20.000)**, donde t es el número de transiciones ya realizadas. A mitad del presupuesto vale 0,15. Las redes conservan sus 1.000 pasos iniciales de exploración aleatoria.

La hipótesis era que explorar al comienzo y aprovechar más lo aprendido al final reduciría las extracciones innecesarias. En los tabulares con Q inicial cero, el VAN entregado y el de la política siguieron en cero. En DQN con diez atributos, el plan medio subió de 641.333 a 644.243, mientras la política final bajó de −1.326.663 a −2.713.323. La sección 6 muestra por qué la conclusión depende de la métrica y del modelo.

**Conclusión P2.2.** La exploración decreciente no produjo una mejora consistente. En las redes con diez atributos cambió poco el mejor plan de DQN y empeoró su política final. En los tabulares, tres semillas no bastan para detectar una mejora.

## 5. Qué se corrigió en DQN y qué aporta Double DQN

<a id="p0-1"></a>

### P0.1 · Sincronización de la red objetivo

DQN guarda experiencias en una memoria y toma muestras de ella para entrenar la red principal. La red objetivo es una copia que se mantiene fija entre sincronizaciones para dar estabilidad a las estimaciones del valor futuro.

Antes, el contador de transiciones avanzaba al ejecutar `STOP`, pero el episodio terminaba antes de revisar si correspondía entrenar o copiar la red. En las diez semillas históricas se omitieron diez sincronizaciones programadas. En la semilla 2 se perdieron las de 1.500 y 2.000, entre otras. La copia creada en 1.000 permaneció hasta 2.500, tres veces el intervalo previsto.

Ahora la primera actualización neuronal crea la red objetivo. Después se copia la red principal en cada múltiplo de `target_update`, incluso cuando la transición termina en `STOP`. En el piloto, `target_update: 500` produjo **39 sincronizaciones** por entrenamiento, de 1.000 a 20.000 inclusive. La lista exacta está en `diagnostics.training.target_syncs`.

**Conclusión P0.1.** La omisión de sincronizaciones estaba confirmada en los registros anteriores. El código corregido cumple ahora el intervalo configurado incluso cuando la transición cierra un episodio. El piloto comprueba el calendario, pero no aísla el efecto de esta corrección sobre el VAN.

<a id="p0-2"></a>

### P0.2 · Frecuencia de entrenamiento desde la memoria de experiencias

El mismo cierre anticipado también podía saltarse un paso de aprendizaje. Copiar la red objetivo y entrenar la red principal son operaciones independientes. La primera actualiza la referencia usada para calcular los objetivos. La segunda ajusta los pesos a partir de una muestra de experiencias anteriores, llamada *minibatch*.

Ahora se comprueban tres condiciones antes de entrenar la red principal.

1. Se alcanzó el calentamiento, `warmup`.
2. El contador de transiciones es múltiplo de `train_every`.
3. Hay al menos `batch_size` experiencias en memoria.

Una parada voluntaria o forzada cuenta para el calendario. Como el valor futuro de parar es conocido, no se agrega una experiencia ficticia de `STOP`. Si se cumplen las tres condiciones, se entrena con experiencias anteriores. Con `warmup: 1000`, `train_every: 1` y lotes de 32, cada red registró **19.001 actualizaciones** en `diagnostics.training.network_updates`. La transición 1.000 ya cuenta.

La corrección garantiza el calendario. Para atribuirle una cantidad concreta de VAN habría que aislarla de los demás cambios.

**Conclusión P0.2.** La parada ya no interrumpe el entrenamiento que corresponde según el contador. El modelo tampoco inventa una muestra para una acción cuyo valor de parada es conocido. La prueba de regresión verifica ambos casos.

<a id="p2-3"></a>

### P2.3 · Double DQN como modelo independiente

Con muchas acciones disponibles, una estimación demasiado optimista puede ganar la selección y luego reforzarse en la actualización. Para estudiar ese efecto se registró [Double DQN](../src/models/double_dqn.py) con la clave `double_dqn`. Comparte el entrenamiento de [DQN](../src/models/dqn.py) y redefine el cálculo del valor futuro. Cada modelo tiene su YAML, su fila de resultados y su carpeta por semilla. Esto permite ejecutar ambos en una misma comparación sin sobrescribir resultados.

En ambos modelos, el objetivo de aprendizaje suma la recompensa inmediata y el valor futuro estimado multiplicado por γ. La configuración usa γ = 1 porque el entorno ya aplica el descuento económico al extraer en cada período. El descuento del 8 % depende del período, mientras que γ opera por decisión.

| Decisión durante el aprendizaje | DQN | Double DQN |
|---|---|---|
| Elegir la siguiente acción para calcular el objetivo | Red objetivo | Red principal |
| Valorar esa acción | Red objetivo | Red objetivo |
| Tratar la opción de parar | El máximo incluye cero. | Si el máximo de la red principal es cero o negativo, selecciona `STOP`. Si elige extraer, conserva la valoración de la red objetivo aunque sea negativa. |

**Ejemplo ilustrativo.** Supongamos que extraer cuesta 215.187. La red principal prefiere A y la red objetivo estima que A vale 100.000 y B vale 500.000. DQN usa B y calcula −215.187 + 500.000 = **284.813**. Double DQN evalúa A y calcula −215.187 + 100.000 = **−115.187**.

Separar elección y valoración busca reducir el efecto de seleccionar el mayor error optimista entre muchas acciones. Este ejemplo explica el mecanismo. Los resultados del piloto por sí solos no demuestran que la sobreestimación sea la causa principal de las pérdidas.

<a id="p2-4"></a>

**Conclusión P2.3.** Double DQN queda disponible para comparar con DQN bajo parámetros equivalentes. El piloto no confirma que mejore la calidad de la política: sus resultados dependen de la representación y de la exploración.

### P2.4 · Estéril necesario y mineral desbloqueado

Las diez entradas originales describen la recompensa del cono, la variación del potencial, el valor del mineral, el tamaño, la profundidad, la capacidad utilizada, el período, la fracción extraída, el potencial actual y el avance de período.

En el caso original, 163 recorridos deficitarios incluyeron estéril adicional. El costo inmediato por sí solo no distingue entre dos extracciones igualmente costosas si solo una abre acceso al mineral. La variante económica agrega tres atributos de acceso y cuatro de capacidad y tiempo. Conserva las diez entradas originales, las acciones legales y las recompensas.

**Ejemplo de acceso.** Si retirar un bloque de costo 3 deja libres dos minerales de valores 11 y 22, se registra una sola vez el costo 3 y un valor desbloqueado de 33. Si la acción extrae también el mineral de 11, ese ingreso ya pertenece a la recompensa y solo 22 quedan recién accesibles. Los importes del ejemplo se muestran antes de normalizarlos.

| Entrada nueva | Pregunta que ayuda a responder |
|---|---|
| Costo del estéril necesario | ¿Cuánto cuesta retirar bloques que pertenecen al cono de algún mineral alcanzable? |
| Costo del estéril adicional | ¿Cuánto se gasta fuera de esos conos? |
| Mineral desbloqueado | ¿Qué mineral queda directamente accesible al retirar sus últimos predecesores? |

**Conclusión P2.4.** Los atributos de acceso permiten describir qué mineral se habilita al retirar estéril. Su introducción conserva las acciones y recompensas, pero sus resultados deben evaluarse junto con las características de capacidad y tiempo que se añadieron en P2.5.

<a id="p2-5"></a>

### P2.5 · Capacidad y costo de oportunidad por período

Dos planes con los mismos bloques y hasta la misma ocupación en P0 pueden tener VAN distintos. El objetivo de estas cuatro entradas es representar qué parte del valor pendiente puede aprovecharse antes del siguiente descuento.

| Entrada nueva | Pregunta que ayuda a responder |
|---|---|
| Capacidad libre | ¿Qué fracción del período queda disponible tras la decisión? |
| Déficit de capacidad | ¿Cuánta capacidad faltaría para retirar todo el mineral pendiente y sus predecesores, contando los compartidos una sola vez? |
| Mineral accesible | ¿Qué valor tienen los bloques de mineral que caben individualmente ahora? |
| Costo de oportunidad | ¿Qué valor se pierde al desplazar mineral accesible al período siguiente o dejarlo sin extraer al final? |

**Ejemplo de oportunidad.** Si una decisión desplaza un ingreso accesible de 108 desde P0 a P1, el valor actualizado baja a 100. La pérdida estimada es 8. Si en P1 se agota la capacidad y ese mismo ingreso ya no podrá obtenerse, se pierde todo su valor actualizado de 100. El cálculo excluye el mineral extraído por la propia acción.

Para estimar el déficit se compara el consumo de la unión de los conos pendientes con la capacidad libre actual más la de los períodos futuros. Los bloques compartidos cuentan una sola vez. Las dos últimas entradas son estimaciones. Varios bloques pueden caber por separado y exceder la capacidad juntos. La red recibe información calculada desde el estado de la mina y desconoce el plan del cliente y el óptimo MILP.

**Conclusión P2.5.** La representación económica aporta señales sobre capacidad y postergación que no estaban explícitas en las diez entradas originales. En el piloto combinado, Double DQN encontró mejores planes, aunque su política final empeoró. Por eso los 17 atributos están disponibles como variante experimental y las diez entradas siguen en la configuración principal.

## 6. Resultados antes y después

### Cómo se hizo la comparación

El experimento anterior tenía diez semillas. Para comparar con los pilotos se tomaron solo las semillas **0, 1 y 2** de todas las variantes. Cada modelo dispuso de 20.000 transiciones con conos y 20 recorridos finales por semilla. Estos 60 recorridos sirven para medir la política de tres entrenamientos, no representan 60 entrenamientos independientes.

La comparación base usa exploración constante de 0,3. Las redes comienzan con 1.000 transiciones aleatorias incluidas en el presupuesto. En la variante decreciente, la probabilidad de explorar disminuye linealmente hacia cero. Las cifras de las tablas son medias redondeadas en unidades de VAN.

### Comparación con el mismo espacio de acciones y 10 atributos neuronales

| Modelo | Plan antes | Plan ahora | Política final antes | Política final ahora |
|---|---:|---:|---:|---:|
| Q-Learning | 0 | 0 | 0 | 0 |
| Dyna-Q | 0 | 0 | 0 | 0 |
| Prioritized Sweeping | 0 | 0 | 0 | 0 |
| DQN | 619.370 | 641.333 | −3.089.200 | −1.326.663 |
| Double DQN | — | 636.020 | — | −2.647.290 |

El guion indica que Double DQN aún no existía. El promedio histórico de DQN con **las diez semillas** fue 615.845. La cifra de 619.370 corresponde al subconjunto comparable de tres semillas.

En DQN, el VAN entregado subió principalmente por la semilla 0, de 567.419 a 633.309. Las semillas 1 y 2 mantuvieron 636.357 y 654.334. Por eso sería prematuro generalizar la mejora a otras semillas.

### Efecto de pasar de 10 a 17 atributos

| Modelo y exploración | Plan con 10 | Plan con 17 | Política final con 10 | Política final con 17 | Recorridos con pérdidas, 10 → 17 |
|---|---:|---:|---:|---:|---:|
| DQN constante | 641.333 | 468.598 | −1.326.663 | −6.713.990 | 20 → 60 de 60 |
| DQN decreciente | 644.243 | 633.309 | −2.713.323 | −8.015.783 | 40 → 60 de 60 |
| Double DQN constante | 636.020 | 642.749 | −2.647.290 | −7.824.909 | 40 → 40 de 60 |
| Double DQN decreciente | 621.470 | **651.750** | −975.299 | −8.082.435 | 40 → 60 de 60 |

Double DQN encontró mejores planes con los atributos económicos en ambas estrategias de exploración. **El VAN medio de la política final empeoró en las cuatro comparaciones.** En Double DQN constante incluso se mantuvo el número de recorridos negativos mientras aumentó la pérdida media. Conviene mirar tanto la frecuencia de pérdidas como su magnitud.

Por esa razón, la configuración principal conserva las diez entradas. La carpeta `configs/cone/` permite evaluar las 17 por separado. El piloto compara el conjunto completo de atributos y no identifica el efecto individual de cada uno.

<a id="p1-2"></a>

### P1.2 · Evaluación periódica de la política

Observar solo la red o tabla final deja abierta una pregunta importante. ¿El agente nunca encontró una buena política o la encontró y después la perdió? El [monitor](../src/training/monitor.py) ejecuta la política sin exploración aleatoria al 20, 40, 60, 80 y 100 % del presupuesto. En cada punto repite los mismos 20 recorridos por semilla con desempates reproducibles. El simulador de evaluación y sus generadores aleatorios están separados del entrenamiento.

Así se obtienen 100 recorridos de diagnóstico por semilla. Solo los últimos 20 forman la media de política final. El tiempo de ejecución incluye las evaluaciones, pero sus pasos quedan fuera del presupuesto de entrenamiento.

En Double DQN con 17 atributos, exploración decreciente y semilla 0, el mejor plan observado valió **665.380**. Los recorridos realizados sin exploración en cada punto de control mostraron otra evolución.

| Transiciones | VAN medio de 20 recorridos |
|---:|---:|
| 4.000 | −5.310.347 |
| 8.000 | −4.812.378 |
| **12.000** | **591.342** |
| 16.000 | 70.797 |
| 20.000 | −508.310 |

**Conclusión P1.2.** Las evaluaciones permiten distinguir una política que nunca mejora de otra que mejora y luego se deteriora. En el caso documentado de Double DQN, el VAN medio subió a 591.342 en la transición 12.000 y volvió a ser negativo al final.

<a id="p1-3"></a>

### P1.3 · Guardado del mejor punto de control

Se elige la política con **mayor VAN medio entre los recorridos de cada evaluación**. Usar la media evita seleccionar una red por un único desempate afortunado. Si dos evaluaciones empatan, se conserva la primera. El plan observado durante la exploración se guarda aparte.

El archivo `checkpoint.json` conserva la red de la transición 12.000. La media final sigue registrando −508.310. En las otras dos semillas de esta variante, las cinco evaluaciones tuvieron medias negativas. Guardar la mejor política observada ayuda a recuperar avances, pero no garantiza una política rentable.

El archivo guarda las matrices y sesgos de la red o la tabla Q junto con los parámetros de la política. La métrica `policy_checkpoint_mean` promedia las mejores medias por semilla. Como esos mismos recorridos se usaron para seleccionar el punto de control, esta cifra puede resultar optimista.

**Conclusión P1.3.** Guardar el mejor punto de control permite recuperar una política anterior del entrenamiento. Su VAN medio es una métrica seleccionada sobre las mismas evaluaciones y puede ser optimista, por lo que debe acompañarse de una validación independiente.

<a id="p1-4"></a>

### P1.4 · Valor Q, error temporal y pérdida neuronal

El VAN mide el resultado de una trayectoria. Para investigar por qué una política empeora también necesitamos observar qué valores predice el agente y cuánto se apartan de los objetivos de aprendizaje.

| Campo en `training.json → policy_evaluations` | Cálculo | Interpretación |
|---|---|---|
| `samples` | Cantidad de ejemplos usados en las actualizaciones del intervalo. | Un lote de 32 suma 32 muestras. Los tabulares incluyen las actualizaciones de planificación. |
| `q_mean` | Media de Q antes de actualizar, en unidades de VAN. | Valor futuro estimado para los pares utilizados. No equivale al VAN de los planes completos. |
| `td_mae` | Media del valor absoluto de objetivo menos predicción Q, en unidades de VAN. | Magnitud del error de diferencia temporal (TD). No indica por sí sola si se sobreestima o subestima. |
| `loss` | Última pérdida del entrenamiento neuronal en escala normalizada. | Es una medida interna de la red. No se compara directamente con importes de VAN. |

Por ejemplo, si Q estima 100.000 y el objetivo es 70.000, el error TD es −30.000 y aporta 30.000 al promedio absoluto. Los acumuladores de Q y TD se reinician tras cada evaluación. Si no hubo actualizaciones, ambas medias son nulas. Una pérdida pequeña puede coexistir con malas decisiones si los objetivos de entrenamiento también son imprecisos.

**Conclusión P1.4.** Los diagnósticos ofrecen indicios para investigar los errores de aprendizaje, pero no prueban su causa. El VAN de la política sigue siendo la medida directa de su resultado económico.

## 7. Certificación del óptimo

<a id="p3-1"></a>

### P3.1 · Optimización exacta mediante MILP

El verificador de planes podía confirmar que una solución era factible y recalcular su VAN. Quedaba por determinar si existía una mejor. El método anterior de máximo cierre cubría un período sin capacidad limitada. Para esta instancia necesitamos decidir simultáneamente qué extraer y en qué período hacerlo.

El modelo de programación lineal entera mixta crea una variable binaria por bloque y período. Hay 495 × 2 = **990 decisiones binarias** antes de las simplificaciones del solucionador. Una variable vale uno si ese bloque se extrae en ese período.

El objetivo maximiza el VAN total y exige que cada bloque se extraiga como máximo una vez, que los inalcanzables queden fuera y que la capacidad no se exceda. Cada predecesor debe extraerse antes del bloque dependiente o en su mismo período. Dentro de cada período se reconstruye un orden que respeta esas dependencias.

El solucionador encontró un plan con VAN **705.436,518519** y una cota superior coincidente dentro de la tolerancia numérica. El verificador del proyecto recalculó su VAN y comprobó la factibilidad. Solo después se comparó con la solución del cliente. La brecha resultante fue cero.

El certificado cubre el problema económico definido por los datos y restricciones. No incluye desplazamientos de una máquina, cambios imprevistos del terreno ni tiempos de reacción. Los experimentos de aprendizaje también usan un entorno simulado determinista. No se ha validado control de maquinaria en tiempo real.

**Conclusión P3.1.** Para la instancia configurada, MILP certifica que 705.436,52 es el óptimo bajo las restricciones codificadas. Este resultado proporciona una referencia exacta para el experimento y no demuestra rendimiento en operación física o bajo incertidumbre.

## 8. Guía para verificar los resultados

| Archivo o campo | Qué comprobar |
|---|---|
| `summary.csv` | `score_mean` resume la entrega. `best_observed_mean` coincide por diseño en los cinco modelos. `policy_final_mean` mide los recorridos finales completos. |
| `report.json` | `delivered.periods` y `diagnostics.policy.best_periods` explican la distribución económica. `runtime.dependencies` registra versiones. En redes, `diagnostics.training.target_syncs` identifica cada copia. |
| `best_observed.csv` | Plan entregado, incluido el vacío si no se observó una mejora. |
| `policy_best.csv` | Mejor recorrido de la política final. Puede tener pérdidas si todos los recorridos fueron negativos. |
| `policy_protected_best.csv` | Mejor prefijo entre los recorridos finales de la semilla. Puede estar vacío. |
| `training.json` | `trace` contiene las mejoras, `episodes` los cierres y `policy_rollouts` los recorridos finales. `policy_evaluations` incluye VAN, pérdidas, valor Q medio y error temporal absoluto medio. |
| `training.svg` | Compara cierres de episodio, mejor plan acumulado y media de la política sobre el eje de transiciones. |
| `checkpoint.json` | Pesos o tabla de la primera evaluación con la mayor media. Permite recuperar la política para inferencia. No guarda el optimizador ni la memoria de entrenamiento. |
| `q-table.json` | Tabla final de cada modelo tabular, que puede diferir de la del mejor punto de control. |

<a id="p1-8"></a>

### P1.8 · Registro de versiones y dependencias

Una misma semilla controla las decisiones aleatorias del modelo, pero las versiones de las bibliotecas pueden afectar los cálculos numéricos. Antes se guardaban Python y la plataforma. Ahora [el reporte](../src/evaluation/reporter.py) incorpora en `runtime.dependencies` las versiones de NumPy, SciPy, scikit-learn, pandas, openpyxl y PyYAML. Si una distribución no está instalada, su versión figura como nula.

Antes de atribuir una diferencia al algoritmo, conviene comparar la huella de los datos (`data.sha256`), la del código y las configuraciones (`code.source_sha256`), los parámetros efectivos y el entorno. El registro ayuda a identificar diferencias. No instala ni fija automáticamente las versiones del entorno anterior.

**Conclusión P1.8.** El reporte permite identificar versiones que podrían afectar la reproducibilidad. Registrar versiones no sustituye fijarlas en el entorno ni garantiza que dos equipos tengan instalaciones idénticas.

<a id="p0-4"></a>

### P0.4 · Pruebas de regresión

Las pruebas fijan comportamientos que podrían romperse aunque el entrenamiento termine sin errores. La suite completa pasó **148 pruebas** en la validación de estos cambios. Ese resultado comprueba los casos cubiertos y no garantiza que una política produzca ganancias.

| Riesgo | Qué comprueba la prueba | Archivo |
|---|---|---|
| Una parada salta tareas programadas | Tanto la parada voluntaria como la forzada respetan ambos calendarios. | [Monitoreo](../tests/test_monitoring.py) |
| El gráfico pierde un plan rentable | Conserva una mejora dentro de un episodio deficitario y muestra cero si todos los episodios pierden. | [Curvas](../tests/test_monitoring.py) |
| La evaluación altera el aprendizaje | Comparar con una ejecución que solo evalúa al final conserva episodios, mejoras y política final. | [Aislamiento](../tests/test_monitoring.py) |
| El archivo guardado corresponde a otra red | Los pesos exportados reproducen las predicciones del punto seleccionado. | [Puntos de control](../tests/test_monitoring.py) |
| Las nuevas entradas alteran las reglas | Conservan las acciones y las diez columnas originales. Verifican estéril compartido, capacidad en toneladas y descuento. | [Atributos económicos](../tests/test_economic_features.py) |
| Una comparación mezcla acciones incompatibles | Se rechaza antes de crear los resultados. | [Experimentos](../tests/test_experiments.py) |
| El óptimo viola capacidad o precedencias | Se comprueban casos pequeños con solución conocida, incluido el plan vacío. | [MILP](../tests/test_monitoring.py) |

**Conclusión P0.4.** Las 148 pruebas aprobadas cubren los casos indicados en la tabla y protegen esos contratos frente a regresiones. No certifican que los modelos aprendan una política rentable ni sustituyen la evaluación experimental.

### Reproducción

Desde la raíz del repositorio, con los [datos preparados](../README.md), los comandos de entrenamiento ejecutan los cinco modelos y diez semillas por defecto.

```bash
# Redes con 10 atributos
python main.py experiments --config configs/config.yml

# Redes con 17 atributos
python main.py experiments --config configs/cone/config.yml

# Plan óptimo y certificado independiente
python main.py milp --config configs/config.yml

# Pruebas del proyecto
python -m unittest discover -s tests -v
```

Para repetir el piloto, copiar la carpeta de configuración completa, porque cada modelo carga su YAML desde la misma carpeta que `config.yml`. Usar `seeds: [0, 1, 2]`. Para comparar solo las redes, usar `experiments: [dqn, double_dqn]` y el mismo `epsilon_schedule` en ambas. Para aislar `shared_waste`, mantener la exploración constante y cambiar únicamente `initial_q` en los tabulares.

Los reportes locales utilizados están bajo `artifacts/reports/` y Git los ignora. El histórico corresponde a `conos-495-10semillas.xVylpR`, los pilotos base a `piloto-495-ddqn` y la variante económica a `piloto-495-economic`. La enumeración de tres extracciones y la repetición controlada de una trayectoria fueron diagnósticos puntuales. Los comandos anteriores no los ejecutan.

**Código de referencia**
 [entorno](../src/envs/mine_env.py), [verificación del VAN](../src/evaluation/metrics.py), [tabulares](../src/models/tabular.py), [Dyna-Q](../src/models/dyna_q.py), [Prioritized Sweeping](../src/models/prioritized_sweeping.py), [DQN](../src/models/dqn.py), [Double DQN](../src/models/double_dqn.py), [monitor de políticas](../src/training/monitor.py) y [MILP](../src/evaluation/milp.py).

<a id="piloto-mineral"></a>

## Experimentos posteriores a `c1dfc1a` con objetivos minerales

**Los tres tabulares encontraron planes rentables en el piloto.** Dyna-Q y Prioritized Sweeping alcanzaron el VAN certificado, pero solo el segundo terminó con una política rentable de los dos. Esto distingue la capacidad de encontrar un plan durante el entrenamiento de la capacidad de reproducirlo después.

Se ejecutaron los cinco modelos con la semilla 0, 1.500 transiciones y 20 recorridos por evaluación. El control usa [cone](../configs/cone/config.yml) y la variante usa [mineral](../configs/mineral/config.yml). Ambas redes mantienen 17 atributos y 1.000 transiciones de calentamiento. Las cifras son VAN redondeados. Las columnas de política son medias de los recorridos finales.

| Modelo | Entrega control | Entrega experimental | Política control | Política experimental | Prefijo experimental |
|---|---:|---:|---:|---:|---:|
| Q-learning | 0 | 677.621 | −13.156.305 | 664.524 | 664.524 |
| Dyna-Q | 0 | **705.437** | −13.156.305 | −457.432 | 0 |
| Prioritized Sweeping | 0 | **705.437** | −13.156.305 | 664.524 | 664.524 |
| DQN | 0 | 669.523 | −8.766.878 | −1.719.641 | 0 |
| Double DQN | 0 | 669.523 | −7.969.889 | −1.154.804 | 0 |

El prefijo protegido del control fue cero en los cinco modelos. Ninguna política final experimental reprodujo el óptimo. Una semilla y 20 recorridos de la misma política no equivalen a 20 entrenamientos independientes. Esta comparación combina varios cambios y no permite atribuir la mejora a uno solo.

### Comparación individual en Q-learning

Se repitió el piloto con el mismo presupuesto y semilla. Cada fila indica todas las opciones activas. P1.7-B se mide en paralelo en todas las filas.

| Opciones | Entrega | Política completa | Prefijo protegido |
|---|---:|---:|---:|
| Control con conos | 0 | −13.156.305 | 0 |
| T1 | 626.439 | −1.685.515 | 0 |
| T1 + T2 | 626.439 | 0 | 0 |
| T1 + T2 + T3 | 669.523 | 0 | 0 |
| T1 + T2 + T5 | **681.319** | −1.397.627 | 0 |
| T1 + T2 + T3 + T5 | 677.621 | **664.524** | **664.524** |

<a id="p1-7-b"></a>

### P1.7-B · Mejor prefijo rentable durante la evaluación

Antes, el entrenamiento guardaba su mejor plan parcial y la evaluación conservaba únicamente el cierre. Ahora el [monitor](../src/training/monitor.py) conserva también, para cada recorrido, el prefijo de mayor VAN entre el plan vacío y todas las decisiones completas. Cada corte respeta el cono íntegro y el verificador independiente comprueba su factibilidad.

**VAN protegido = máximo de VAN₀, …, VANₜ**, donde VAN₀ es cero y T es el final del recorrido. Si dos prefijos empatan se conserva el primero. En el ejemplo hipotético de un recorrido que sube a 633.309, baja a 410.000 y cierra en −2.500.000, se guardan el plan que alcanzó 633.309 y el cierre de −2.500.000. Las pérdidas iniciales no interrumpen el recorrido.

En `training.json`, cada recorrido final conserva `plan`, `evaluation`, `protected_plan` y `protected_evaluation`. Cada evaluación periódica incluye `protected_npv_mean`. En `summary.csv`, `policy_protected_mean` promedia los máximos individuales, mientras que `policy_final_mean` promedia los cierres. El archivo `policy_protected_best.csv` guarda el mejor de esos prefijos finales por semilla. En `report.json`, `diagnostics.policy.protected_best_periods` detalla sus períodos.

**Conclusión P1.7-B.** El VAN protegido siempre iguala o supera tanto cero como el cierre de esa trayectoria. La protección sirve para seleccionar un plan antes de ejecutarlo. La evaluación completa sigue determinando el mejor checkpoint y muestra lo que ocurriría sin poder deshacer extracciones. Las recompensas y la entrega de `predict()` mantienen su definición original.

<a id="t1"></a>

### T1 · Espacio de objetivos minerales

Con `action_space: mineral`, los cinco modelos solo pueden apuntar a bloques alcanzables pendientes de valor positivo cuyo cono pendiente quepa en el período. El [entorno](../src/envs/mine_env.py) extrae todos sus predecesores necesarios, incluidos los de valor negativo. Se mantienen el avance de período y STOP. Las redes filtran las mismas acciones antes de elegir y calcular el valor futuro. Los tabulares requieren `state: physical`.

El conteo inicial confirmado pasó de 212 a 43 extracciones posibles (−79,72 %). En la enumeración previa de tres extracciones entre períodos, el espacio pasó de 15.386.333 a 123.488 secuencias y conservó las ocho rentables. El piloto volvió a demostrar que el óptimo es alcanzable en esta instancia mediante objetivos minerales.

**Conclusión T1.** Solo con T1, Q-learning encontró un plan de 626.439 aunque su política siguió perdiendo dinero. En otra mina podría convenir anticipar estéril para liberar capacidad futura. Por eso se conserva `cone` como control y se ejecutan ambos espacios por separado.

<a id="t2"></a>

### T2 · STOP prioritario en evaluación

Con `stop_on_tie: true`, los cinco modelos eligen STOP si ninguna otra acción supera su valor conocido de cero. Si existe una ventaja positiva, eligen la mejor acción y sortean los empates entre máximos positivos. La regla se aplica en evaluaciones periódicas y finales. El entrenamiento mantiene su desempate original y la exploración sigue habilitada.

**Conclusión T2.** Frente a T1 solo, la media de Q-learning pasó de −1.685.515 a cero y la entrega se mantuvo en 626.439. Evitar una pérdida por empate puede significar abstenerse. Tampoco protege de acciones sobrevaloradas con Q positiva.

<a id="t3"></a>

### T3 · Exploración económicamente informada

Con `exploration: economic`, cuando corresponde explorar, la [heurística](../src/training/cone_economics.py) elige con probabilidad ½ una acción uniforme entre las disponibles salvo STOP, incluido avanzar. La otra mitad elige un objetivo que maximice **[r(s,a) + Φ(s′) − Φ(s)] / capacidad consumida** y sortea empates. Si solo se puede avanzar, avanza. Esto también se aplica al calentamiento de las redes. La proporción 50/50 es una elección experimental.

La recompensa recoge el VAN inmediato del cono. El cambio del [potencial](../src/training/potential.py) estima cómo retirar estéril compartido abarata el acceso al mineral restante. Así se valora indirectamente la complementariedad entre conos sin enumerar pares ni conocer el plan del cliente. Se divide por bloques o toneladas consumidas y, sin límite de capacidad, por bloques extraídos. La heurística añade cálculo por candidato fuera del presupuesto de transiciones ejecutadas.

**Conclusión T3.** Al agregar T3 a T1 + T2, la entrega de Q-learning aumentó de 626.439 a 669.523 y la política se mantuvo en cero. En esta ejecución mejoró la búsqueda de planes. Su efecto sobre el aprendizaje depende también de la inicialización.

<a id="t5"></a>

### T5 · Inicialización Q específica por acción

Los tres tabulares admiten `initial_q: action_potential`. En lugar de asignar el mismo Φ(s) a todas las acciones desconocidas como hace `shared_waste`, calculan **Q₀(s,a) = r(s,a) + γΦ(s′)**. La estimación usa el resultado de la acción legal sin ejecutarla en la mina. Al avanzar, el potencial se descuenta al nuevo período. Para un sucesor terminal el aporte futuro es cero. STOP vale cero y una entrada ya aprendida prevalece sobre la estimación inicial.

**Conclusión T5.** Con T1 + T2, añadir T5 produjo la mayor entrega individual de Q-learning (681.319), pero la política cerró en −1.397.627. Al combinarlo con T3, la entrega bajó a 677.621 y la política alcanzó 664.524. La configuración preferible depende de si se busca un plan previo o una política que decida durante la operación.

### Reproducción y alcance

Desde la raíz, ejecutar por separado los perfiles completos de diez semillas y 20.000 transiciones por semilla.

```bash
python main.py experiments --config configs/cone/config.yml
python main.py experiments --config configs/mineral/config.yml
```

Para repetir el piloto, copiar cada carpeta, fijar `seeds: [0]` en su `config.yml` y `transitions: 1500` en cada YAML de modelo. Para reproducir las filas individuales, usar `train` con Q-learning y activar únicamente las opciones indicadas. Los valores de control son `action_space: cone`, `stop_on_tie: false`, `exploration: uniform` e `initial_q: zero`. T3 y T5 requieren `cone` o `mineral`. Los resultados del piloto corresponden a la ejecución corta y no establecen estabilidad entre semillas.

<a id="investigacion-v"></a>

## Investigación puntual V1–V6 · ¿Cuánto aporta el aprendizaje?

**El salto desde cero se explica en gran medida por los objetivos que se permite elegir y por conservar el mejor plan de muchas trayectorias.** Con esos dos mecanismos, una búsqueda uniforme alcanza el 92,85 % del óptimo sin actualizar Q. Para medir el aporte del entrenamiento hay que comparar cada modelo con una búsqueda que ya disponga de la misma información económica.

### Protocolo y comprobaciones

Se realizaron 310 ejecuciones cortas con semillas 0 a 9, 1.500 transiciones por ejecución y 20 recorridos por evaluación. Se partió de [la configuración experimental](../configs/mineral/config.yml), con ε constante de 0,3 salvo donde se indica. Los controles se ejecutaron temporalmente en memoria. No se incorporaron modelos, métricas ni opciones permanentes. El presupuesto iguala decisiones ejecutadas. T3, T5 y la planificación añaden trabajo de cálculo por decisión.

- **Entrega** es el mejor VAN encontrado durante el entrenamiento, incluido el plan vacío. **Política** es la media de los recorridos finales completos sin exploración. **Protegido** promedia el mejor prefijo de cada recorrido.
- Las tablas muestran medias entre semillas redondeadas al entero más cercano. Una semilla rentable tiene VAN medio de política estrictamente positivo. Los 20 recorridos comparten un modelo y pueden ser idénticos. Se comparan diez entrenamientos independientes por configuración.
- En la auditoría del piloto de semilla 0 se recalcularon los cinco planes desde el CSV de bloques, comprobando orden, nueve predecesores superiores, ausencia de duplicados, capacidad y descuento. Dyna-Q y Prioritized Sweeping extrajeron 107 y 25 bloques por período. Ambos dieron −924.632 + 1.760.474 / 1,08 = **705.436,52**, coincidente con la cota MILP de brecha cero. Los modelos recibieron la instancia sin el plan del cliente.

### V1 · Búsqueda aleatoria sin actualizar Q

Se desactivó `observe` en Q-learning, se fijó Q inicial en cero y se conservó el mejor prefijo de entrenamiento. Se usaron dos controles para distinguir el efecto de parar al azar. En el primero, ε = 1 selecciona uniformemente entre las acciones disponibles salvo STOP, incluido avanzar, y solo para si es obligatorio. En el segundo, ε = 0,3 permite que STOP participe en los empates de la rama de explotación.

| Espacio | Uniforme sin parada voluntaria | Q fija en cero con ε = 0,3 |
|---|---:|---:|
| Todos los conos | 0 | 0 |
| Objetivos minerales | 655.005 | 623.995 |

**Conclusión V1.** En las diez semillas, ambas búsquedas encontraron planes positivos con objetivos minerales y ninguna lo consiguió con todos los conos. El control anterior de cinco semillas correspondía a la segunda columna de resultados. El modo de parar afecta la longitud de los recorridos y las oportunidades de encontrar un buen plan.

### V2 · Heurística económica sin aprendizaje

Se mantuvo desactivado `observe` y se activaron T1, T2, T3 y T5. Con ε = 0,3, la exploración mezcla elecciones uniformes y económicas. La explotación utiliza siempre la estimación inicial de cada acción. La tabla Q permanece vacía. Esta configuración entregó **664.514** de media, con desviación estándar muestral de 4.935. Su política sin exploración terminó en **−1.397.627** en las diez semillas.

**Conclusión V2.** Frente a los 623.995 del control con el mismo ε, la heurística elevó la entrega media en 40.519. Elegir siempre la acción de mayor estimación inicial siguió generando pérdidas. Conservar el mejor intento explica por qué puede existir una buena entrega junto a una mala política.

### V3 · Qué se encontró antes de aprender

Se tomó el máximo de la traza registrado con cero actualizaciones. Las redes guardan la extracción antes de entrenar en cada transición. En la transición 1.000 termina el calentamiento y ocurre la primera actualización. Quedan 501 actualizaciones posibles hasta la transición 1.500.

| Red | Mejor VAN medio previo | Entrega media final | Semillas que mejoraron después |
|---|---:|---:|---:|
| DQN | 671.094 | 675.843 | 3/10 |
| Double DQN | 671.094 | 671.094 | 0/10 |

En la semilla 0 ambas redes encontraron 669.523 en la transición 891. Como comprobación adicional, se desactivó `_train` en DQN y se mantuvieron las 1.500 decisiones, el calentamiento y la exploración. Sin pesos aprendidos, las dos arquitecturas tienen la misma regla de elección. Este control conservó el máximo previo en las diez semillas.

**Conclusión V3.** El aprendizaje neuronal añadió poco al mejor plan durante este presupuesto corto. La coincidencia inicial entre las redes se explica por su exploración compartida antes de actualizar pesos. Este resultado no permite extrapolar a las 20.000 transiciones del perfil completo.

### V4 · Diferencia frente al control sin actualizaciones

Para los tabulares se usó V2 y para las redes el control de V3. La diferencia se calculó por semilla antes de redondear. Las victorias, empates y derrotas comparan entregas emparejadas con tolerancia de 0,01. La última columna cuenta semillas cuya política completa fue rentable.

| Modelo | Entrega | Diferencia media | Gana / empata / pierde | Óptimos | Política | Protegido | Rentables |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | **692.813** | +28.299 | 10 / 0 / 0 | 5/10 | 119.525 | 445.498 | 7/10 |
| Dyna-Q | 685.011 | +20.497 | 9 / 1 / 0 | 3/10 | 131.157 | 456.425 | 7/10 |
| Prioritized Sweeping | 682.387 | +17.873 | 9 / 0 / 1 | 2/10 | **649.863** | 649.863 | **10/10** |
| DQN | 675.843 | +4.749 | 3 / 7 / 0 | 0/10 | −684.031 | 126.831 | 2/10 |
| Double DQN | 671.094 | 0 | 0 / 10 / 0 | 0/10 | −791.812 | 65.108 | 1/10 |

**Conclusión V4.** Q-learning fue el mejor buscador de planes en promedio. Prioritized Sweeping fue el más consistente al ejecutar la política. Las pérdidas de Q-learning en las semillas 8 y 9 superaron 1,39 millones cada una, lo que explica por qué su media final bajó al ampliar el piloto. Estas diferencias son descriptivas y dependen del control, la instancia y el presupuesto.

### V5 · Efectos individuales en Q-learning

Se mantuvo el presupuesto y se cambiaron las opciones indicadas sobre el control de conos. T3 y T5 se probaron por separado sobre T1 + T2 y después en conjunto. Esto mide su efecto condicionado a los objetivos minerales y a la regla de parada.

| Opciones | Entrega | Política | Protegido | Semillas con política rentable |
|---|---:|---:|---:|---:|
| Control | 0 | −13.736.862 | 0 | 0/10 |
| T1 | 628.771 | −1.434.343 | 0 | 0/10 |
| T1 + T2 | 628.771 | 0 | 0 | 0/10 |
| T1 + T2 + T3 | 660.039 | 0 | 0 | 0/10 |
| T1 + T2 + T5 | 683.262 | **407.490** | **547.253** | **9/10** |
| T1 + T2 + T3 + T5 | **692.813** | 119.525 | 445.498 | 7/10 |

**Conclusión V5.** T1 explica la mayor parte del salto de la entrega. T2 conserva esa entrega y evita pérdidas por empate, aunque quedarse en cero tampoco produce beneficios. T5 distingue las acciones desde la primera visita. Al añadir T3 sobre T5, la entrega mejora en 9.551 y la política pierde 287.965 de media. La combinación que parecía preferible con la semilla 0 cambia al ampliar la muestra.

### V6 · Qué ocurre si conviene dejar mineral en el terreno

Los dos archivos sin restricción tienen óptimos que incluyen todos los bloques positivos alcanzables (42 de 42 en la mina de 105 y 43 de 43 en la de 495). Para estudiar una selección parcial se simularon dos límites de capacidad. Cada modelo se entrenó desde cero en cada escenario. Esto mide sensibilidad al problema y no demuestra transferencia de una política entre minas.

**495 bloques, dos períodos de 65 bloques, descuento del 8 %.** MILP alcanzó 375.245,70 con 42 de 43 bloques positivos y uso de 65 y 65. La búsqueda uniforme de V1 entregó 241.941 de media. El control con Q fija en cero y ε = 0,3 entregó 174.909 y la heurística sin aprendizaje alcanzó 300.807.

| Modelo | Entrega | Política | Protegido | Semillas con política rentable |
|---|---:|---:|---:|---:|
| Q-learning | 305.803 | −789.820 | 4.143 | 0/10 |
| Dyna-Q | 316.376 | −637.126 | 4.281 | 0/10 |
| Prioritized Sweeping | **329.633** | −458.037 | 23.517 | 2/10 |
| DQN | 289.721 | −1.036.877 | 0 | 0/10 |
| Double DQN | 298.596 | −744.559 | 0 | 0/10 |

Ninguna entrega alcanzó el óptimo en las 50 ejecuciones entrenadas. La cota de MILP corresponde al problema con precedencias y capacidad. No se verificó si puede reproducirse íntegramente con objetivos minerales bajo este límite. Parte de la brecha podría deberse a la restricción de acciones.

**105 bloques, un período de 25 bloques, sin descuento.** Se preparó la hoja «105 Bloques» del archivo sin restricción con la superficie en Z máxima. Hay 31 bloques superficiales de valor 8.000. Basta elegir 25 para alcanzar el óptimo de 200.000. Los cinco modelos y ambos controles tabulares sin actualización (Q cero con ε = 0,3 y heurística) lo encontraron en las diez semillas. Las políticas finales promediaron 200.000 en cada tabular, 199.720 en DQN y 154.680 en Double DQN. La facilidad de sustituir un bloque positivo por otro limita lo que permite concluir esta instancia.

**Incidencia numérica.** Al explorar también capacidad 66 en la mina de 495, el verificador rechazó el resultado. El plan dio 657.936,296296 y el solver informó 657.936,296311 como objetivo y cota. La diferencia de aproximadamente 0,000015 supera la tolerancia del proyecto. Se excluyó ese escenario sin cambiar la tolerancia ni el solver.

**Conclusión V6.** Que el óptimo deje mineral sin extraer no basta para distinguir un buen agente de una buena búsqueda. En la mina de 105 hay abundantes alternativas equivalentes. En la de 495, al reducir la capacidad de 108 a 65, Prioritized Sweeping pasó de 10 a 2 semillas con política rentable. La calidad de la entrega oculta esa fragilidad.

### Alcance operativo · Qué conoce la máquina antes de decidir

El simulador usa un único valor por bloque para orientar decisiones y liquidar la recompensa. Si ese valor representa una estimación geológica disponible al planificar, el experimento mide la capacidad de explotar ese modelo. Si representa el valor que se descubrirá al extraer, usarlo por anticipado da información privilegiada. Incluso con estimaciones legítimas, el escenario actual supone que se cumplen exactamente.

| Componente | Información utilizada antes de actuar | Implicación para una máquina |
|---|---|---|
| [T1](../src/envs/mine_env.py) | El signo del valor de cada bloque decide si se ofrece como objetivo. | La propia lista de acciones revela qué bloques serán positivos, aunque el estado no muestre sus valores. |
| [T3 y T5](../src/training/cone_economics.py) | Se anticipa la recompensa del cono y se calcula el potencial restante con el mapa completo. | Con incertidumbre, estas señales tendrían que proceder de estimaciones disponibles en ese instante. |
| [DQN y Double DQN](../src/models/dqn.py) | Incluso las diez entradas originales incluyen valor del cono, mineral positivo y potencial antes y después. | Desactivar los atributos económicos adicionales no elimina la información anticipada. |
| [Entrega](../src/models/base.py) y P1.7-B | Se conserva la mejor secuencia tras muchos intentos o el mejor corte al conocer el recorrido completo. | Una máquina solo puede detener futuras extracciones. Los costos ya incurridos permanecen. |

**Conclusión operativa.** El resultado actual mide planificación repetida sobre una mina conocida. El contrato de `predict()` exige la misma instancia usada para entrenar. En modo mineral, una acción extrae un cono completo sin modelar el desplazamiento de la máquina ni recibir mediciones intermedias. Tampoco se ensayó una política congelada ante una geología desconocida.

Para evaluar una aplicación en terreno habría que separar el mapa estimado que ve el agente del valor realizado que conoce el simulador, revelar mediciones conforme estén disponibles y comparar métodos con la misma información. El indicador principal sería el VAN realizado de una trayectoria irreversible por escenario reservado, acompañado de la frecuencia y magnitud de pérdidas. La política puede responder a nuevas observaciones sin modificar sus pesos durante la operación. Aprender en línea es una decisión adicional. Estas condiciones describen una evaluación futura y no se implementaron en este estudio.

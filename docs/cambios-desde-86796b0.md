# Planificación minera de 495 bloques en 2 períodos con aprendizaje por refuerzo y MILP

**Caso de estudio · 495 bloques, 2 períodos, capacidad de 108 bloques por período y descuento del 8 %.**

El punto de partida es el commit `86796b0`. Este documento explica qué cambió desde entonces, qué evidencia motivó cada cambio y cómo interpretar los resultados de los cinco modelos y del optimizador exacto.

## Resumen para el equipo

La [sección 10](#f1-f4) documenta las cuatro prioridades implementadas en los tabulares. En el piloto de 495 bloques, STOP prioritario evitó pérdidas porque los tres modelos se abstuvieron de extraer en todos los recorridos.

La [sección 9](#estudio-tabulares) registra las pruebas puntuales E1–E8 sobre `c1dfc1a`, las conclusiones de H1–H6 y las propuestas de implementación. Los resultados de esa sección corresponden a variantes temporales.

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

La numeración conserva los identificadores del proyecto. **P1.7 quedó fuera de la implementación**. Los recorridos de la política se siguen informando con sus pérdidas originales. El plan cero protege la entrega.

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

<a id="estudio-tabulares"></a>

## 9. Investigación puntual E1–E8 sobre los modelos tabulares de `c1dfc1a`

**Pregunta.** ¿Qué impide que el agente encuentre una secuencia rentable, aprenda a valorarla y se detenga a tiempo? Son tres resultados distintos. Un VAN entregado de cero puede ocultar tanto una política que decide abstenerse como otra que insiste en extraer con pérdidas.

### Diseño y controles

Se partió de [la configuración principal](../configs/config.yml) de `main`, con semillas 0, 1 y 2, 20.000 transiciones por entrenamiento, 20 recorridos finales, ε constante de 0,3, γ = 1, α = 1, Q inicial cero y conos completos salvo las variaciones indicadas. Las tablas presentan medias entre semillas. Cada semilla cuenta una vez aunque sus 20 recorridos sean idénticos.

Se repitió la base de Q-learning, Dyna-Q y Prioritized Sweeping. E1–E6 aíslan cambios en Q-learning. E7 y E8 incluyen los tres modelos. Los ensayos usaron scripts temporales y los métodos del commit. Se aceleró el conteo de bloques pendientes con máscaras binarias, conservando el orden de acciones. La lista coincidió con el entorno original en 500 pasos por escenario y las tres bases reprodujeron los indicadores de la sección 4. El verificador del proyecto evaluó los planes. La referencia MILP se calculó por separado.

**Control de información.** La rama descartada `experimento-rollback` usaba el signo del valor del bloque para decidir qué ofrecer y podía anticipar la recompensa de cada cono. En estos ensayos se conservaron todos los objetivos físicamente factibles. Las variantes usaron geometría, precedencias, capacidad, acciones realizadas, visitas y recompensas ya observadas. Los únicos ensayos con experiencia facilitada o transferida están identificados en E7 y E8. Las redes del commit sí reciben atributos económicos anticipados, incluso con diez entradas. Compararlas directamente con estas tablas no aísla el efecto de la arquitectura.

### Comparación sobre 495 bloques y dos períodos

**Las 39 ejecuciones correspondientes a esta tabla entregaron el plan vacío.** La columna de política muestra las pérdidas que el plan vacío evita. La frecuencia de una sola visita se calcula entre los pares estado–acción distintos observados en el entorno, excluyendo las actualizaciones simuladas.

| Variante | Estados distintos | Pares con una visita | VAN medio de política | Con STOP prioritario |
|---|---:|---:|---:|---:|
| Q-learning base | 17.155 | 98,25 % | 0 | 0 |
| Dyna-Q base | 17.008 | 98,16 % | 0 | 0 |
| Prioritized Sweeping base | 17.016 | 98,13 % | 0 | 0 |
| E1 · Cuatro regiones | 15.800 | 97,70 % | 0 | 0 |
| E2 · Frontera exacta | 17.155 | 98,25 % | 0 | 0 |
| E3 · Acciones menos visitadas | 18.043 | 99,20 % | −2.503.916 | 0 |
| E4 · α = 0,1 | 17.120 | 98,24 % | 0 | 0 |
| E4 · α = 0,3 | 17.153 | 98,25 % | 0 | 0 |
| E4 · α = 0,5 | 17.167 | 98,26 % | 0 | 0 |
| E5 · Q inicial = 1 | 17.510 | 98,20 % | 0 | 0 |
| E5 · Q inicial = 100.000 † | 17.506 | 98,14 % | 0 | 0 |
| E5 · Q inicial = 1.000.000 † | 17.578 | 97,99 % | −10.622.863 | −10.622.863 |
| E6 · Q(λ), α = 0,3 y λ = 0,8 | 16.887 | 98,46 % | 0 | 0 |

† Resultados de diagnóstico fuera del contrato de la base. El código habitual aborta si encuentra una Q aprendida superior al valor positivo aún disponible. Para medir el fallo se registraron las infracciones en memoria y se dejó terminar el diagnóstico. Se mantuvo la verificación de factibilidad y VAN de los planes. Estas dos configuraciones se excluyen de las candidatas.

#### E1 · Agrupación espacial por regiones

Se sustituyó la lista exacta de bloques por los conteos extraídos en cuatro regiones, separadas por X = 5 e Y = 5, conservando período y capacidad usada. Se enumeraron además las segundas extracciones posibles. De 11.110 combinaciones agrupadas de estado y acción, 1.280 produjeron recompensas distintas y 24 cambiaron de signo. Con diez bloques retirados en el primer cuadrante, el cono 332 podía valer entre −978.431 y +97.504 según los bloques que faltaran.

**Conclusión E1.** Reducir los estados en cerca de un 8 % apenas aumentó la repetición. El conteo regional pierde la identidad de los predecesores compartidos y puede enseñar valores contradictorios.

#### E2 · Frontera física exacta

La clave guardó período, capacidad usada y todos los bloques pendientes alcanzables cuyos predecesores ya se habían retirado. Se mantuvo la elección de conos completos. La frontera describe los mínimos del conjunto pendiente. En este grafo de precedencias, todos los demás pendientes descienden de alguno de esos mínimos. Por eso la frontera exacta permite reconstruir el conjunto pendiente.

**Conclusión E2.** La frontera conservó los resultados de la base, incluido el número de estados. Cambiar cómo se codifica el mismo estado físico no genera oportunidades adicionales de reutilizar Q.

#### E3 · Exploración por frecuencia de acciones

En la rama exploratoria de ε = 0,3 se sorteó entre las acciones legales menos ejecutadas en todo el entrenamiento, excluyendo STOP salvo parada obligatoria. Se contaron también las elecciones por explotación. La regla incluyó el avance de período y nunca consultó el valor geológico.

**Conclusión E3.** Se visitaron más estados, pero el 99,20 % de los pares solo apareció una vez. Buscar variedad de acciones no aseguró repetir secuencias útiles. E8 contuvo las pérdidas sin producir ganancias.

#### E4 · Tasa de aprendizaje

Se comparó α = 1 con 0,1, 0,3 y 0,5. Al partir de cero, cualquier α positivo deja negativa la estimación de una primera extracción con recompensa negativa y estimación futura nula. Una acción desconocida sigue valiendo cero.

**Conclusión E4.** Atenuar la primera pérdida cambia la magnitud de Q, pero conserva su posición por debajo de las alternativas desconocidas. Ningún valor probado resolvió por sí solo el problema de exploración.

#### E5 · Inicialización optimista uniforme

Se asignó el mismo valor inicial a todas las acciones desconocidas salvo STOP, que conservó cero. Se probaron 1, 100.000 y 1.000.000 en unidades de VAN. En las tres semillas se contaron, respectivamente, 0, 141 y 3.152 entradas aprendidas que excedían la cota física al cierre.

**Conclusión E5.** Un optimismo débil no produjo planes rentables. Los dos niveles altos incumplieron el control de Q. La cota se usó únicamente para auditar resultados. Usarla para ajustar Q antes de actuar revelaría información económica que el agente base desconoce.

#### E6 · Trazas de elegibilidad

Se aplicó Q(λ) de Watkins con trazas de reemplazo, α = 0,3, γ = 1 y λ = 0,8. El error TD actualizó los pares recientes, reduciendo su peso a cada paso. Las trazas se cortaron al elegir una acción fuera del máximo o empezar otro episodio. El control directo fue E4 con α = 0,3.

**Conclusión E6.** Con y sin trazas, entrega y política quedaron en cero. Acelerar la propagación de recompensas no garantiza que aparezca una secuencia rentable entre las experiencias observadas.

### E7 · Escala, dificultad y aprendizaje progresivo

Se usaron tres problemas sintéticos de un período con capacidad de tres bloques. El bloque 1 cuesta 10 y permite acceder a los bloques 2 y 3, de valor 7 cada uno. Los demás cuestan 10 y no abren acceso a otros bloques. Cualquier primera extracción pierde dinero, incluso un cono que combina el costo de 10 y un ingreso de 7. Extraer ambos objetivos comparte el costo y deja 4. Al ampliar la mina se agregan alternativas improductivas, manteniendo la ruta y su rentabilidad.

Además se usó la hoja «105 Bloques» del archivo sin restricción, con superficie en Z máxima, un período, sin límite de capacidad ni descuento. Sus 31 bloques superficiales de valor positivo permiten obtener ganancias desde la primera decisión. Este escenario cambia varias condiciones a la vez.

| Escenario desde cero | Óptimo MILP | Q-learning | Dyna-Q | Prioritized Sweeping |
|---|---:|---:|---:|---:|
| 6 bloques sintéticos | 4 | 3/3 | 3/3 | 3/3 |
| 24 bloques sintéticos | 4 | 3/3 | 3/3 | 3/3 |
| 96 bloques sintéticos | 4 | 1/3 | 1/3 | 1/3 |
| 105 bloques sin restricción | 336.000 | 3/3 | 3/3 | 3/3 |
| 495 bloques, dos períodos | 705.436,52 | 0/3 | 0/3 | 0/3 |

Cada celda indica semillas que alcanzaron el óptimo en la entrega. El recuento de semillas cuya política media alcanzó el óptimo fue el mismo. En 96 bloques solo lo consiguió la semilla 2 en los tres modelos. El VAN medio fue 1,33. Los casos de 96 y 105 muestran por qué el tamaño por sí solo no define la dificultad.

**Entrenamiento por etapas.** Se repartieron las 20.000 decisiones entre 6, 24 y 96 bloques (5.000, 5.000 y 10.000). En cada etapa se reinició el entorno y se copió únicamente la tabla Q. La memoria de planificación y el historial de mejores planes empezaron vacíos. Se repitió la prueba trasladando el costo compartido y los dos objetivos a los identificadores 94, 95 y 96 en la etapa final. El óptimo se mantiene por equivalencia de las precedencias y valores.

| Entrenamiento para 96 bloques | Acciones útiles originales | Acciones útiles trasladadas |
|---|---:|---:|
| Desde cero, 20.000 decisiones | 1/3 | 1/3 |
| Por etapas, 20.000 decisiones totales | 3/3 | 0/3 |

Los tres modelos obtuvieron los mismos recuentos. El resultado de cada modelo se expresa sobre sus tres semillas, sin tratar algoritmos con semillas coincidentes como réplicas adicionales.

Con los objetivos trasladados, el control desde cero de solo 10.000 decisiones también dio 0/3 en cada modelo. Por tanto, no se puede atribuir el fracaso a un efecto perjudicial de copiar la tabla. El menor tiempo disponible en la mina final es otra explicación compatible.

**Conclusión E7.** Los algoritmos resuelven inversiones diferidas en instancias pequeñas. El aprendizaje por etapas ayuda si se conserva la correspondencia entre acciones. Al cambiarla, no se observó transferencia útil. Una tabla que memoriza identificadores puede rendir bien en expansiones del mismo problema y fallar ante otra distribución.

### E8 · Parar en empates durante la evaluación

Se evaluó cada tabla final con la misma secuencia de semillas de recorrido. Si STOP empataba en el máximo se elegía STOP. Los máximos estrictamente positivos conservaron el desempate aleatorio. No se modificaron el entrenamiento, la recompensa ni los planes ya encontrados.

En las bases de 495 bloques la media permaneció en cero. Para E3 pasó de −2.503.916 a cero. Con Q inicial de un millón siguió en −10.622.863 porque STOP no puede desplazar estimaciones positivas.

**Prueba separada de cierre.** En la semilla 0 se presentaron cuatro veces las transiciones de la ruta conocida de la sección 4 (138, 251, avanzar, 136, STOP). Se realizaron 20 recorridos finales por modelo y por regla. Los tres algoritmos obtuvieron el mismo resultado.

| Regla de evaluación | VAN medio por modelo | Recorridos rentables por modelo |
|---|---:|---:|
| Desempate aleatorio | −13.244.260 | 0/20 |
| STOP prioritario | 633.309 | 20/20 |

**Conclusión E8.** La regla conserva una ganancia cuando el agente ya sabe llegar a ella y considera que continuar vale cero. La ruta se proporcionó expresamente para aislar la parada. Estos 20 aciertos no demuestran descubrimiento autónomo ni garantizan protección ante una Q positiva errónea.

### Interpretación de las hipótesis

| Hipótesis | Evidencia y límite | Decisión sugerida |
|---|---|---|
| H1 · Fragmentación | La clave exacta casi nunca se repite. E1 mezcla recompensas incompatibles y E2 conserva la fragmentación. | Probar una descripción local por acción que distinga los predecesores aún pendientes. |
| H2 · Exploración | E3 amplió la cobertura global y aumentó la proporción de pares visitados una sola vez. | Medir cuántas secuencias útiles se vuelven a visitar y contrastar con exploración uniforme. |
| H3 · Propagación | La ruta conocida se aprende, pero E6 tampoco consiguió descubrir un plan rentable. | Separar la medición del primer hallazgo y la capacidad posterior de reproducirlo. |
| H4 · Penalización inicial | E4 mantiene negativas las primeras actualizaciones. E5 puede producir sobreestimaciones físicamente imposibles. | Mantener los valores base y el control de cotas. |
| H5 · Conos | E7 resolvió casos pequeños con conos. E1–E8 no aislaron la granularidad de la acción. | Conservar los conos como referencia. Sigue abierta su idoneidad para una máquina concreta. |
| H6 · Parada | E8 separó el fallo de cierre del fallo de búsqueda. | Evaluar STOP como variante independiente y contar también las abstenciones. |

### Riesgo de repetir el experimento descartado

**No se usó el valor real de los bloques pendientes para filtrar objetivos, orientar la exploración ni inicializar Q.** Las regiones y la frontera suponen que se conoce la geometría. Esa información deberá corresponder al mapa disponible al decidir. Los datos del simulador y las recompensas siguen siendo deterministas.

Otros dos atajos pueden inflar la interpretación del desempeño. En E7 conservar los identificadores permite reutilizar una ruta memorizada. En E8 se entregó deliberadamente una ruta rentable para medir la parada. Ambos resultados deben presentarse separados de la búsqueda desde cero. Tampoco corresponde atribuir a la arquitectura toda diferencia con DQN, cuyas entradas base anticipan valores económicos de los conos.

### Propuestas al concluir el estudio E1–E8

| Prioridad | Característica propuesta | Condición para adoptarla |
|---|---|---|
| P0 | Registrar primera trayectoria rentable, VAN de política, frecuencia de plan vacío y motivo de parada. | Distinguir una política que se abstiene de una que genera ganancias. |
| P0 | Incluir una evaluación paralela con STOP prioritario, conservando la original. | Reducir pérdidas sin sacrificar recorridos positivos en semillas reservadas. Nunca recortar pérdidas ya incurridas. |
| P0 | Comparar modelos con las mismas observaciones y una referencia aleatoria con idénticas acciones legales. | Asegurar que modificar valores aún ocultos no cambie la decisión previa a observarlos. |
| P1 | Probar atributos físicos locales por acción, como volumen pendiente, profundidad, accesos compartidos y capacidad restante. | Mejorar la política completa frente a la base en escenarios nuevos y medir cuándo estados agrupados exigen decisiones opuestas. |
| P1 | Ensayar aprendizaje progresivo con posiciones y valores variables, reservando minas completas para evaluación. | Superar el entrenamiento desde cero tanto a igual presupuesto total como a igual tiempo en la instancia final. |

Las dos primeras filas se concretan en F1–F4. Las demás propuestas quedan para revisión. Los ensayos no justifican activar por defecto agrupación regional, exploración global por frecuencia, optimismo uniforme ni trazas. La muestra de tres semillas sirve para diagnosticar mecanismos y no establece estabilidad estadística ni rendimiento en operación real.

<a id="f1-f4"></a>

## 10. F1–F4 · Evaluación y diagnóstico de los tres tabulares

Q-learning, Dyna-Q y Prioritized Sweeping generan estos indicadores automáticamente en `train` y `experiments`. El [modelo tabular](../src/models/tabular.py) registra las decisiones, el [monitor](../src/training/monitor.py) guarda los recorridos por semilla y [main.py](../main.py) agrega las métricas. Las columnas exclusivas de tablas quedan vacías para las redes.

### F1 · STOP prioritario en una segunda evaluación

En cada punto de evaluación se recorre dos veces la misma tabla Q, con la misma semilla por recorrido. `policy` conserva el desempate aleatorio original. `stop_policy` prioriza STOP cuando está entre las mejores acciones. Si hay un máximo positivo, ambas reglas mantienen el desempate aleatorio entre máximos. La prioridad se aplica únicamente al evaluar. La política original sigue seleccionando el checkpoint y `predict()` entrega el mejor plan observado durante el entrenamiento.

Comparar `policy_final_mean` y `stop_policy_mean` en `summary.csv`. En `training.json`, `policy_evaluations` registra ambas evaluaciones periódicas. Los recorridos finales se guardan en `policy_rollouts` y `stop_policy_rollouts`.

**Conclusión F1.** Permite medir el efecto de detenerse ante un empate sin alterar las decisiones de entrenamiento. Una Q positiva equivocada puede seguir causando pérdidas.

### F2 · Primer hallazgo y primer cierre rentable

En `report.json`, bajo `seeds[].diagnostics.training`, y en `training.json`, bajo `training`, se registran dos hitos por semilla.

| Campo | Qué identifica |
|---|---|
| `first_profitable_prefix` | Primera mejora verificada sobre el plan vacío según la tolerancia de la traza, aunque el episodio pierda dinero después. |
| `first_profitable_episode` | Primer episodio terminal con VAN positivo. Se excluyen interrupciones por presupuesto o límite externo. |

Cada hito contiene episodio (desde 0), paso dentro del episodio y transición global (desde 1), además del VAN. El cierre incluye el motivo de término. Si el hito no ocurre, se registra `null`. En el resumen, el sufijo `_seeds` cuenta las semillas que alcanzaron el hito y `_transition_mean` promedia solo esas semillas. Cuando ninguna lo logra la media queda vacía.

**Conclusión F2.** Un prefijo rentable seguido de un cierre deficitario dirige la investigación hacia las decisiones posteriores. Si ambos hitos están ausentes, la búsqueda todavía no ha encontrado un plan rentable.

### F3 · Abstención y causas de parada

En `diagnostics.policy` y `diagnostics.stop_policy`, `empty_rate` mide la fracción de recorridos sin extracciones e `immediate_stops` cuenta las paradas en la primera decisión. Avanzar de período y después parar puede dejar el plan vacío sin ser una parada inmediata. `profitable_rollouts` y `negative_rollouts` cuentan ganancias y pérdidas. `ends` incluye todos los motivos de término.

El desglose `stop_reasons` distingue STOP obligatorio (`forced`), estrictamente mejor (`strict_best`), elegido por sorteo (`random_tie`) o por prioridad (`priority_tie`). El resumen compara `policy_empty_rate` y `stop_policy_empty_rate` en escala de 0 a 1.

**Conclusión F3.** Un VAN medio de cero puede corresponder a abstención completa. La tasa de planes vacíos permite detectar ese caso sin confundirlo con una operación rentable.

### F4 · Reutilización de experiencias

`training.pair_reuse` cuenta interacciones reales del agente, incluidas las decisiones de avanzar y parar. Excluye la planificación simulada y la evaluación. Registra pares revisitados, transiciones repetidas, promedio y máximo de visitas, y cantidades de pares con 2–5 o al menos 6 visitas.

| Columna del resumen | Cálculo por semilla |
|---|---|
| `single_visit_pair_rate` | Pares estado–acción vistos una vez / pares distintos. |
| `repeat_transition_rate` | (Transiciones reales − pares distintos) / transiciones reales. |

**Conclusión F4.** Las tasas tienen denominadores distintos. Unos pocos pares muy frecuentes pueden concentrar las repeticiones mientras la mayoría de las experiencias ocurre una sola vez.

### Piloto de integración de F1–F4

Se ejecutaron los cinco modelos con la semilla 0, 1.500 transiciones y 20 recorridos por evaluación, sin cargar la solución del cliente. Se usaron los escenarios de 105 y 495 bloques de E7. Este presupuesto corto permite revisar los reportes y se distingue del estudio de 20.000 transiciones.

| Instancia | Modelo | VAN política original | VAN con STOP prioritario | Vacíos original → prioridad | Transiciones repetidas |
|---|---|---:|---:|---:|---:|
| 105 | Q-learning | 326.000 | 326.000 | 0 % → 0 % | 31,73 % |
| 105 | Dyna-Q | 336.000 | 336.000 | 0 % → 0 % | 25,93 % |
| 105 | Prioritized Sweeping | 336.000 | 336.000 | 0 % → 0 % | 29,27 % |
| 495 | Cada uno de los tres tabulares | −13.156.305 | 0 | 0 % → 100 % | 0,87 % |

En 105 bloques los tres registraron el primer prefijo positivo en la transición 1 (62.000) y el primer episodio rentable en la 14 (194.000). En 495 ambos hitos quedaron ausentes. Los 20 recorridos por modelo con prioridad terminaron por empate. Una sola semilla no establece que esta regla conserve todas las ganancias posibles.

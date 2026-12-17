# Planificación minera de 495 bloques en 2 períodos con aprendizaje por refuerzo y MILP

**Caso de estudio · 495 bloques, 2 períodos, capacidad de 108 bloques por período y descuento del 8 %.**

El punto de partida es el commit `86796b0`. Este documento explica qué cambió desde entonces, qué evidencia motivó cada cambio y cómo interpretar los resultados de los cinco modelos y del optimizador exacto.

## Resumen para el equipo

La [validación nominal final con diez semillas](#nominal-10) incorpora el desempate económico de R3. En 495 bloques y dos períodos, Prioritized Sweeping obtuvo el mayor VAN medio de política con STOP (664.303), seguido por Dyna-Q (661.408). Los 669.664 del piloto corresponden a ocho de las diez semillas de Dyna-Q.

El [piloto R1–R4 de tres semillas](#r1-r4) conserva la comparación entre entrenamiento fijo y variable. La incertidumbre sintética se estudió por separado. Con perturbaciones del 20 %, todos los tabulares se abstuvieron ante capacidades fuera del rango entrenado.

La [sección 11](#cierre) recoge la ronda de optimización sobre `d8dd8c0`. El cambio incorporado permite mejorar el calendario de un plan ya encontrado. En 495 bloques y dos períodos mejoró los 20 planes neuronales sin cambiar la selección de bloques. La política que decide en cada paso se mide aparte.

La [sección 10](#f1-f4) documenta las cuatro prioridades implementadas en los tabulares. En el piloto de 495 bloques, STOP prioritario evitó pérdidas porque los tres modelos se abstuvieron de extraer en todos los recorridos.

La [sección 9](#estudio-tabulares) registra las pruebas puntuales E1–E8 sobre `c1dfc1a`, las conclusiones de H1–H6 y las propuestas de implementación. Los resultados de esa sección corresponden a variantes temporales.

| Pregunta | Resultado | Implicación |
|---|---|---|
| ¿Era correcto el VAN de 705.437 del cliente? | El optimizador certificó **705.436,52** con brecha cero. | Podemos medir cuánto pierde cada plan respecto del óptimo para esta instancia. |
| ¿Por qué aparecían pérdidas con el plan cero? | En el experimento original, DQN entregó 10 planes rentables, pero 164 de sus 200 recorridos finales perdieron dinero. | El plan guardado y la política que decide paso a paso requieren métricas distintas. |
| ¿Por qué los tabulares entregaron cero en la línea base de 495 bloques y dos períodos? | Todas las extracciones iniciales daban pérdidas. En el piloto base, el 98,18 % de los pares estado–acción se visitó una sola vez en promedio. | El agente rara vez vuelve a encontrar los estados en los que necesita relacionar una inversión inicial con ganancias posteriores. |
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
| [O1](#o1) | Optimización temporal | Reasignar períodos dentro de un plan factible ya generado. | Implementado como opción |
| [O2](#o2) | Retornos de varios pasos | Medir si incorporar recompensas posteriores mejora la política neuronal. | Experimento puntual |
| [O3](#o3) | Planificación con experiencias de Dyna-Q | Evaluar cuánto se puede recuperar de las transiciones observadas. | Experimento puntual |
| [R3](#r3-permanente) | Desempate económico en los tres tabulares | Priorizar el mayor valor neto pendiente entre extracciones con la misma Q máxima. | Implementado por defecto en modo cono |
| [R1–R4](#r1-r4) | Valores estimados y realizados, aleatorización y evaluación de políticas congeladas | Medir rentabilidad y abstención en escenarios nuevos. | Piloto de tres semillas |
| [Validación nominal](#nominal-10) | Cinco modelos, tres escenarios y diez semillas | Comprobar los resultados tras integrar R3. | Referencia nominal final |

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

En cada punto de evaluación se recorre dos veces la misma tabla Q, con la misma semilla por recorrido. `policy` incluye STOP en el sorteo y `stop_policy` prioriza STOP cuando está entre las mejores acciones. En el piloto F1–F4 los empates se resolvían al azar. Tras integrar R3, ambas evaluaciones aplican el desempate configurado entre extracciones. La prioridad se aplica únicamente al evaluar. La política original sigue seleccionando el checkpoint y `predict()` entrega el mejor plan observado durante el entrenamiento.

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

<a id="cierre"></a>
## 11. Cierre experimental sobre `d8dd8c0`

### Qué se comparó

La **entrega** es el mejor plan que el entrenamiento guardó, con el plan vacío como mínimo. La **política con STOP** ejecuta el modelo final sin explorar. Se detiene cuando ninguna alternativa tiene Q positiva. Una inversión inicial puede tener recompensa negativa y Q positiva. Si la estimación falla, la política puede perder dinero. La **entrega optimizada** es una tercera métrica, calculada fuera del agente.

La referencia reúne 150 entrenamientos de F1–F4. Aunque los metadatos originales indicaban un árbol con cambios sobre `c1dfc1a`, se reconstruyó la huella SHA-256 de los archivos de código y configuración de `d8dd8c0` y coincide con la registrada (`db266707aadc8992f004ba4a0c7cf59925def8383a9508226d893239b1d0ec09`). Se reutilizaron esas corridas sin volver a seleccionar semillas ni puntos de control.

- Semillas 0–9, 20.000 transiciones por entrenamiento, acciones de cono, ε constante de 0,3 y γ de 1. Redes con diez atributos y 1.000 transiciones de calentamiento. Tabulares con estado físico y Q inicial cero.
- Para cada política base y neuronal se promedian 20 recorridos por semilla y después las diez medias. Los recorridos de una misma red comparten sus pesos. O3 produce un plan determinista por semilla.
- Se conservaron las precedencias en los tres casos. Los dos primeros tienen un período sin límite de capacidad ni descuento. El tercero usa la misma mina de 495 bloques con dos períodos, capacidad de 108 bloques por período y descuento del 8 %. Los óptimos MILP son 336.000, 835.842 y 705.436,52, respectivamente.
- Se comprobaron los archivos de entrada y parámetros contra los metadatos originales. La solución de referencia quedó fuera del entrenamiento y la selección de acciones. Los valores se redondean después de promediar.

### Referencia de los cinco modelos

Cada celda indica **VAN de entrega / VAN de política con STOP**. El cero de los tabulares en dos períodos corresponde a planes vacíos.

| Modelo | 105 | 495 sin límite | 495 en dos períodos |
|---|---:|---:|---:|
| Q-learning | 336.000 / 336.000 | 0 / 0 | 0 / 0 |
| Dyna-Q | 336.000 / 336.000 | 102.612 / 83.584 | 0 / 0 |
| Prioritized Sweeping | 336.000 / 336.000 | 0 / 0 | 0 / 0 |
| DQN | 336.000 / 336.000 | 835.842 / −5.737.045 | 623.373 / −5.773.557 |
| Double DQN | 336.000 / 332.000 | 835.842 / −3.704.604 | 634.610 / −5.089.675 |

<a id="o1"></a>
### O1 · Optimizar las fechas de un plan cerrado

Las dos redes eligieron los mismos 132 bloques en las veinte entregas de dos períodos. Quedaba margen para adelantar ingresos y postergar costos. Por ejemplo, intercambiar un grupo de valor 100.000 del segundo período por uno de valor 20.000 del primero agrega 80.000 × (1 − 1/1,08) ≈ 5.926 de VAN si el intercambio es factible.

La búsqueda parte de un CSV factible. Para adelantar un bloque incluye los predecesores todavía pendientes. Para postergarlo incluye los descendientes que dependen de él en el primer período. Compara movimientos individuales de esos grupos e intercambios compatibles, respetando la capacidad en bloques o toneladas. Conserva el orden relativo original dentro de cada período, verifica el candidato y acepta únicamente mejoras estrictas fuera de la tolerancia numérica. Termina cuando se agotan esas mejoras locales. El resultado puede depender del calendario inicial.

| 495 en dos períodos | Entrega original | Tras O1 | Aumento medio | Brecha media frente a MILP | Mejoras |
|---|---:|---:|---:|---:|---:|
| DQN | 623.373 | 663.801 | +40.428 (+6,49 %) | 11,63 % → 5,90 % | 10/10 |
| Double DQN | 634.610 | 660.387 | +25.777 (+4,06 %) | 10,04 % → 6,39 % | 10/10 |

Se exportaron y releyeron los 150 resultados. Todos conservaron exactamente los bloques, fueron factibles y mantuvieron o aumentaron el VAN. Una segunda ejecución dejó intactos los 150 calendarios. Los 100 planes de un período y los 30 vacíos de dos períodos permanecieron iguales. En los 20 planes modificados la búsqueda tardó en promedio unos 2 ms por plan, sin contar archivos. El mejor resultado individual fue 690.461.

```bash
python main.py optimize-plan --config configs/config.yml --plan RUTA_DEL_PLAN.csv
```

Usar la misma configuración que generó el plan. El comando exige un archivo explícito e ignora la solución del YAML. En `artifacts/optimize-plan/` guarda una copia ordenada de entrada, el nuevo calendario y un informe con VAN, ganancia, iteraciones, tiempo y desglose por período. Rechaza horizontes superiores a dos períodos.

**Conclusión O1.** Se incorpora como opción independiente para planificar antes de operar. Supone que se conocen los valores de los bloques seleccionados y que todavía se pueden cambiar sus fechas. La mejora se atribuye al calendario. El VAN de la política se mantiene intacto y el óptimo global sigue sin alcanzarse.

<a id="o2"></a>
### O2 · Retornos de tres y cinco pasos en las redes

La hipótesis era que una recompensa posterior podía dar crédito a una extracción inicialmente costosa. Se probaron DQN y Double DQN por separado con horizontes de 3 y 5 frente al original de 1. En una copia temporal se guardó en la memoria la suma de las siguientes *k* recompensas descontadas más el valor estimado del estado alcanzado, multiplicado por γᵏ al calcular el objetivo. Se mantuvo el criterio de cada red para la estimación final. Al terminar el episodio se vació la cola sin cruzar episodios. STOP aporta cero y elimina el valor futuro. Una interrupción externa conserva la estimación futura.

Este método incorpora lo ocurrido bajo exploración. Una buena primera decisión puede recibir crédito por una continuación favorable o quedar penalizada por una exploración posterior costosa. Por eso se midieron por separado la entrega, la ejecución final y la cantidad de recorridos vacíos.

Se completaron 120 entrenamientos nuevos. Cada celda de escenario muestra **entrega / política con STOP**. En la última columna se compara la entrega de dos períodos con la de un paso para la misma semilla, en orden de mejoras, empates y retrocesos.

| Modelo | Pasos | 105 | 495 sin límite | 495 en dos períodos | Mejor / igual / peor |
|---|---:|---:|---:|---:|---:|
| DQN | 1 | 336.000 / 336.000 | 835.842 / −5.737.045 | 623.373 / −5.773.557 | Referencia |
| DQN | 3 | 336.000 / 333.920 | 835.842 / 0 | 665.851 / 0 | 9 / 0 / 1 |
| DQN | 5 | 336.000 / 334.440 | 835.842 / 0 | 653.062 / 0 | 9 / 1 / 0 |
| Double DQN | 1 | 336.000 / 332.000 | 835.842 / −3.704.604 | 634.610 / −5.089.675 | Referencia |
| Double DQN | 3 | 336.000 / 335.400 | 835.842 / 83.584 | 667.976 / 0 | 10 / 0 / 0 |
| Double DQN | 5 | 336.000 / 336.000 | 835.842 / 0 | 582.412 / 0 | 5 / 2 / 3 |

En 105 bloques los 800 recorridos nuevos fueron rentables. En 495 sin límite hubo 780 vacíos y 20 rentables, todos estos últimos de la semilla 9 de Double DQN a tres pasos. En dos períodos, con un paso hubo 115 recorridos positivos y 285 negativos entre ambas redes. Con tres y cinco pasos los **800 recorridos quedaron vacíos**. El cero se debe a la abstención. El entrenamiento todavía podía encontrar planes gracias a la exploración.

**Conclusión O2.** Double DQN a tres pasos consiguió la mejor entrega media de esta prueba y mejoró en las diez semillas del caso central. La política final nunca extrajo en ese caso. Se mantiene un paso en el proyecto porque el objetivo principal era ejecutar una política rentable. O1 y O2 se midieron de forma independiente y sus ganancias no se pueden sumar.

<a id="o3"></a>
### O3 · Planificar con lo que Dyna-Q ya experimentó

La hipótesis era que el agente podía haber visto una ruta rentable sin haber propagado su valor hasta el estado inicial. Se repitieron 30 entrenamientos de Dyna-Q. Antes de aplicar O3 se comprobó por semilla que la entrega y los 20 VAN de cada una de las dos políticas coincidían con la referencia.

Se construyó un grafo de transiciones observadas usando estado físico, acción y recompensa. Cada extracción agrega bloques y cada avance aumenta el período. Eso permite recorrer el grafo en orden inverso y elegir la mejor continuación conocida. STOP vale cero y gana los empates. El cálculo usa únicamente las transiciones recordadas y permite unir trayectorias que comparten estado. El simulador se utilizó después para ejecutar y verificar las decisiones. Cada semilla produjo un único plan determinista.

| Escenario | Política STOP base | Plan de O3 | Entrega base | Rentables con O3 | Vacíos con O3 | Tiempo adicional medio |
|---|---:|---:|---:|---:|---:|---:|
| 105 | 336.000 | 336.000 | 336.000 | 10/10 | 0/10 | 70 ms |
| 495 sin límite | 83.584 | 102.612 | 102.612 | 2/10 | 8/10 | 145 ms |
| 495 en dos períodos | 0 | 0 | 0 | 0/10 | 10/10 | 176 ms |

Los tiempos incluyen la comparación con la referencia, la planificación y la verificación posterior al entrenamiento. En 495 sin límite, la semilla 4 mantuvo 835.842 y la semilla 1 recuperó 190.281. Esa única recuperación explica todo el aumento de la media. En las otras ocho el agente se abstuvo.

**Conclusión O3.** Recuperar una ruta conocida mejoró la ejecución en una semilla. En las 30 corridas, el VAN coincidió con la entrega ya disponible. La falta de rutas rentables observadas sigue limitando el caso de dos períodos. Se conserva como experimento puntual.

### Decisión de cierre y límites

Se incorpora únicamente O1 como comando explícito. El entrenamiento, las recompensas, los atributos de las redes y la regla de entrega se conservan. O2 y O3 se ejecutaron en una copia temporal. Las 150 salidas nuevas se verificaron desde sus CSV, usando el plan entregado para O2 y el plan reconstruido para O3.

El riesgo del experimento descartado era atribuir al agente el valor aportado por información privilegiada. O1 usa valores conocidos para preparar un calendario antes de extraer. O2 conserva los atributos económicos de las redes de referencia, que las tablas no reciben. O3 reutiliza únicamente experiencia propia. Ninguna prueba demuestra adaptación a información nueva, transferencia a otra mina ni preparación para operar una máquina en vivo.

La suite completa pasó las 155 pruebas, incluidas siete nuevas. En macOS se usó `TMPDIR=/private/tmp` porque dos pruebas existentes comparan rutas literales y el sistema resuelve `/var` como `/private/var`.

```bash
TMPDIR=/private/tmp python -m unittest discover -s tests -v
```

<a id="r1-r4"></a>
## 12. R1–R4 · Piloto de incertidumbre con tres semillas

**Pregunta.** Si el agente dispone de un modelo económico estimado, ¿entrenarlo en escenarios variables mejora el VAN de las decisiones que toma cuando cambia la operación? La unidad de evaluación es la política final con STOP. No se eligieron retrospectivamente prefijos, planes de entrenamiento ni puntos de control. Se excluyeron O1 y MILP de las decisiones.

Se usaron los mismos tres problemas de la sección 11. Se compararon dos entrenamientos por modelo, instancia y semilla (0, 1 y 2), con 20.000 transiciones cada uno. Las 90 corridas válidas suman 1.800.000 transiciones. Se reutilizaron el entorno de conos y las actualizaciones de los cinco algoritmos en un programa experimental separado. El piloto original mantuvo los YAML intactos. La integración posterior de R3 se describe más abajo.

| ID | Decisión experimental | Qué permite comprobar |
|---|---|---|
| R1 | El CSV representa el valor neto estimado de cada bloque. Al inicio del episodio, el simulador multiplica cada valor por un factor uniforme independiente entre 1 − δ y 1 + δ. | El agente solo recibe el resultado del cono elegido al extraerlo. El descuento económico sigue siendo el del período. |
| R2 | El control entrena con valores y capacidad nominales. El otro grupo sortea por episodio δ = 5 % o 10 % con igual probabilidad. En dos períodos sortea también una capacidad entera uniforme entre 108 − ⌊108δ⌋ y 108 + ⌊108δ⌋. | Aísla el efecto conjunto de entrenar con variación respecto al control con la misma información. La capacidad está disponible desde el inicio y se mantiene en ambos períodos. |
| R3 | Las redes conservan diez atributos derivados de estimaciones. En los tabulares, entre extracciones empatadas en Q se prioriza el cono pendiente de mayor valor neto estimado. La tabla distingue la capacidad anunciada. | La comparación usa la misma fuente económica con representaciones distintas. No se filtran objetivos. La exploración aleatoria sigue siendo uniforme y los desempates de entrenamiento conservan la probabilidad de avanzar o parar. |
| R4 | Se congelan tabla o pesos. Se evalúan 20 recorridos por semilla en cada nivel de 0 %, 5 %, 10 % y 20 %. STOP gana cuando ninguna alternativa tiene Q positiva. | Las realizaciones de prueba se comparten entre modelos, semillas y tratamientos, con generadores separados del entrenamiento. El nivel de 20 % se reservó para evaluar fuera del rango de entrenamiento. |

En R3, «mayor valor» puede ser la menor pérdida en un empate de acciones extractivas. La regla auxiliar aporta información previa. Para atribuirle una diferencia al entrenamiento aleatorizado hay que comparar **fijo y variable dentro de este piloto**. Comparar directamente con las diez semillas de la sección 11 mezcla cambios de representación, desempate y muestra.

**Controles.** Se contrastaron las huellas de datos y parámetros con F1–F4. Se comprobó que una extracción idéntica con valores ocultos distintos conserva la observación inicial y cambia la recompensa. Se revisaron los límites de los sorteos y la máscara de acciones de las redes. El verificador independiente recalculó factibilidad y VAN realizado de cada recorrido. Los 18 controles neuronales nominales se contrastaron con los 360 VAN originales con STOP. Se descartó una primera ejecución de dos períodos por diferencias al acumular recompensas descontadas y se repitió con la suma de valores de tipo `float` del simulador.

<a id="resultados-r1-r4"></a>
### Resultados del piloto por modelo · VAN medio realizado de la política con STOP

**Fijo** y **variable** describen cómo se entrenó el agente. Las columnas indican las condiciones en que se evaluó después. La columna nominal usa los valores originales del CSV. En los casos de un período solo varía la economía. En dos períodos también cambia la capacidad disponible.

Cada celda contiene 60 recorridos, correspondientes a tres políticas entrenadas y veinte pruebas por política. Se verificaron 7.200 recorridos en total. Son mediciones emparejadas y comparten escenarios. En el nivel nominal puede repetirse el mismo plan. El VAN de un escenario perturbado no se debe dividir por el óptimo determinista como si la mina y la capacidad siguieran siendo idénticas.

| Mina | Modelo | Entrenamiento | Nominal | ±5 % | ±10 % | ±20 % |
|---|---|---|---:|---:|---:|---:|
| 105 | Cada uno de los cinco | Ambos | 336.000 | 336.340 | 336.296 | 336.373 |
| 495 sin límite | Cada tabular | Ambos | 835.842 | 810.393 | 714.837 | 731.926 |
| 495 sin límite | DQN | Fijo | −2.962.209 | −2.987.710 | −3.074.833 | −3.044.526 |
| 495 sin límite | DQN | Variable | −3.650.807 | −3.675.361 | −3.764.383 | −3.732.694 |
| 495 sin límite | Double DQN | Fijo | −1.100.841 | −1.125.618 | −1.219.103 | −1.205.194 |
| 495 sin límite | Double DQN | Variable | −2.539.007 | −2.562.303 | −2.652.675 | −2.619.570 |
| 495 en dos períodos | Q-learning | Ambos | 0 | 0 | 0 | 0 |
| 495 en dos períodos | Dyna-Q | Fijo | **669.664** | 0 | 0 | 0 |
| 495 en dos períodos | Dyna-Q | Variable | 206.806 | 231.296 | 105.361 | 118.841 |
| 495 en dos períodos | Prioritized Sweeping | Fijo | 667.003 | 0 | 0 | 0 |
| 495 en dos períodos | Prioritized Sweeping | Variable | 464.476 | **371.487** | **267.071** | **215.843** |
| 495 en dos períodos | DQN | Fijo | −1.326.663 | −1.512.251 | −2.136.269 | −4.596.326 |
| 495 en dos períodos | DQN | Variable | −3.183.845 | −3.084.739 | −2.937.191 | −3.023.515 |
| 495 en dos períodos | Double DQN | Fijo | −2.647.290 | −2.893.102 | −3.591.835 | −3.938.604 |
| 495 en dos períodos | Double DQN | Variable | −1.593.501 | −1.310.330 | −1.794.449 | −1.993.900 |

<a id="nominal-r1-r4"></a>
### ¿Qué explica la mejora nominal?

**El cambio que explica la mejora de los tabulares con entrenamiento fijo es el desempate económico de R3.** Se compararon las semillas 0, 1 y 2 de F1–F4 y R1–R4, con 20.000 transiciones por entrenamiento y 20 recorridos por semilla. Las tres columnas usan la misma evaluación nominal con STOP, 495 bloques, dos períodos, capacidad de 108 y descuento del 8 %. La única columna entrenada con perturbaciones es la última.

| Modelo | F1–F4 · fijo | R1–R4 · fijo | R1–R4 · variable |
|---|---:|---:|---:|
| Q-learning | 0 | 0 | 0 |
| Dyna-Q | 0 | **669.664** | 206.806 |
| Prioritized Sweeping | 0 | **667.003** | 464.476 |
| DQN | −1.326.663 | −1.326.663 | −3.183.845 |
| Double DQN | −2.647.290 | −2.647.290 | −1.593.501 |

<a id="r3-permanente"></a>
### R3 · Desempate económico permanente

**Configuración.** Los tres modelos tabulares usan `cone_tie_break: economic` de forma predeterminada en modo `cone`. La alternativa `random` reproduce el desempate anterior, también para repetir experimentos históricos. La opción queda registrada con los hiperparámetros. Los modos `train` y `experiments` la aplican durante la explotación en entrenamiento y en ambas evaluaciones. Las acciones de cursor y las redes mantienen sus reglas.

**Cómo funciona R3.** Antes, si dos extracciones tenían la misma Q, el agente sorteaba cuál ejecutar. En el piloto, cuando el desempate recae en una extracción, se elige entre las de mayor valor neto estimado del cono pendiente. Por ejemplo, si dos acciones tienen Q = 0 y costos netos estimados de 100.000 y 300.000, el agente puede probar primero la de menor costo durante el entrenamiento. La exploración aleatoria sigue disponible. En `stop_policy`, STOP conserva la prioridad si ninguna Q supera cero. En el entrenamiento y en `policy` se mantiene el sorteo entre máximos para decidir si se extrae, se avanza o se para. Solo las extracciones empatadas compiten por el valor neto de los bloques pendientes, sin volver a cobrar ni pagar los ya extraídos. Si persiste el empate económico, se resuelve al azar.

**Cómo interpretar las diferencias.** En entrenamiento fijo, la capacidad siempre vale 108 y añadirla a la clave de la tabla no separa estados. El desempate cambia qué trayectorias descubre el agente y también puede intervenir al evaluar acciones con Q positiva empatada. El piloto no separó esos dos efectos. En el caso nominal los valores estimados coinciden con los realizados, por lo que el resultado refleja tanto la ayuda económica como el aprendizaje. Dyna-Q y Prioritized Sweeping alcanzaron el 94,93 % y el 94,55 % del óptimo nominal, respectivamente. Q-learning siguió sin extraer. Las redes conservaron sus resultados con entrenamiento fijo.

En 495 bloques sin límite, los tres tabulares pasaron de 0 a 835.842 con entrenamiento fijo. En 105 bloques los cinco modelos ya alcanzaban 336.000 y mantuvieron ese valor.

**Verificación de la integración.** Con los YAML de los tres tabulares, las semillas 0–2 y las tres instancias nominales se repitieron 27 entrenamientos de 20.000 transiciones. Los 540 recorridos finales con prioridad de STOP coincidieron con el piloto fijo en VAN, bloques, orden y períodos. También coincidieron los conteos de episodios y actualizaciones. La suite pasó 162 pruebas, incluidas siete de desempate. Una ejecución corta de `experiments` verificó que `report.json` y `checkpoint.json` registran tanto `economic` como `random`.

**Qué se puede simplificar.** Para informar únicamente el rendimiento nominal basta la tabla anterior. Las pruebas de ±5 %, ±10 % y ±20 % se hicieron después de congelar la política y no alteran el VAN nominal. Se conservan en la tabla completa para mostrar la sensibilidad a la incertidumbre. Eliminar la variación durante el entrenamiento sí cambia la política y exige distinguir los resultados fijos de los variables.

### Riesgo y transferencia en 495 bloques, dos períodos y ±20 %

Resultados del entrenamiento variable. La desviación y el percentil 5 describen los 60 recorridos de cada fila. Un percentil 5 de cero es compatible con una pérdida aislada.

| Modelo | Rentables | Vacíos | Pérdidas | Desv. estándar | Percentil 5 | VAN medio dentro de 98–118 | VAN medio fuera |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 0 | 60 | 0 | 0 | 0 | 0 | 0 |
| Dyna-Q | 14 | 45 | 1 | 263.886 | 0 | 216.075 | 0 |
| Prioritized Sweeping | 20 | 39 | 1 | 357.725 | 0 | 392.442 | 0 |
| DQN | 15 | 0 | 45 | 3.398.362 | −8.921.462 | −2.706.806 | −3.410.603 |
| Double DQN | 21 | 0 | 39 | 2.661.427 | −7.177.289 | −1.650.198 | −2.413.981 |

**Efecto de la capacidad.** El entrenamiento variable cubría capacidades posibles de 98 a 118. En ±20 %, once sorteos quedaron dentro y nueve fuera, con 33 y 27 recorridos respectivamente por modelo. Cada tabular dejó vacíos los 27 recorridos fuera del rango. Una capacidad nueva genera una clave sin valores aprendidos, todas las Q empiezan en cero y STOP gana. Con entrenamiento fijo, solo se conoce 108. Ninguno de los 60 sorteos no nominales de capacidad coincidió con 108, lo que explica la abstención completa del control tabular en esos niveles. Es una consecuencia de representar la capacidad exacta en la tabla.

**Efecto económico aislado.** Se revalorizaron los planes nominales con los mismos sorteos económicos de ±20 % y capacidad fija de 108. Dyna-Q y Prioritized Sweeping de entrenamiento fijo conservaron medias de 478.832 y 482.041. Al variar solo capacidad y valorar los planes elegidos a precios nominales, ambos quedaron en cero. Para Prioritized Sweeping de entrenamiento variable, las medias fueron 281.574 con variación exclusivamente económica y 166.931 con variación exclusiva de capacidad. Los efectos no son aditivos. Esta separación es posible porque los agentes congelados no incorporan el historial de recompensas al estado. Con igual capacidad y desempates, los planes coincidieron al variar solo los valores ocultos.

### Conclusiones por cambio

- **R1.** Separar estimación y realización permitió medir pérdidas aun con un buen plan nominal. En 495 sin límite cada tabular sufrió tres pérdidas de 60 a ±20 %, correspondientes al mismo escenario repetido en tres semillas. Los factores preservan el signo de cada bloque y usan el CSV como centro exacto. El ensayo sigue siendo favorable a las estimaciones.
- **R2.** El entrenamiento variable amplió las capacidades en las que los tabulares pudieron actuar, con menor rendimiento en 108. En las redes redujo las pérdidas medias bajo ±20 % en dos períodos, aunque sus VAN medios siguieron negativos. Sin límite de capacidad ambas redes empeoraron en promedio.
- **R3.** El desempate económico se incorpora como regla predeterminada para conos. La mejora nominal ya aparece con entrenamiento fijo. La regla requiere estimaciones disponibles antes de decidir y el desempeño en terreno aún requiere validación.
- **R4.** Prioritized Sweeping obtuvo la mayor media bajo las tres perturbaciones de dos períodos, pero se abstuvo en el 65 % de los recorridos a ±20 %. El promedio positivo no demuestra generalización a capacidades inéditas. Las redes sí actuaron fuera del rango y perdieron dinero en promedio.

**Conclusión del piloto.** R1–R4 es la referencia para la evaluación bajo incertidumbre. De este piloto se integró el desempate de R3. Los comandos habituales no generan los escenarios de incertidumbre de R1–R4. El principal límite para los tabulares es ahora la dependencia de una clave exacta de capacidad. Para una aplicación operacional también faltan observaciones que cambien durante el turno. El piloto mantiene la geometría, desconoce correlaciones espaciales, no separa ley y costos, no simula fallas o flotas ni mide latencia. Las tres semillas y las veinte realizaciones por nivel permiten detectar estos comportamientos, sin certificar rendimiento en otra mina ni superioridad sobre una reoptimización MILP.

**Reproducción del piloto.** Las realizaciones se generaron con NumPy `default_rng`, semilla `[4501, semilla]` en entrenamiento y `[9876, nivel_porcentual, índice]` para las pruebas 0–19. Se sorteó primero la capacidad cuando correspondía y luego los factores en orden del CSV. Se usaron Python 3.12, NumPy 2.5.5 y scikit-learn 1.10.0, con un hilo por biblioteca numérica. Los programas y recorridos individuales son artefactos locales del experimento.

> **R5 es opcional.** La agrupación de capacidades y el ajuste de hiperparámetros se estudiaron por separado. Quedan fuera de los resultados finales y de la configuración de referencia.

<a id="nominal-10"></a>
## 13. Validación nominal final con diez semillas

El objetivo es medir el rendimiento después de integrar el desempate económico de R3. Esta sección sustituye las cifras nominales de tres semillas como referencia para ejecutar el proyecto. La [sección 12](#r1-r4) conserva el estudio de incertidumbre con su muestra original. Las semillas 0–2 también están en esta validación, por lo que no se deben sumar ambos estudios.

### Protocolo y lectura

- Se entrenaron desde cero los cinco modelos en tres escenarios con las semillas 0–9. Cada uno de los 150 entrenamientos recibió 20.000 transiciones, para un total de 3.000.000. Todos usaron acciones de cono, ε constante de 0,30 y γ de 1. Los tabulares usaron `cone_tie_break: economic`, las redes diez atributos y 1.000 pasos de calentamiento.
- Se usaron los estimadores y `fit_seeds` del repositorio, en procesos independientes por combinación. La solución del cliente quedó fuera de las entradas. Se verificaron las precedencias, la capacidad y el VAN de los planes entregados y de los recorridos finales. La optimización temporal O1 quedó fuera de todas las cifras.
- **Entrega** es la media del mejor plan conservado por semilla, incluido el plan vacío. Se lee en `score_mean`. **Política** es la media de los recorridos finales sin explorar, con el desempate normal, registrada en `policy_final_mean`. **Política STOP** da preferencia a detenerse cuando ninguna acción tiene Q positiva. Una Q positiva equivocada puede llevar a pérdidas.
- En cada evaluación se promediaron 20 recorridos por semilla y después las diez medias. La desviación estándar muestral mide variación entre esas diez medias de política STOP. Los 200 recorridos de una fila comparten diez modelos entrenados. Los planes vacíos se cuentan explícitamente.
- En tabulares se utilizó `stop_policy_mean`. En las redes se repitió la evaluación de los mismos pesos con prioridad de STOP ante Q máxima igual a cero. En esa versión, el comando habitual solo informaba `policy_final_mean` para estas redes. En los 1.200 recorridos de las redes con prioridad de STOP se obtuvieron los mismos planes y VAN que en sus pares ordinarios.

### Datos y reproducción

Se preparó cada libro por separado con `tools.prepare_blocks`, orientación `z-max` y columnas `ID=id X=x Y=y Z=z Valor=value`. Git excluye los archivos del cliente. Los nombres de origen y sus huellas SHA-256 permiten comprobar la identidad de los datos sin publicarlos.

| Escenario | Libro de origen | Hoja | SHA-256 del libro |
|---|---|---|---|
| 105 | `Bloques105_SinRestricción.xlsx` | 105 Bloques | `60f7b45b25245fda551112f74b174428aef5c2040e4fc5ebe95e913155528aa6` |
| 495 sin límite | `Bloques495_SinRestricción.xlsx` | 495 Bloques | `26fdcee4dfcc50c9a4b37973be83a40d968128761ca6bec31a102ff48857e4be` |
| 495 en dos períodos | `Bloques495_2Períodos.xlsx` | 495 Bloques | `2bd9bc6f8045d2ca18770f05fdabb40b41d9221e2b1e602cea7a09d49565a6f0` |

| CSV de bloques | SHA-256 después de la conversión |
|---|---|
| 105 | `c404f5fc5d3e2d0bb32842dcf34f22e6bdeb0ff799ae6f1d224a3cdde28f48f3` |
| 495, ambos libros | `a5021120248c1195ce0cc7de7452ec33c67756d7ee803df96c7a04e28b80e1de` |

Los dos libros de 495 producen los mismos bloques. La diferencia está en los parámetros del problema. Los casos sin límite conservan las precedencias y usan un período, descuento cero y capacidad `null`. El caso de dos períodos usa 108 bloques por período y descuento del 8 %. MILP certificó respectivamente 336.000, 835.842 y 705.436,52 con brecha cero.

Para repetir el ensayo, copiar la carpeta `configs/` completa para conservar los YAML de los modelos. En cada copia, apuntar `data` al CSV correspondiente, usar `solution: null` y ajustar `problem` según el escenario. Conservar las semillas 0–9. Ejecutar `python main.py experiments --config RUTA/config.yml` y `python main.py milp --config RUTA/config.yml`. Comparar las medias sin redondear antes de presentar las cifras.

La ejecución utilizó Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, pandas 3.1.2, openpyxl 3.1.5 y PyYAML 6.0.5, con un hilo por biblioteca numérica. La huella `source_sha256` de `code_provenance()` fue `e4da9cb6b78450c06ef517ddeba174709809f86ea29f1111f08bfb6dc8de4707`.

### VAN nominal de los cinco modelos

Las últimas tres columnas corresponden a la política con prioridad de STOP. Los valores se redondean después de calcular los promedios.

| Mina | Modelo | Entrega | Política | Política STOP | Desv. STOP | Rentables | Vacíos | Pérdidas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | Q-learning | 336.000 | 336.000 | 336.000 | 0 | 200 | 0 | 0 |
| 105 | Dyna-Q | 336.000 | 336.000 | 336.000 | 0 | 200 | 0 | 0 |
| 105 | Prioritized Sweeping | 336.000 | 336.000 | 336.000 | 0 | 200 | 0 | 0 |
| 105 | DQN | 336.000 | 336.000 | 336.000 | 0 | 200 | 0 | 0 |
| 105 | Double DQN | 336.000 | 332.000 | 332.000 | 12.649 | 200 | 0 | 0 |
| 495 sin límite | Q-learning | 835.842 | 835.842 | 835.842 | 0 | 200 | 0 | 0 |
| 495 sin límite | Dyna-Q | 835.842 | −2.864.298 | 835.842 | 0 | 200 | 0 | 0 |
| 495 sin límite | Prioritized Sweeping | 835.842 | −3.069.802 | 835.842 | 0 | 200 | 0 | 0 |
| 495 sin límite | DQN | 835.842 | −5.737.045 | −5.737.045 | 6.673.929 | 92 | 0 | 108 |
| 495 sin límite | Double DQN | 835.842 | −3.704.604 | −3.704.604 | 6.279.013 | 120 | 0 | 80 |
| 495 en dos períodos | Q-learning | 666.497 | −873.740 | 46.782 | 147.939 | 20 | 180 | 0 |
| 495 en dos períodos | Dyna-Q | 666.319 | −7.714.945 | 661.408 | 17.805 | 200 | 0 | 0 |
| 495 en dos períodos | Prioritized Sweeping | 664.303 | −6.665.006 | 664.303 | 13.335 | 200 | 0 | 0 |
| 495 en dos períodos | DQN | 623.373 | −5.773.557 | −5.773.557 | 5.299.980 | 55 | 0 | 145 |
| 495 en dos períodos | Double DQN | 634.610 | −5.089.675 | −5.089.675 | 4.784.136 | 60 | 0 | 140 |

### VAN medio con STOP por semilla en 495 bloques y dos períodos

| Semilla | Q-learning | Dyna-Q | Prioritized Sweeping | DQN | Double DQN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 669.664 | 669.664 | −4.519.054 | −6.068.020 |
| 1 | 0 | 669.664 | 661.682 | 307.587 | −2.465.140 |
| 2 | 0 | 669.664 | 669.664 | 231.479 | 591.290 |
| 3 | 0 | 669.664 | 669.664 | −2.349.874 | 491.277 |
| 4 | 0 | 669.664 | 669.664 | −11.421.197 | −11.323.833 |
| 5 | 0 | 636.357 | 628.202 | −11.726.788 | −9.135.695 |
| 6 | 0 | 669.664 | 674.521 | −11.832.483 | −11.460.990 |
| 7 | 467.823 | 669.664 | 669.664 | −10.974.964 | −7.642.962 |
| 8 | 0 | 669.664 | 669.664 | 171.775 | 564.048 |
| 9 | 0 | 620.417 | 660.643 | −5.622.052 | −4.446.724 |

**¿Qué pasó con 669.664?** Es el VAN redondeado de Dyna-Q en las tres semillas del piloto y en ocho de las diez semillas del cierre. La semilla 5 obtuvo 636.357 y la 9 obtuvo 620.417. La media definitiva es **661.408** (93,76 % del óptimo). En la semilla 0, el primer período consumió los 108 bloques disponibles con un flujo de −1.407.566. Los 24 bloques del segundo aportaron 2.243.408 antes del descuento. El VAN fue −1.407.566 + 2.243.408 / 1,08 = 669.663,63.

**Resultado principal.** Prioritized Sweeping obtuvo la mayor media de política con STOP, **664.303** (94,17 % del óptimo). Dyna-Q y Prioritized Sweeping registraron 200 recorridos rentables cada uno. La diferencia media entre ellos fue 2.895 y es pequeña frente a la variabilidad entre semillas. La comparación describe esta ejecución sin establecer superioridad general.

**Entrega y ejecución.** Q-learning guardó los planes de mayor VAN medio en dos períodos (666.497), pero su política con STOP solo extrajo en la semilla 7. Los otros 180 recorridos quedaron vacíos. En las redes hubo entregas rentables y pérdidas medias al ejecutar la política. Con 105 bloques, Double DQN alcanzó el óptimo en nueve semillas y obtuvo 296.000 en la restante. Sin límite de capacidad en 495, los tres tabulares alcanzaron el óptimo con STOP en las diez semillas.

**Verificación.** Se releyeron los 150 CSV de entrega y los planes de los 6.000 recorridos finales (3.000 ordinarios y 3.000 con prioridad de STOP). Todos fueron factibles y sus VAN recalculados coincidieron con los registros. Los 540 VAN nominales tabulares con STOP de las semillas 0–2 coincidieron con la integración de R3. La evaluación usa valores nominales conocidos en la misma instancia de entrenamiento. La prueba de incertidumbre sigue limitada a las tres semillas del piloto.

## Integración de la evaluación con STOP después del cierre nominal

**Problema.** En el cierre se evaluaron las redes con prioridad de STOP por separado.
Los tabulares ya registraban ambas políticas, pero el monitor elegía los pesos según la
media ordinaria. Recuperar ese checkpoint y activar STOP podía producir un VAN distinto
del publicado para la política final.

**Cambio.** En `train` y `experiments`, los cinco modelos usan el mismo `PolicyMonitor`.
Cada evaluación compara ambas reglas sobre los mismos pesos, con un simulador separado
del entrenamiento y semillas de evaluación emparejadas. La prioridad de STOP solo
resuelve empates con el valor cero de detenerse. Una acción con Q positiva sigue siendo
elegible aunque su recompensa inmediata sea negativa. El VAN conserva las pérdidas.
El reporte calcula las métricas de visitas y reutilización únicamente para los tabulares.

| Pregunta | Media entre semillas | Evidencia por semilla |
|---|---|---|
| ¿Qué plan entrega el entrenamiento? | `score_mean` | `best_observed.csv` |
| ¿Cómo terminó la política ordinaria? | `policy_final_mean` | `training.json → policy_rollouts` |
| ¿Cómo terminó la política con STOP? | `stop_policy_mean` | `training.json → stop_policy_rollouts` |
| ¿Qué pesos tuvieron la mejor media ordinaria? | `policy_checkpoint_mean` | `checkpoint.json` |
| ¿Qué pesos tuvieron la mejor media con STOP? | `stop_policy_checkpoint_mean` | `checkpoint_stop.json` |

Cada checkpoint conserva la primera evaluación que alcanzó su máximo por semilla.
`stop_policy_best.csv` contiene un único recorrido de la evaluación final con STOP.
Para reproducir la media se necesitan todos los recorridos. Los conteos históricos
`policy_matches` y la curva de política en `training.svg` siguen usando la regla ordinaria.

**Comprobación puntual.** Se ejecutó `main.py experiments` con 495 bloques, dos períodos,
semilla 6, 20.000 transiciones por modelo y sin plan de referencia. Frente al registro
nominal coincidieron los cinco VAN entregados, los diagnósticos de entrenamiento y los
200 recorridos finales en VAN, bloques, orden y períodos (20 por regla y modelo).
En Dyna-Q, el checkpoint ordinario se eligió en la transición 8.000 y con STOP daba 0.
El checkpoint específico de STOP se eligió en la 12.000 y alcanzó 669.663,63, valor que
también se mantuvo al terminar en la 20.000.

**Conclusión.** La corrección permite recuperar pesos según el criterio que se quiere
ejecutar. La comparación nominal sigue usando la política final con STOP. Elegir el mejor
checkpoint introduce sesgo de selección. Esta verificación puntual conserva la tabla
histórica de diez semillas y deja fuera los pilotos descartados y el ajuste de hiperparámetros.

## Tiempo de cómputo como KPI

**Fundamento.** Dos modelos con el mismo número de transiciones pueden consumir tiempos
distintos por planificación, actualizaciones neuronales o evaluación. El costo de entrenar
y el de generar un plan responden a preguntas diferentes.

**Implementación.** `train` y `experiments` reutilizan el cronómetro de `fit_seeds` para
reportar `fit_seconds_mean`, `fit_seconds_std` y `fit_seconds_total`. El monitor cronometra
los recorridos con STOP que ya ejecuta. Divide el tiempo del último lote por su cantidad
de recorridos y el reporte promedia ese valor entre semillas en `stop_rollout_seconds_mean`.
El tiempo por plan incluye simulación y validación y forma parte del ajuste. Los archivos
de política y los criterios de selección se mantienen independientes del reloj.

**Conclusión.** La comparación combina VAN, frecuencia de planes vacíos y tiempo
transcurrido en el equipo de prueba. Una política que detiene la extracción de inmediato
puede ser rápida y aportar un VAN nulo. La duración por plan tampoco mide la latencia de
una decisión individual en terreno. El cierre histórico conserva sus resultados originales.

<a id="cierre-pipeline"></a>
## 14. Resultados finales del pipeline con tiempos de cómputo

El 17 de diciembre de 2026 se repitió la comparación de la [sección 13](#nominal-10) con `main.py experiments` y la evaluación STOP integrada. El resultado económico se reprodujo en los tres escenarios. La nueva ejecución aporta tiempos para los cinco modelos. Las dos ejecuciones comparten las mismas semillas y no constituyen muestras independientes.

**Resultado principal.** En 495 bloques y dos períodos, Prioritized Sweeping obtuvo el mayor VAN medio de política con STOP (664.303) y tardó 20,68 s por ajuste. Dyna-Q obtuvo 661.408 y tardó 27,10 s. Dyna-Q generó el plan con STOP en menos tiempo (6,36 frente a 8,95 ms). La diferencia de VAN es pequeña respecto a la variación entre semillas. Q-learning entregó el mejor plan medio observado durante el entrenamiento (666.497), pero al ejecutar su política con STOP dejó vacíos 180 de 200 recorridos. Esa frecuencia explica en parte su bajo tiempo por plan.

### Cómo leer las tablas

- **Entrega** es el VAN medio del mejor plan observado por semilla (`score_mean`). **STOP** es el VAN medio de la política al terminar el entrenamiento (`stop_policy_mean`), incluidos los planes vacíos y las pérdidas. Se excluyen la selección del mejor checkpoint, O1 y R5.
- **Brecha** se calcula por separado para cada VAN mediante `100 × (óptimo − VAN) / |óptimo|`. Una pérdida produce una brecha mayor al 100 % en estos casos. Se usaron valores sin redondear y la función `gap_percent` del proyecto. El campo `gap_percent_mean` del pipeline compara la entrega con la referencia suministrada. En los dos casos sin referencia se calculó la brecha de la tabla a partir del certificado MILP.
- **Ajuste** indica media ± desviación estándar muestral de los segundos de `fit` entre diez semillas, con las evaluaciones periódicas incluidas. **ms/plan** mide la simulación y validación de un recorrido completo de la política STOP final. Es parte del ajuste. **Total** incluye los diez ajustes, la entrega y los archivos del modelo, medidos por `seconds` en `summary.csv`.

### 105 bloques sin límite

MILP certificó **336.000** con brecha de resolución cero. Se usó un período, descuento cero y capacidad ilimitada, con las precedencias originales y sin plan de referencia externo.

| Modelo | Entrega | Brecha entrega | STOP | Brecha STOP | Ajuste (s) | ms/plan | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 336.000 | 0,00 % | 336.000 | 0,00 % | 1,52 ± 0,02 | 0,23 | 15,96 |
| Dyna-Q | 336.000 | 0,00 % | 336.000 | 0,00 % | 5,70 ± 0,11 | 0,24 | 57,90 |
| Prioritized Sweeping | 336.000 | 0,00 % | 336.000 | 0,00 % | 1,90 ± 0,05 | 0,25 | 20,05 |
| DQN | 336.000 | 0,00 % | 336.000 | 0,00 % | 10,70 ± 0,12 | 5,12 | 107,19 |
| Double DQN | 336.000 | 0,00 % | 332.000 | 1,19 % | 12,83 ± 0,89 | 3,61 | 128,45 |

Los cinco modelos entregaron planes óptimos. Double DQN fue el único cuya media de política quedó por debajo del óptimo.

### 495 bloques sin límite

MILP certificó **835.842** con brecha de resolución cero. Se usó un período, descuento cero y capacidad ilimitada, con las precedencias originales y sin plan de referencia externo.

| Modelo | Entrega | Brecha entrega | STOP | Brecha STOP | Ajuste (s) | ms/plan | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 835.842 | 0,00 % | 835.842 | 0,00 % | 6,98 ± 0,45 | 1,66 | 84,19 |
| Dyna-Q | 835.842 | 0,00 % | 835.842 | 0,00 % | 25,37 ± 9,44 | 5,64 | 272,96 |
| Prioritized Sweeping | 835.842 | 0,00 % | 835.842 | 0,00 % | 19,31 ± 7,20 | 5,74 | 214,78 |
| DQN | 835.842 | 0,00 % | −5.737.045 | 786,38 % | 19,83 ± 1,25 | 28,10 | 198,68 |
| Double DQN | 835.842 | 0,00 % | −3.704.604 | 543,22 % | 26,10 ± 3,93 | 28,54 | 261,34 |

Los cinco modelos encontraron un plan óptimo en cada semilla. Solo los tres tabulares reprodujeron el óptimo en todos los recorridos con STOP.

### 495 bloques en dos períodos

MILP certificó **705.436,52** con brecha de resolución cero. La referencia del cliente fue factible y coincidió con el óptimo. Se verificó después de entrenar. Usó 107 y 25 bloques respectivamente, con capacidad de 108 por período y descuento del 8 %.

| Modelo | Entrega | Brecha entrega | STOP | Brecha STOP | Ajuste (s) | ms/plan | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-learning | 666.497 | 5,52 % | 46.782 | 93,37 % | 11,14 ± 0,29 | 1,24 | 123,31 |
| Dyna-Q | 666.319 | 5,55 % | 661.408 | 6,24 % | 27,10 ± 2,49 | 6,36 | 284,50 |
| Prioritized Sweeping | 664.303 | 5,83 % | 664.303 | 5,83 % | 20,68 ± 6,64 | 8,95 | 221,05 |
| DQN | 623.373 | 11,63 % | −5.773.557 | 918,44 % | 20,18 ± 1,19 | 29,82 | 202,20 |
| Double DQN | 634.610 | 10,04 % | −5.089.675 | 821,49 % | 24,35 ± 0,60 | 28,21 | 243,84 |

DQN y Double DQN conservaron planes rentables, pero sus políticas con STOP tuvieron pérdidas en 145 y 140 de los 200 recorridos, respectivamente. STOP no revierte las pérdidas acumuladas.

### Ejecución y trazabilidad

Se ejecutaron en serie 150 entrenamientos de 20.000 transiciones, tres millones en total. Se usaron las semillas 0–9, 20 recorridos finales por regla y semilla, y los cinco YAML de modelos de `configs/` sin ajustes. El caso de dos períodos usó `configs/config.yml` con la solución del cliente. Para los otros casos se copiaron los YAML y se cambiaron únicamente los datos, el nombre, la referencia y las condiciones del escenario. Se ejecutó `main.py milp` con la configuración de cada caso.

Se verificaron la factibilidad y el VAN de los 150 planes entregados y 6.000 recorridos finales. Los VAN de entrega coincidieron con el cierre anterior y los 6.000 recorridos reprodujeron VAN, bloques, orden y períodos. Las medias de VAN y los tiempos se contrastaron entre los reportes individuales y los resúmenes JSON y CSV.

El entorno fue macOS 27.2.1 arm64, Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1 y scikit-learn 1.10.0, con un hilo por biblioteca numérica. Los reportes registraron `c53534f` con cambios locales y la misma huella de código `15d9850b7b6959cb79f7ed32349806bdc45f49d6641c55daff5d8be83aaaf90e`.

**Límite de la comparación temporal.** El equipo entró en reposo durante parte del ensayo. Se informan los tiempos originales de `perf_counter()`, que en este equipo excluyeron intervalos de suspensión. Los totales difieren de la duración de calendario. Los tiempos orientan sobre el costo en esta ejecución y pueden variar con la carga y las condiciones del equipo.

Los directorios siguientes son locales y están excluidos de Git. En cada carpeta de experimentos se conservan `summary.csv`, `summary.json` y los reportes por modelo. Cada certificado se encuentra en el correspondiente `report.json` de MILP.

| Escenario | Experimentos | Certificado |
|---|---|---|
| 105 bloques sin límite | `artifacts/experiments/2026-12-17_14-38_experiments_nominal_105` | `artifacts/milp/2026-12-17_14-38_milp_nominal_105` |
| 495 bloques sin límite | `artifacts/experiments/2026-12-17_14-44_experiments_nominal_495` | `artifacts/milp/2026-12-17_14-44_milp_nominal_495` |
| 495 bloques en dos períodos | `artifacts/experiments/2026-12-17_13-57_experiments` | `artifacts/milp/2026-12-17_14-38_milp` |

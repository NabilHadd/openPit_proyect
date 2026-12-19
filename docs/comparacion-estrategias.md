# Comparación con búsqueda aleatoria y Greedy

**Pregunta del cliente.** ¿Qué aporta el aprendizaje por refuerzo frente a buscar al azar o elegir siempre la mejor extracción inmediata? El análisis distingue el plan conservado durante la búsqueda y la ejecución directa de una estrategia. Los resultados de RL provienen del cierre nominal de diez semillas. Consulta la [referencia técnica](referencia.md#cómo-leer-los-resultados) para interpretar los indicadores.

## Reglas de decisión e integración

- **B1 · Random Search.** En cada paso sortea uniformemente entre las acciones legales, incluidos STOP y el avance de período si está disponible. La selección ignora los valores económicos. Tras terminar un episodio, vuelve al estado inicial hasta consumir 20.000 transiciones por semilla. Conserva el prefijo con mayor VAN, partiendo del plan vacío. El presupuesto cuenta también las decisiones de detenerse y avanzar. **Conclusión.** Esta estrategia mide el valor de probar muchas secuencias sin aprender de ellas. Es distinta de la búsqueda de hiperparámetros.
- **B2 · Greedy.** Selecciona el cono factible de mayor valor neto estrictamente positivo. El descuento es común a todas las alternativas del período. En empate conserva el primer máximo en el orden del entorno. Si no hay ganancia inmediata y ya se consumió capacidad, avanza si existe otro período. En los demás casos se detiene. **Conclusión.** Permite saber cuándo basta una regla económica inmediata. R3 comparte la valoración del cono pendiente, pero solo la aplica entre extracciones empatadas en Q.
- **B3 · Pipeline.** Ambos estimadores se registran con `@register` y comparten `MineEstimator`, `MineEnv`, `fit_seeds`, la traza de mejoras, el verificador y el reporte del proyecto. La configuración principal conserva Q-learning para `train` y habilita los siete métodos en `experiments`. La configuración alternativa `configs/cone/` conserva su comparación de cinco modelos. **Conclusión.** La comparación se ejecuta desde el mismo comando sin scripts de entrenamiento adicionales.
- **B4 · KPI.** La entrega usa `score_mean` en los siete métodos. El VAN directo usa `policy_final_mean` en estrategias fijas y `stop_policy_mean` en RL. Random Search realiza 20 recorridos independientes por semilla con otro flujo aleatorio. Greedy usa una semilla en `experiments`, una trayectoria de búsqueda y una repetición directa para medir tiempo. Los recorridos de evaluación quedan fuera del presupuesto y conservan las pérdidas. Los campos de checkpoints y de evaluación adicional con STOP quedan vacíos para las reglas fijas. **Conclusión.** Los campos vacíos indican métricas que no corresponden. Un VAN cero sí es un resultado económico.

## Resultados de los siete métodos

Las brechas se calculan sobre los valores sin redondear con `gap_percent` frente al óptimo MILP de cada escenario. Un 100 % equivale al VAN cero. Los segundos de ajuste incluyen búsqueda o aprendizaje y sus respectivas evaluaciones. Las reglas fijas solo se evalúan al final. El tiempo por plan corresponde a `policy_rollout_seconds_mean` en las reglas fijas y `stop_rollout_seconds_mean` en RL, convertido a milisegundos. Los tiempos proceden de corridas separadas y son orientativos. El equipo entró en reposo durante parte del ensayo de RL y el cronómetro excluyó intervalos de suspensión. Greedy tiene una sola medición por caso.

### 105 bloques · óptimo certificado de 336.000,00

| Método | VAN entrega | Brecha entrega | VAN directo | Brecha directa | s por ajuste | ms por plan |
|---|---:|---:|---:|---:|---:|---:|
| Random Search | 336.000 | 0,00 % | 202.430 | 39,75 % | 0,40503 | 0,232 |
| Greedy | 336.000 | 0,00 % | 336.000 | 0,00 % | 0,00068 | 0,162 |
| Q-learning | 336.000 | 0,00 % | 336.000 | 0,00 % | 1,51948 | 0,232 |
| Dyna-Q | 336.000 | 0,00 % | 336.000 | 0,00 % | 5,70187 | 0,241 |
| Prioritized Sweeping | 336.000 | 0,00 % | 336.000 | 0,00 % | 1,89935 | 0,246 |
| DQN | 336.000 | 0,00 % | 336.000 | 0,00 % | 10,70305 | 5,118 |
| Double DQN | 336.000 | 0,00 % | 332.000 | 1,19 % | 12,82545 | 3,608 |

### 495 sin límite · óptimo certificado de 835.842,00

| Método | VAN entrega | Brecha entrega | VAN directo | Brecha directa | s por ajuste | ms por plan |
|---|---:|---:|---:|---:|---:|---:|
| Random Search | 0 | 100,00 % | −15.343.108 | 1.935,65 % | 1,97036 | 2,003 |
| Greedy | 0 | 100,00 % | 0 | 100,00 % | 0,00531 | 0,634 |
| Q-learning | 835.842 | 0,00 % | 835.842 | 0,00 % | 6,97739 | 1,665 |
| Dyna-Q | 835.842 | 0,00 % | 835.842 | 0,00 % | 25,37093 | 5,639 |
| Prioritized Sweeping | 835.842 | 0,00 % | 835.842 | 0,00 % | 19,31403 | 5,743 |
| DQN | 835.842 | 0,00 % | −5.737.045 | 786,38 % | 19,83181 | 28,103 |
| Double DQN | 835.842 | 0,00 % | −3.704.604 | 543,22 % | 26,10116 | 28,535 |

### 495 en dos períodos · óptimo certificado de 705.436,52

| Método | VAN entrega | Brecha entrega | VAN directo | Brecha directa | s por ajuste | ms por plan |
|---|---:|---:|---:|---:|---:|---:|
| Random Search | 0 | 100,00 % | −13.240.785 | 1.976,96 % | 4,39389 | 4,410 |
| Greedy | 0 | 100,00 % | 0 | 100,00 % | 0,00595 | 1,007 |
| Q-learning | 666.497 | 5,52 % | 46.782 | 93,37 % | 11,13607 | 1,238 |
| Dyna-Q | 666.319 | 5,55 % | 661.408 | 6,24 % | 27,10415 | 6,356 |
| Prioritized Sweeping | 664.303 | 5,83 % | 664.303 | 5,83 % | 20,68409 | 8,948 |
| DQN | 623.373 | 11,63 % | −5.773.557 | 918,44 % | 20,18451 | 29,821 |
| Double DQN | 634.610 | 10,04 % | −5.089.675 | 821,49 % | 24,35050 | 28,206 |

## Verificación y conclusiones

**B5 · Integridad.** Pasaron las 174 pruebas, incluida una ejecución conjunta de los siete métodos sobre datos sintéticos. Se verificaron los 33 planes entregados y los 603 recorridos directos nuevos, con sus precedencias, capacidades y VAN. Se contrastaron los resúmenes CSV y JSON y se reprodujeron los indicadores de política de los 15 reportes de RL con el agregador actualizado. **Conclusión.** El reporte conserva los KPI anteriores y distingue los recorridos directos de las dos estrategias.

**B6 · Reproducción.** Se usó `python main.py experiments --config RUTA/config.yml` por escenario con `experiments: [random_search, greedy]` y los dos YAML individuales. Se conservaron las semillas 0–9, las huellas de datos, el entorno, la referencia y los parámetros físicos de cada caso del cierre nominal. Los YAML individuales de RL coincidieron byte a byte con los archivados. Se reutilizaron sus cifras y certificados sin repetir los 150 entrenamientos. Los reportes nuevos quedaron en `artifacts/experiments/2026-12-17_18-09_experiments_baselines_` con sufijos `105`, `495` y `495-2p`. Huella de código `c9e615758496986d14b06041549e5b117bce1e2fdf1ed822431917e1f7ee6c20`. **Conclusión.** La búsqueda aleatoria consumió 600.000 transiciones entre los tres escenarios. Greedy consumió 3, 1 y 1 pasos de búsqueda respectivamente.

**B7 · Interpretación.**

- En 105 bloques, 48 de las 53 extracciones iniciales eran positivas. Greedy obtuvo el óptimo en tres decisiones y Random Search lo encontró en las diez semillas. En ejecución directa, 196 de los 200 recorridos aleatorios fueron rentables y cuatro quedaron vacíos. No hay una mejora de VAN de RL sobre Greedy en este escenario.
- En 495 bloques, el mejor cono inicial valía −215.187 tanto sin límite (215 opciones) como con dos períodos (212 opciones). Greedy se detuvo de inmediato. En ambos casos Random Search entregó el plan cero en las diez semillas. De 200 recorridos aleatorios directos, hubo 198 pérdidas sin límite y 199 en dos períodos. El resto quedó vacío.
- En dos períodos, Prioritized Sweeping y Dyna-Q obtuvieron beneficios en todos sus recorridos con STOP. Q-learning dejó vacíos 180 de 200. Las redes encontraron planes rentables durante el entrenamiento pero su VAN directo medio quedó por debajo de Greedy. La comparación muestra el valor de considerar beneficios futuros en esta instancia. No permite atribuir toda la mejora al aprendizaje aislado de R3 ni demuestra transferencia a otra mina.

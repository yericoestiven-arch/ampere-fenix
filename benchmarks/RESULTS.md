# F106 · Proyecciones INT4 especializadas para SM87

Se probaron 240 configuraciones sobre pesos reales con 42 capas residentes. Por cada una de las 20 formas se evaluaron cuatro variantes y tres tamaños de bloque. Se comparó en GPU la salida bit a bit sobre una entrada sintética con la del kernel de referencia y se usó la mediana de cinco mediciones. Se conservaron variantes que mejoraron más del 1,5 % por forma. La selección de tuned.json se aplica sin repetir el ajuste al iniciar el chat. El núcleo duo procesa dos baldosas por iteración y stream mantiene un bucle simple. Ambos fijan K al compilar y usan lecturas de solo lectura para las escalas.

Se repitió la batería de F105 alternando grafos en una sola sesión CUDA. Control 36,518 t/s, F106 37,888 t/s, +3,75 %. Primer bloque 36,478 a 37,779 y segundo 36,548 a 37,970. Cuento 32,60, Python 39,46, cálculo 46,26, explicación 34,72, resumen largo 35,02 y búsqueda binaria 42,12 t/s. Coincidencia de 1207 IDs. Durante parte del ensayo se compiló en el host la siguiente variante. Posible interferencia de recursos compartidos. No medir el tiempo de compilación como generación.
# F105 · Atención lineal en memoria para Bolt E4B

El nuevo kernel mantiene la atención causal habitual. Aprovecha que las posiciones se almacenan de forma contigua con entrada y salida combinadas de hasta 6144 tokens. Se eliminan las operaciones de anillo, se carga la consulta en registros y se desenrolla el bucle de claves. Se conservan orden de acumulación, ventana local de 512 y profundidad de 42 capas. No usar este kernel con caché circular o verificación en árbol sin modificar el cálculo de posiciones.

Medición con una sola instancia CUDA en SM87, mismo binario de laboratorio y dos juegos de grafos alternados para F104 y F105. Calentamiento de 16 tokens. Se ejecutaron cuento, cola en Python, cálculo y explicación en ese orden. El segundo bloque incluyó búsqueda binaria, resumen largo y las cuatro primeras en orden inverso. Se alternó el orden de los motores por tarea. El resumen generó 55 tokens y las demás respuestas 128. La tasa es la suma de tokens posteriores al primero dividida por el tiempo acumulado de generación. El resultado se limita a estas entradas.

| Tarea | F104 t/s | F105 t/s |
|---|---:|---:|
| Cuento | 30,95 | 31,77 |
| Cola en Python | 37,21 | 38,04 |
| Cálculo | 42,87 | 44,23 |
| Explicación | 33,07 | 33,48 |
| Resumen largo | 29,73 | 34,56 |
| Búsqueda binaria | 38,31 | 40,37 |
| Agregado | 35,45 | 36,59 |

Bloques de 35,65 a 36,44 y de 35,29 a 36,71 t/s. Los 1207 IDs coincidieron. Tiempo al primer token del resumen de 5,389 a 4,970 s. Prueba de kernel con el chat detenido y el binario de F105 compilado: python benchmarks/attention105.py. Las 80 comparaciones GPU fueron idénticas bit a bit con datos sintéticos para las dos dimensiones de cabeza, 4 y 8 cabezas y posiciones hasta el final del búfer. Estos datos no establecen exactitud en tareas nuevas.
# Nemotron F102

Dos rondas con orden inverso y tres políticas intercaladas. Se conservan los casos de F101 y el mismo binario CUDA. Las tres políticas reprodujeron las diez secuencias de F100 (1134 IDs por política). Se descartó el primer intento interrumpido por protección térmica a 75,06 °C. La repetición esperó antes de cada consulta hasta 69,8 °C o 67,5 °C para el resumen largo. El enfriamiento se excluye del tiempo de generación.

| Política | Cuento | Python | Cálculo | Atención | Resumen largo | Total t/s |
|---|---:|---:|---:|---:|---:|---:|
| F101 | 29,02 | 36,51 | 41,25 | 30,89 | 30,13 | 33,38 |
| F102 adaptativa | 30,75 | 36,49 | 42,60 | 32,66 | 29,30 | 34,43 |
| Fija 20/48/56 % | 30,57 | 37,94 | 42,31 | 31,15 | 30,77 | 34,41 |

F102 alcanzó 34,434 y 34,428 t/s por ronda. Mejora del 3,15 % frente al control intercalado. La diferencia con la fija es demasiado pequeña para afirmar superioridad estadística. La política fija en este ensayo desactiva la puntuación adaptativa. Para validar otra ejecución guardar los JSON de cada versión y ejecutar python benchmarks/compare101.py --compare referencia.json candidato.json.
# Nemotron F101 en Jetson Orin Nano Super

Se agrupan los candidatos en la dimensión Y de la cuadrícula CUDA para preparar Q/K/V, atención, normalización, suma residual con normalización y GELU. La dependencia entre preparación y atención sigue en el mismo flujo. Las 42 capas se ejecutan en CUDA. Se mantiene INT4-G32 y la lectura de filas de entrada bajo demanda.

| Tarea | F100 t/s | F101 t/s |
|---|---:|---:|
| Cuento | 28,93 | 29,12 |
| Python | 35,42 | 36,65 |
| Cálculo | 39,56 | 41,34 |
| Atención | 30,95 | 31,35 |
| Resumen largo | 25,36 | 30,10 |
| Agregado | 32,27 | 33,56 |

Desde cada raíz con el chat detenido y un único motor, ejecutar `python benchmarks/compare101.py ../resultado.json` con un destino nuevo por versión. Se calienta con 16 tokens. Se repiten cinco entradas en orden inverso, hasta 128 tokens por respuesta. Se suman los tokens posteriores al primero y se divide por la suma de sus tiempos de generación. Las tasas individuales se redondean a dos decimales en el motor. La espera inicial del resumen pasó de 6,253 a 5,345 s de media. F100 se midió primero, por lo que puede haber efectos de caché y temperatura.

Las diez secuencias coincidieron con F100, 1134 IDs en total. No se midió exactitud universal, ni equivalencia con BF16.

## Verificación F100 en Jetson Orin Nano Super

Se recompilaron ambos motores SM87. Los dos binarios coincidieron por SHA-256 con las referencias instaladas. La prueba benchmarks/smoke.py generó el mismo encargo de escritura de 128 tokens en ambos modelos y regresó al inicial con una prueba corta.

| Motor | Tokens | Generación en tokens/s | Primer token en ms |
|---|---:|---:|---:|
| Nemotron | 128 | 26,92 | 231 |
| Gemma | 128 | 53,84 | 110 |
| Nemotron tras el cambio | 16 | 22,66 | 219 |

El cálculo del primer token comienza después de cargar los pesos. El cambio de motor añade varios segundos. Son pruebas funcionales de una corrida por modelo, sin evaluación de calidad ni garantía de velocidad media. La API respondió 400 al modelo desconocido y al límite de 2049, y 403 a una sesión inválida. Se mantuvo un único trabajador de inferencia.

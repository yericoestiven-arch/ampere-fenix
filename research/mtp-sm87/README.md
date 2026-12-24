# Ensayo MTP en Jetson Orin Nano Super

Las pruebas usan Nemotron Bolt E4B INT4-G32 con las 42 capas en CUDA y el asistente Gemma 4 de cuatro capas instalado en F102. Los pesos se mantienen fijos. Se procesa una secuencia a la vez. No se cargan dos modelos principales.

En una copia de laboratorio con config.json de F102, policy [33000,0,69000,1,60000,4,0] y sin el chat en marcha, compilar con python fenix.py build --model nemotron en una instalación limpia. Ejecutar python research/mtp-sm87/bench_lab.py resultados.json. El script reproduce F104. Las rutas del cargador se adaptaron al repositorio tras la medición. El archivo de salida contiene IDs, no debe publicarse. No usar el trabajador de ensayo como servidor.

Cada registro contiene índice de consulta, perfil, secuencia y métricas. stats incluye microsegundos del grafo del asistente con proyección, llamadas, propuestas y aceptaciones. Se cronometra el grafo con eventos CUDA tras la respuesta, promediando 32 repeticiones al contexto final. Por eso seconds incluye instrumentación y no se usa para la tasa. La tasa agregada divide la suma de tokens posteriores al primero por la suma de sus tiempos de generación. Las pausas térmicas ocurren fuera de las consultas.

El control 0 reproduce el algoritmo F102 en el mismo binario de laboratorio. El perfil 1 calcula el rango de cada centroide con un warp de 32 hilos, desempata por índice y corta al encontrar 32 mejores. F104 reutiliza además las filas de entrada al verificar. El perfil 2 de F103 reduce los umbrales a 15/52/62 % y exige 30 % para las propuestas posteriores. En F104 se aplica solo si la puntuación de aceptación reciente es positiva.

Se intercalaron los tres perfiles en diez consultas por perfil, seis entradas distintas. Criterio de activación fijado antes de completar las mediciones: coincidencia total de IDs, mejora en ambos bloques y más de 0,5 % en agregado. No es una prueba estadística de superioridad.

## Resultados

| Experimento | Control t/s | Perfil 1 t/s | Perfil 2 t/s |
|---|---:|---:|---:|
| F103 | 35,140 | 35,148 | 35,189 |
| F104 | 34,944 | 35,188 | 35,083 |

El perfil 1 de F104 pasó de 34,783 a 35,066 y de 35,064 a 35,278 en los dos bloques. En 1074 llamadas el asistente produjo 822 propuestas y el verificador aceptó 568. La mediana del grafo bajó de 934,48 a 882,31 microsegundos. La coincidencia fue de 1207 IDs por perfil frente al control de cada tanda. El perfil 2 de F104 propuso 851 tokens y acertó 571. Queda seleccionado el perfil 1. Mejora agregada pequeña, sin garantía para otros diálogos. No hubo entrenamiento.

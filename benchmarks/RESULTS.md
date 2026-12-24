# Verificación F100 en Jetson Orin Nano Super

Se recompilaron ambos motores SM87. Los dos binarios coincidieron por SHA-256 con las referencias instaladas. La prueba benchmarks/smoke.py generó el mismo encargo de escritura de 128 tokens en ambos modelos y regresó al inicial con una prueba corta.

| Motor | Tokens | Generación en tokens/s | Primer token en ms |
|---|---:|---:|---:|
| Nemotron | 128 | 26,92 | 231 |
| Gemma | 128 | 53,84 | 110 |
| Nemotron tras el cambio | 16 | 22,66 | 219 |

El cálculo del primer token comienza después de cargar los pesos. El cambio de motor añade varios segundos. Son pruebas funcionales de una corrida por modelo, sin evaluación de calidad ni garantía de velocidad media. La API respondió 400 al modelo desconocido y al límite de 2049, y 403 a una sesión inválida. Se mantuvo un único trabajador de inferencia.

# Contribuir a Fénix

Crea una rama desde `develop`. Mantén cada propuesta centrada en un cambio. Indica la GPU, las versiones del controlador y NVRTC, el modelo, los parámetros de generación y el resultado antes y después.

Para cambios de rendimiento, alterna el control y la variante, usa las mismas entradas, registra la latencia inicial y compara la secuencia de tokens. Detén el chat antes de ejecutar un trabajador de laboratorio. La Jetson comparte memoria entre CPU y GPU.

Con ambos modelos preparados y el servidor libre, `python benchmarks/smoke.py` comprueba la API y cambia de modelo temporalmente. Con un solo modelo, comprueba `/health` y una conversación en la web. Para cambios en la atención de Bolt, ejecuta `python benchmarks/attention105.py` con el chat detenido.

Antes de abrir una propuesta, revisa `git diff --cached`. Omite credenciales, conversaciones, direcciones personales, configuraciones locales, pesos y binarios generados. Comparte resultados agregados con entradas de prueba públicas. Evita publicar detalles sensibles en incidencias públicas.

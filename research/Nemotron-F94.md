> Documento histórico de la rama release/nemotron-f94. Para F100 sigue el [README actual](../README.md).

# Fénix F94 · Nemotron 3.5 Bolt E4B

**≈29 tokens/s de media observada en chat** en Jetson Orin Nano Super SM87. Estimación de uso comunicada por el usuario. La tasa depende del texto, la temperatura y la longitud. La referencia de laboratorio y las mediciones web se indican por separado.

Esta rama contiene el [chat F94 para Nemotron](../engines/nemotron/) y mantiene [Gemma F80](Gemma-F80.md) como aplicación independiente. Ejecuta solo un motor a la vez. El código propio se distribuye bajo [MIT](../LICENSE). Los modelos y el tokenizador se obtienen por separado bajo sus condiciones correspondientes.

## Qué hace F94

Las 42 capas y la proyección de salida se ejecutan en CUDA. Al cargar, el motor convierte las matrices densas de BF16 a INT4 en grupos de 32. Las tablas de entrada se leen por filas bajo demanda. El asistente Gemma E4B propone hasta tres tokens y Bolt verifica cada posición en orden causal. Se descarta el sufijo desde el primer desacuerdo. La entrada se procesa en grupos de cuatro posiciones. La selección de kernels por forma y ancho se conserva en [tuned.json](../engines/nemotron/tuned.json).

## Instalación

Probado en Linux ARM64, Jetson SM87 con 8 GB de memoria compartida, Python 3.12, controlador CUDA y NVRTC 13.2. Reserva al menos 18 GB en disco y unos 5 GiB disponibles en memoria antes de cargar. El motor comprueba la memoria y la temperatura. El primer arranque puede tardar más de un minuto.

Desde la raíz del repositorio ejecuta estos comandos.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tokenizers==0.22.2
mkdir -p models/bolt models/assistant models/checkpoint
cp -n f94/config.example.json f94/config.json
~~~

Coloca los siguientes archivos en las rutas indicadas o ajusta las rutas en el JSON local.

| Fuente | Archivo relativo a la raíz |
|---|---|
| [NVIDIA Bolt E4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc) | models/bolt/model-00001-of-00001.safetensors |
| [Asistente Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant/tree/8d0031ea8c2109e2b1e86bb9368a4539b537f80a) | models/assistant/model.safetensors |
| [Tokenizador Gemma 4 E2B usado por el chat](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized) | models/checkpoint/tokenizer.json |

Los archivos de pesos deben corresponder a esas revisiones. Los tamaños esperados son 15.882.494.698 y 159.138.208 bytes. El motor de texto usa KV compartida y no carga las torres de imagen o audio. El tokenizador E2B solo proporciona la plantilla y el vocabulario. No necesitas cargar los pesos E2B.

~~~bash
python f94/settings.py
python f94/cuda/src/fenix_gpu/build.py
python f94/chat_server.py
~~~

Abre [el chat local](http://127.0.0.1:8755/) y comprueba [el estado](http://127.0.0.1:8755/health). Debe indicar Fénix F94 y nemotron. Para detenerlo usa Ctrl+C. El servidor escucha únicamente en loopback. No lo expongas a Internet. Al cambiar de versión recarga la página antes de enviar mensajes.

Si falta libnvrtc.so.13, configura FENIX_NVRTC con la ruta a la biblioteca y LD_LIBRARY_PATH con la carpeta de sus dependencias antes de compilar. La compilación crea bolt93b.cubin junto a bolt93.cu. F94 conserva los kernels de F93. El compilador no sobrescribe el binario existente. Antes de recompilar, guarda el anterior con otro nombre.

## Configuración

Edita únicamente [f94/config.json](https://github.com/yericoestiven-arch/ampere-fenix/blob/release/nemotron-f94/f94/config.example.json) a partir de la plantilla. Git ignora esa copia y los modelos. Las rutas relativas se resuelven desde f94. Los campos bolt, assistant y tokenizer apuntan a archivos locales. El campo port fija el puerto local. Los límites de esta edición son 4096 tokens de entrada y 2048 de respuesta, con 1024 de salida por defecto.

El arreglo policy contiene siete enteros en este orden.

| Posición | Valor | Función |
|---|---:|---|
| 1 | 48000 | Confianza mínima de la propuesta |
| 2 | 0 | Desplazamiento de posición del asistente, 0 o 1 |
| 3 | 78000 | Umbral para intentar una tercera propuesta |
| 4 | 1 | Selección de kernels por forma, mantener en 1 |
| 5 | 72000 | Umbral para intentar una segunda propuesta |
| 6 | 4 | Ancho de entrada, 1 reproduce la preparación de F93 |
| 7 | 0 | Búsqueda experimental de secuencias repetidas, 1 la activa |

Las confianzas se expresan en unidades de 1/100000 sobre 4096 candidatos. Son estimaciones del asistente. El modelo principal siempre verifica las propuestas.

## Resultados y alcance

| Ensayo en la Jetson | Resultado |
|---|---:|
| Media aproximada comunicada en uso interactivo | 29 tokens/s |
| F93 y F94 sobre diez respuestas por perfil | 31,62 y 32,14 tokens/s |
| Tiempo medio al primer token, F93 y F94 | 439 y 226 ms |
| F94 web, cuento de 128 tokens | 27,37 tokens/s |
| F94 web, explicación de 512 tokens | 25,77 tokens/s |

La tasa agregada divide la suma de los intervalos entre tokens por el tiempo de generación tras el primer token. La mejora principal es la reducción de espera inicial del 48,5 %. Los 1215 identificadores de salida coincidieron entre perfiles. Esa prueba no demuestra equivalencia con BF16 ni mide exactitud factual.

Estas cifras corresponden al despliegue original. En la edición portátil de Nemotron se verificaron la sintaxis, los marcadores del tokenizador, cuatro plantillas y flujos reproducidos, y la recompilación idéntica del binario CUDA. Falta una prueba completa de generación con esta copia independiente. No se incluyen registros de conversaciones, credenciales ni pesos.

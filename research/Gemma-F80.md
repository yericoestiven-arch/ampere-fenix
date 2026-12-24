> Documento histórico de la rama release/gemma4-f80. Para F100 sigue el [README actual](../README.md).

# Fénix F80 · Gemma 4 E2B

Motor experimental CUDA para Jetson Orin Nano SM87. F80 usa 35 capas en GPU y un asistente MTP para proponer tokens que Gemma verifica. La versión original registró 63,02 tokens/s en tres rondas de siete consultas habituales. La velocidad depende del texto, la temperatura y la carga. La edición con configuración centralizada aún no tiene una medición propia.

## Preparación en la Jetson

Necesitas Linux, Python 3.10 o posterior con venv, el controlador CUDA compatible con SM87 y NVRTC 13 con sus bibliotecas auxiliares. Reserva memoria suficiente para la GPU compartida. El arranque comprueba que haya al menos 2.550.000 KiB disponibles y puede necesitar más durante la carga.

Desde la raíz de esta rama ejecuta

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tokenizers
cp -n config.example.json config.json
```

Edita únicamente **config.json** para los ajustes generales. Git ignora este archivo y la carpeta models. La [plantilla](https://github.com/yericoestiven-arch/ampere-fenix/blob/release/gemma4-f80/config.example.json) contiene valores de ejemplo. Usa JSON sin comentarios, con todas las claves y números sin comillas. Las rutas relativas parten de la carpeta del JSON. También puedes usar rutas absolutas o ~.

## Opciones

| Clave | Valor inicial o significado |
|---|---|
| weights | Archivo model.safetensors preparado para Fénix en formato QAT INT4-G32 de Gemma 4 E2B. Un GGUF genérico no sirve como modelo principal. |
| checkpoint | Carpeta con config.json del modelo, tokenizer.json y generation_config.json del mismo checkpoint. Este config.json interno describe la arquitectura y se conserva intacto. |
| mtp | Archivo GGUF del asistente Gemma 4 E2B MTP Q8_0 compatible. |
| aux | Carpeta con masked_embedding.centroids.weight.raw de 1.048.576 bytes y masked_embedding.token_ordering.raw de 2.097.152 bytes del mismo asistente. |
| nvrtc | Nombre de biblioteca libnvrtc.so.13 o ruta absoluta a la biblioteca del compilador. |
| port | 8755 por defecto. Entero entre 1024 y 65535. El servicio escucha exclusivamente en 127.0.0.1. |
| context | Máximo de entrada con plantilla e historial, entre 1 y 512 tokens. El motor puede omitir turnos antiguos. |
| max_tokens | Tope de respuesta entre 1 y 512. El modelo puede terminar antes. |
| default_tokens | 256 por defecto. Debe estar entre 1 y max_tokens. Se aplica al selector web y a solicitudes sin límite explícito. |
| max_body_bytes | De 1 a 24000 bytes para todo el JSON de la solicitud. Un valor bajo puede rechazar mensajes válidos. |

Los pesos, el asistente, sus tablas y el tokenizer se obtienen por separado bajo sus licencias. Esta rama requiere los artefactos ya preparados. No incluye un conversor de modelos. La licencia [MIT](../LICENSE) cubre el código del proyecto.

## Compilar y ejecutar

```bash
python fenix.py build
python fenix.py check
python fenix.py run
```

1. **build** compila f80/src/fenix_gpu/fenix.cu para SM87. Se ejecuta una vez. Si vas a recompilar, conserva una copia del fenix.cubin anterior y muévelo fuera de esa carpeta. El compilador evita sobrescribirlo. Mantén quiet512/projection-variants.cubin en su ubicación original.
2. **check** valida las opciones, la presencia de archivos y los tamaños de las dos tablas auxiliares. La compatibilidad de tensores y la GPU se comprueban durante la ejecución.
3. **run** carga el motor y abre el servidor. Visita [el chat local](http://127.0.0.1:8755/) y envía un mensaje corto. Comprueba [el estado](http://127.0.0.1:8755/health) para ver el contexto, el límite de salida y si está ocupado. Ajusta las URL si cambiaste port.

El servidor lee la configuración al arrancar. En una sesión local propia, detén el proceso con Ctrl+C antes de volver a iniciarlo. Para revertir cambios recupera tu copia de config.json y el binario compatible. La política MTP, las dimensiones del modelo, la GPU objetivo y las protecciones térmicas están fijadas en el código.

## Diagnóstico

- Si falta config.json, crea la copia de la plantilla en la raíz. Si falla una clave, compara su tipo y rango con la tabla.
- Si NVRTC no carga, revisa nvrtc y la ruta de búsqueda de las bibliotecas CUDA.
- Si falta memoria, comprueba free -h y los demás motores cargados. No desactives las protecciones.
- Si el puerto está ocupado, selecciona otro en config.json. Si el chat devuelve 403, vuelve a abrir la página del mismo origen para renovar la sesión.
- Si una solicitud supera el límite de bytes o tokens, acorta el historial o el mensaje. Para medir velocidad compara respuestas de longitud similar y separa el tiempo al primer token.

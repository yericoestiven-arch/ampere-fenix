# Configuración de Fénix F110

[Volver a la instalación](../README.md) · [Plantilla JSON](../config.example.json)

Copia la plantilla como `config.json` en la raíz. Conserva las claves de los dos motores aunque solo utilices uno. Las rutas relativas se resuelven desde la carpeta del archivo. También se aceptan rutas absolutas y `~`. Los cambios se leen al arrancar.

| Clave | Uso |
|---|---|
| `default_model` | `nemotron` o `gemma` |
| `port` | Puerto local entre 1024 y 65535, por defecto 8755 |
| `nvrtc` | Nombre o ruta de la biblioteca de compilación, normalmente `libnvrtc.so.13` |
| `checkpoint` | Carpeta de `tokenizer.json` para ambos motores. Gemma requiere también `config.json` y `generation_config.json` dentro de esa carpeta |
| `bolt` y `assistant` | Pesos principales y asistente de Nemotron |
| `weights`, `mtp` y `aux` | Pesos, asistente y carpeta de datos de Gemma |
| `policy` | Siete enteros que controlan la generación de Nemotron |

## Nemotron 3.5 Bolt E4B

La utilidad [prepare_bolt.py](../tools/prepare_bolt.py) comprueba los tamaños y las huellas de los tres archivos. La verificación local necesita Python 3.11 o posterior. Para descargarlos a mano, utiliza las siguientes revisiones y rutas.

| Origen | Destino en el proyecto |
|---|---|
| [NVIDIA BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc) | `models/bolt/model-00001-of-00001.safetensors` |
| [Tokenizador de Bolt](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc) | `models/checkpoint/tokenizer.json` |
| [Asistente Gemma E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant/tree/8d0031ea8c2109e2b1e86bb9368a4539b537f80a) | `models/assistant/model.safetensors` |

El asistente propone tokens y Bolt comprueba las predicciones. El perfil probado de `policy` es `[33000, 0, 69000, 1, 60000, 4, 0]`. Las posiciones, en orden, son el umbral de aceptación de una propuesta para verificarla, el desplazamiento posicional, el umbral para proponer un tercer token, la selección de kernels por forma, el umbral para proponer un segundo token, el tamaño del grupo de entrada y la búsqueda de repeticiones. Los umbrales se expresan en cienmilésimas sobre 4096 candidatos.

Cada respuesta comienza con puntuación cero. Una cadena aceptada por completo suma un punto y un rechazo resta uno, entre −4 y 4. Cada punto reduce los tres umbrales en 3000. El modelo principal siempre verifica las propuestas.

## Gemma 4 E2B

Esta ruta requiere archivos preparados fuera del repositorio. El [checkpoint de referencia de Google](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized/tree/6befbaca7398925921802abd1f277b495b78b738) aporta el tokenizador y los dos JSON de configuración. Su archivo de pesos sin convertir no se puede usar directamente en `weights`. Esta publicación no incluye el conversor ni los siguientes datos.

| Campo | Formato de la instalación probada |
|---|---|
| `weights` | `model.safetensors` preparado para Fénix QAT INT4-G32, 7.879.918.038 bytes |
| `mtp` | `mtp-gemma-4-E2B-it-Q8_0.gguf`, 97.817.696 bytes |
| `aux` | Carpeta con `masked_embedding.centroids.weight.raw` de 1.048.576 bytes y `masked_embedding.token_ordering.raw` de 2.097.152 bytes |

Conserva el binario auxiliar SM87 `kernels/projection-variants.cubin`. Su fuente no está en el repositorio. Si dispones de los archivos compatibles, ejecuta desde la raíz con el entorno activado

```bash
python fenix.py build --model gemma
python fenix.py check --model gemma
python fenix.py run --model gemma
```

## Uso diario y diagnóstico

- `build` compila en la Jetson y evita sobrescribir archivos existentes. Si cambias el código CUDA, guarda antes una copia de los binarios generados y muévelos fuera de la carpeta de compilación.
- `check` comprueba la presencia y algunos tamaños. No carga los modelos. Sin `--model`, comprueba ambos.
- `run --model nemotron` selecciona el modelo inicial. Si ambos están preparados, el selector cambia de motor al enviar el siguiente mensaje. Durante la carga hay una pausa. El historial visible se mantiene.
- Gemma y Nemotron admiten 4096 tokens de entrada. Sin límite es la opción inicial. Omite `max_tokens` o envía `null` para usar el espacio restante de 6144 tokens combinados. Un entero positivo permite acortar la salida. Las conversaciones largas pueden perder los turnos más antiguos.
- Si falta NVRTC, comprueba la ruta `nvrtc` y que el cargador encuentre sus bibliotecas auxiliares mediante `LD_LIBRARY_PATH`. Si se activa la protección térmica o de memoria, deja enfriar la placa o libera recursos antes de reintentar.
- Si la web devuelve 403 tras reiniciar, recarga la página. La sesión se renueva al arrancar. El servidor verifica el origen y un identificador de sesión, y solo admite conexiones locales.
- `GET /health` informa del motor activo. `POST /api/chat` recibe `model`, `messages` y `max_tokens` y devuelve eventos JSON separados por saltos de línea. [smoke.py](../benchmarks/smoke.py) ilustra la solicitud con cabeceras de sesión y cambia temporalmente el modelo residente. Ejecuta esa prueba solo si ambos están instalados y el chat está libre.

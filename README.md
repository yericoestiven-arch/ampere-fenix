# Fénix F100

Chat local y motor de inferencia CUDA para Jetson Orin Nano Super SM87. Gemma 4 E2B y Nemotron 3.5 Bolt E4B comparten una web, una API, el control CUDA y un archivo de configuración. Solo un modelo está residente a la vez. El selector cambia el motor al enviar el siguiente mensaje y mantiene el historial visible. Cambiar de modelo implica esperar a que se carguen los pesos.

| Identificador | Motor | Capas GPU | Asistente |
|---|---|---:|---|
| gemma | Gemma 4 E2B QAT INT4-G32 | 35 | MTP E2B Q8_0 |
| nemotron | Bolt E4B desde BF16 a INT4-G32 | 42 | Gemma E4B con verificación por Bolt |

Ambos admiten hasta 4096 tokens de entrada y 2048 de salida. Por defecto se generan hasta 1024. La aplicación recorta turnos anteriores para encajar el historial y avisa al hacerlo. Los pesos de las proyecciones se mantienen en GPU. Las tablas de entrada se leen por filas bajo demanda.

## Instalación en la Jetson

Usa Linux ARM64, Python 3.12, el controlador CUDA y NVRTC 13.2 con sus bibliotecas auxiliares. El sistema de prueba tiene 8 GB compartidos. Deja unos 5 GiB disponibles antes de cargar Bolt. Desde la raíz del repositorio ejecuta

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install tokenizers==0.22.2
cp -n config.example.json config.json
~~~

Edita solo la copia local de [config.example.json](config.example.json). Las rutas relativas parten de la raíz. Los pesos y datos de configuración privados se mantienen fuera de Git. Las revisiones de modelos y archivos auxiliares deben coincidir con las que espera el motor.

| Clave | Contenido |
|---|---|
| default_model | nemotron o gemma |
| port | Puerto de loopback, 8755 por defecto |
| nvrtc | Nombre o ruta completa de libnvrtc.so.13 |
| checkpoint | Carpeta del [checkpoint Gemma E2B](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized). Ambos motores usan tokenizer.json. Gemma también necesita config.json y generation_config.json |
| weights | model.safetensors de Gemma preparado en el formato específico de Fénix QAT INT4-G32 |
| mtp | Asistente Gemma E2B mtp-gemma-4-E2B-it-Q8_0.gguf de 97.817.696 bytes |
| aux | Carpeta con masked_embedding.centroids.weight.raw de 1.048.576 bytes y masked_embedding.token_ordering.raw de 2.097.152 bytes del asistente E2B |
| bolt | [Pesos BF16 de NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc), archivo model-00001-of-00001.safetensors de 15.882.494.698 bytes |
| assistant | [Asistente Gemma E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant/tree/8d0031ea8c2109e2b1e86bb9368a4539b537f80a), archivo model.safetensors de 159.138.208 bytes |
| policy | Parámetros de Nemotron explicados debajo |

Mantén las siete posiciones de policy en orden. El perfil validado usa 48000 como umbral de propuesta, desplazamiento 0, 78000 para intentar una tercera propuesta, selección de kernels por forma activada con 1, 72000 para intentar una segunda, entrada agrupada de 4 y búsqueda de repeticiones desactivada con 0. Las confianzas se expresan en cienmilésimas sobre 4096 candidatos. El modelo principal verifica las propuestas. Gemma usa su política MTP específica.

## Compilación y uso

~~~bash
python fenix.py build
python fenix.py check
python fenix.py run
~~~

Para trabajar con un solo modelo, añade --model gemma o --model nemotron a cada comando. La opción de run elige el inicio. El otro motor sigue disponible si preparaste sus archivos. Si faltan, el selector informa del problema antes de descargar el motor activo. El compilador crea los archivos locales una vez y evita sobrescribirlos. Si vas a recompilar, mueve los anteriores a un respaldo. Si NVRTC no encuentra sus dependencias, configura LD_LIBRARY_PATH en la sesión.

Abre [el chat](http://127.0.0.1:8755/) y consulta [el estado](http://127.0.0.1:8755/health). Al reiniciar, vuelve a cargar la página para renovar la sesión. Usa Ctrl+C para cerrar un servidor iniciado en primer plano. No expongas esta API sin autenticación. El acceso se limita a loopback y se comprueban el origen y el identificador de sesión. La ruta POST /api/chat recibe model, messages y max_tokens y devuelve eventos JSON separados por saltos de línea. Consulta [la prueba de integración](benchmarks/smoke.py) para un cliente local.

Con ambos modelos preparados y el chat libre, ejecuta en otra terminal

~~~bash
python benchmarks/smoke.py
~~~

Comprueba respuestas HTTP 400 y 403, generación con ambos modelos y retorno al inicial. Cambia el modelo residente durante la prueba. La tasa excluye la espera al primer token. Los resultados dependen del texto, la temperatura y la carga de la Jetson.

## Organización

- core contiene configuración, validación de conversaciones, selección del motor, compilador NVRTC y control CUDA compartido.
- engines/gemma4 y engines/nemotron contienen la carga de pesos, los kernels especializados y la generación. Cada trabajador corre en un proceso independiente para liberar el contexto CUDA al cambiar.
- kernels contiene la proyección auxiliar precompilada para Gemma SM87. Su fuente no está incluida.
- api y web contienen el servidor local y la interfaz común.
- benchmarks y research conservan pruebas y notas históricas de [Gemma F80](research/Gemma-F80.md) y [Nemotron F94](research/Nemotron-F94.md).

main contiene la versión unificada validada. develop recibe integraciones. Usa ramas experimental/ para ensayos. Las referencias release/gemma4-f80 y release/nemotron-f94 conservan sus formatos originales. Para revertir, detén F100 y utiliza una copia separada de la rama anterior con su configuración correspondiente.

El código propio se publica bajo [MIT](LICENSE). Los pesos, asistentes y tokenizadores se obtienen por separado bajo sus propias condiciones.

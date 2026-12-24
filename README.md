# Fénix · F110

Motor de inferencia CUDA y chat local para **NVIDIA Jetson Orin Nano Super de 8 GB (SM87)**. Genera texto con Nemotron 3.5 Bolt E4B o Gemma 4 E2B. Ejecuta un modelo principal a la vez y libera su memoria al cambiar de motor.

[Descargar el código de F110](https://github.com/yericoestiven-arch/ampere-fenix/archive/refs/tags/v0.110.0.zip) · [Configuración](docs/configuracion.md) · [Resultados y método](benchmarks/SM87.md) · [Licencia MIT](LICENSE)

| Motor | Capas en CUDA | Cómo se prepara |
|---|---:|---|
| Nemotron 3.5 Bolt E4B | 42 | Ruta recomendada. Fénix convierte los pesos BF16 a INT4 por grupos de 32 al cargar. |
| Gemma 4 E2B | 35 | Requiere pesos ya convertidos y archivos auxiliares. Consulta las [limitaciones de Gemma](docs/configuracion.md#gemma-4-e2b). |

**La descarga contiene el motor y la interfaz.** Los pesos, asistentes y tokenizadores se obtienen por separado y están sujetos a sus propias condiciones. Esta versión es experimental, específica para SM87. No se ha validado en otras GPU ni ofrece inferencia por CPU.

## Inicio rápido con Nemotron

Entorno probado en Linux ARM64 con Python 3.12, controlador CUDA compatible y NVRTC 13.2 con sus bibliotecas auxiliares. Deja unos 5 GiB de memoria compartida disponibles y al menos 17 GB de disco para los archivos del modelo, además del entorno Python. La descarga puede necesitar espacio adicional de caché.

### 1. Instala el entorno

Si descargaste el ZIP, descomprímelo, abre una terminal en la carpeta que contiene `fenix.py` y omite las dos primeras líneas.

```bash
git clone --branch v0.110.0 https://github.com/yericoestiven-arch/ampere-fenix.git
cd ampere-fenix
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n config.example.json config.json
```

### 2. Obtén los archivos del modelo

Revisa las condiciones de [NVIDIA Bolt BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) y del [asistente Gemma E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant). Si el proveedor exige acceso, solicítalo en su página e inicia sesión con `hf auth login` antes de descargar.

```bash
python -m pip install huggingface_hub
python tools/prepare_bolt.py --download
```

Esta utilidad opcional obtiene tres archivos de revisiones fijas en las rutas de la plantilla y comprueba su SHA-256. Si ya los tienes, ajusta `config.json` y ejecuta `python tools/prepare_bolt.py` para comprobarlos sin descargar nada. La [guía de configuración](docs/configuracion.md) detalla las rutas y los errores frecuentes.

### 3. Compila y abre el chat

```bash
python fenix.py build --model nemotron
python fenix.py check --model nemotron
python fenix.py run --model nemotron
```

Abre [http://127.0.0.1:8755](http://127.0.0.1:8755/) en la Jetson. Espera a que aparezca «GPU conectada» y envía un mensaje. El [estado del servidor](http://127.0.0.1:8755/health) indica el modelo residente. Usa Ctrl+C para terminar. El servidor solo escucha en la interfaz local. No lo expongas a Internet.

## Rendimiento medido

En la Jetson de prueba, F110 generó **38,17 tokens/s** en el conjunto de diez respuestas de Nemotron. F106 alcanzó 37,52 en la misma tanda. La prueba de cálculo promedió 46,69 y una respuesta de 128 tokens en el chat web dio 29,21. La velocidad depende del texto, la temperatura y la aceptación de las propuestas.

El tiempo hasta el primer token se mide aparte. Los 1.207 tokens evaluados coincidieron con F106. La comparación cubre esas consultas y no demuestra precisión general. Consulta [el protocolo](benchmarks/SM87.md) y [las mediciones por consulta](benchmarks/report106.json).

## Cómo funciona

El asistente propone hasta tres tokens adicionales. El modelo principal los verifica en una pasada y solo acepta el prefijo coincidente. F110 comparte una proyección BF16 entre candidatos y selecciona las operaciones INT4 según el tamaño de cada matriz. Las proyecciones permanecen en GPU. Las tablas de entrada se leen por filas bajo demanda.

| Directorio | Qué encontrarás |
|---|---|
| [core](core/) | Gestión de CUDA, memoria, configuración, mensajes y cambio de modelo |
| [engines/nemotron](engines/nemotron/) y [engines/gemma4](engines/gemma4/) | Cargadores, generación y kernels propios de cada modelo |
| [kernels](kernels/) | Binario auxiliar SM87 de Gemma cuya fuente no se incluye |
| [api](api/) y [web](web/) | Servidor HTTP local y chat |
| [tools](tools/) | Preparación y comprobación de los archivos de Bolt |
| [benchmarks](benchmarks/) y [research](research/) | Pruebas, resultados y experimentos históricos |

Para contribuir, revisa [CONTRIBUTING.md](CONTRIBUTING.md). El código propio se distribuye bajo la [licencia MIT](LICENSE).

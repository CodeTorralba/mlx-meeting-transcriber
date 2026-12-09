# Diarización y Transcripción (Apple Silicon)

Herramienta CLI local para transcribir audio con identificación de hablantes, adaptada y acelerada para Apple Silicon (GPU Metal). Procesa grabaciones de 15 minutos a 2 horas (debates, mesas redondas, entrevistas) y genera transcripciones limpias con etiquetas de hablante.

Soporta español e inglés. Identificación opcional de hablantes mediante muestras de voz. Todo se ejecuta en local: el audio y el texto nunca salen del Mac.

Nació como port para macOS de una versión anterior para Windows/CUDA.

## Modelos (todo en la GPU de Apple vía MLX / mlx-audio)

| Etapa | Modelo | Tamaño | Licencia |
|-------|--------|--------|----------|
| Detección de voz | Silero VAD (`mlx-community/silero-vad`) | 2 MB | MIT (la del Silero VAD original; la conversión a MLX no declara ninguna) |
| Diarización (quién habla cuándo) | NVIDIA Nemotron 3 Diarization (`mlx-community/Nemotron-3-Diarization`), hasta 8 hablantes | 190 MB | OpenMDW-1.1 |
| Transcripción con tiempo por palabra | Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0`) | 4,3 GB | Apache-2.0 |
| Embeddings de voz (identificación y hablantes duplicados) | ECAPA-TDNN SpeechBrain VoxCeleb (`aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX`) | 40 MB | Apache-2.0 |

Sin PyTorch: el entorno ocupa ~0,5 GB. Ningún modelo exige token de Hugging Face.

## Pipeline

```
input → [cargar audio] → [VAD] → [recortar silencios] → [diarización] → [transcripción] → [hablante por palabra + remapeo] → [identificación?] → output
```

7 etapas, todo en memoria (sin ficheros intermedios):

1. **Carga del audio** — ffmpeg convierte cualquier audio o vídeo a mono 16 kHz en una sola pasada
2. **Detección de voz** — Silero VAD localiza las regiones con voz (con 200 ms de margen para no cortar palabras)
3. **Recorte de silencios** — se eliminan los huecos largos (los modelos de ASR alucinan con silencio, ruido o música prolongados, y además es cómputo desperdiciado)
4. **Diarización** — Nemotron 3 Diarization da, cada 10 ms, la probabilidad de que hable cada persona. Si parte a una persona en dos (pasa a veces a mitad de una grabación larga), los dos hablantes se fusionan al comparar sus voces con ECAPA
5. **Transcripción** — Cohere Transcribe 2 transcribe y da el tiempo de cada palabra. El audio se trocea en fragmentos de 20-35 s cortados en pausas reales (las del VAD o los silencios de la diarización). Se diariza antes porque tarda segundos y sus silencios sirven para trocear
6. **Hablante por palabra** — cada palabra recibe su hablante; se corrigen las "islas" (1-4 palabras de otra persona en mitad de un turno o de una frase), las palabras del borde de una frase asignadas al hablante equivocado y las que se lleva quien hace un ruido o dice "hm" encima de quien retoma la palabra; los timestamps vuelven a la línea temporal del audio original
7. **Identificación** (opcional) — compara cada hablante con las muestras de voz

## Requisitos

- **macOS** en Apple Silicon (M1 o posterior); probado en un M5 con 24 GB
- **Python** 3.12 (gestionado con `uv`)
- **ffmpeg** instalado en el sistema (`brew install ffmpeg`)

## Instalación

```bash
# Clonar el repositorio
git clone https://github.com/CodeTorralba/mlx-meeting-transcriber.git
cd mlx-meeting-transcriber

# Crear entorno virtual
uv venv --python 3.12 .venv
source .venv/bin/activate

# Instalar dependencias (versiones fijadas y probadas)
uv pip install -r requirements.txt
```

Los modelos se descargan automáticamente la primera vez que hacen falta (~4,5 GB en total, casi todo Cohere) y quedan en la caché de Hugging Face (`~/.cache/huggingface/`).

## Privacidad y funcionamiento local

- El audio y la transcripción **nunca se envían a ningún servicio**: todos los modelos se ejecutan en el Mac.
- Los modelos se cargan desde la caché local sin consultar Hugging Face; solo se descargan si faltan (la primera vez).
- La telemetría de huggingface_hub está **desactivada** siempre.

## Uso

### Cómo lanzar el programa

Activa el entorno virtual una vez por sesión de terminal y usa `python` directamente:

```bash
cd mlx-meeting-transcriber
source .venv/bin/activate
python main.py input/debate.mp3
```

O bien, sin activar el entorno, usa el intérprete del venv:

```bash
.venv/bin/python main.py input/debate.mp3
```

> **Nota:** no uses `uv run python main.py` — este proyecto instala sus dependencias con `uv pip` (no usa el modo proyecto de uv), así que `uv run` muestra el aviso `No requires-python value found` y genera un `uv.lock` vacío innecesario.

### Modo carpeta (recomendado)

```bash
# Coloca archivos en input/ y ejecuta:
python main.py

# Estructura:
# input/
# ├── debate.mp4
# ├── entrevista.mp3
# ├── glossary.txt    ← correcciones fijas (opcional, auto-detectado)
# └── speakers/       ← muestras de voz (auto-detectadas)
#     ├── Juan.wav
#     └── Maria.mp3
#
# output/
# ├── debate.txt
# ├── debate.json
# ├── entrevista.txt
# └── entrevista.json
```

### Modo archivo

```bash
# Solo transcribir
python main.py input/debate.mp3

# Con muestras de voz para identificar hablantes
python main.py input/debate.mp3 --samples input/speakers/

# Relajar el umbral de identificación (0.6 por defecto, estricto)
python main.py input/debate.mp3 --samples input/speakers/ --sim-threshold 0.5

# Especificar idioma y número de hablantes
python main.py input/debate.mp3 --samples input/speakers/ --lang es --speakers 3

# Corregir términos que el modelo escribe mal
python main.py input/debate.mp3 --glossary input/glossary.txt

# Transcripción literal (con muletillas y repeticiones)
python main.py input/debate.mp3 --mode verbatim

# No recortar silencios (procesar el audio completo)
python main.py input/debate.mp3 --no-vad
```

### Parámetros

| Parámetro | Obligatorio | Default | Descripción |
|-----------|-------------|---------|-------------|
| `audio` | No | — | Ruta al archivo de audio/video (si se omite: modo carpeta) |
| `--samples` | No | — | Directorio con muestras de voz |
| `--lang` | No | auto | Idioma (`es`, `en`, auto). Recomendado fijarlo si el audio empieza con música |
| `--speakers` | No | auto | Número de hablantes esperado (1-8). Si se detectan más, se fusionan los de voz más parecida |
| `--mode` | No | clean | `clean`: sin muletillas ni repeticiones; `verbatim`: literal. En castellano apenas hay diferencia (medido en 2 fragmentos de 5 min: idénticos en uno y 3 palabras distintas en el otro) |
| `--glossary` | No | — | Fichero de correcciones fijas (ver abajo); en modo carpeta, `input/glossary.txt` si existe |
| `--sim-threshold` | No | 0.6 | Similitud mínima (0-1) para identificar hablantes con `--samples`. 0.6 es estricto |
| `--output` | No | `output/` | Directorio de salida |
| `--no-vad` | No | — | No detectar voz ni recortar silencios |
| `--verbose` | No | — | Modo debug (logging nivel DEBUG) |

## Formatos soportados

**Audio**: mp3, wav, m4a, ogg, flac, webm, aac
**Video**: mp4, mkv, avi, mov, webm

## Muestras de voz

Para identificar hablantes por nombre, coloca un archivo de audio por hablante en un directorio. El nombre del archivo (sin extensión) se usa como nombre del hablante. Duración recomendada: 30-60 segundos de voz limpia.

```
input/speakers/
├── Juan.wav
├── Maria.mp3
└── Pedro.wav
```

Cada hablante diarizado se compara con las muestras con un modelo de embeddings de voz (ECAPA-TDNN), usando solo los tramos en que habla solo. Un hablante recibe un nombre solo si:

1. su similitud con esa muestra es ≥ `--sim-threshold` (0.6 por defecto, estricto: antes etiqueta genérica que identificación errónea; en 3 reuniones reales, 0,68-0,88 con la persona correcta y ≤ 0,21 con las demás),
2. se parece claramente más a esa muestra que a las demás (margen ≥ 0.15), y
3. ningún otro hablante encaja mejor con ese nombre (asignación uno a uno: dos hablantes nunca reciben el mismo nombre).

Pueden faltar personas de las muestras (no se asignan) o haber hablantes sin muestra (conservan `Speaker_N`). El log muestra la similitud y el margen de cada decisión, y el JSON los guarda en `metadata.speaker_identification`. Si un hablante "se parece a X, ya asignado a otro", la diarización ha dividido a una persona en dos: prueba con `--speakers`.

## Glosario de correcciones

Ningún modelo conoce todos los términos de un dominio: nombres propios, siglas o productos poco conocidos salen mal escritos, y siempre de la misma forma. Un fichero de texto con una corrección por línea los arregla sin tocar los tiempos:

```
# input/glossary.txt
Yutub => YouTube
Pai Torch => PyTorch
micro ondas => microondas
```

No distingue mayúsculas y conserva la puntuación pegada ("Yutub?" → "YouTube?").

## Formato de salida

La herramienta genera dos archivos:

- **`nombre.txt`** — Transcripción limpia y legible
- **`nombre.json`** — Segmentos con timestamps (del audio original), hablante por segmento y por palabra, y metadatos

Ejemplo de transcripción:

```
Juan: Buenos días a todos, bienvenidos al debate de hoy. Hoy vamos a hablar de varios temas importantes.

Maria: Gracias Juan, es un placer estar aquí. Me gustaría empezar hablando del primer punto.

Speaker_2: Yo también agradezco la invitación. Creo que es un tema muy relevante.
```

Los hablantes no identificados mantienen su etiqueta genérica (`Speaker_N`, numerados por orden de aparición). Dentro de un archivo, la misma persona conserva siempre el mismo número (en el .txt y en el .json, también por palabra), así que basta con buscar y reemplazar `Speaker_1` por su nombre. La numeración no se comparte entre archivos distintos.

## Tests

```bash
# Tests rápidos (sin modelos, < 1 s): lógica de cada etapa y cableado del pipeline
pytest

# Test de extremo a extremo con modelos reales: genera un diálogo sintético con
# las voces de macOS (`say`) y comprueba turnos, nombres y timestamps
pytest -m integration
```

## Evaluación de la atribución de hablante

`output/reference/` puede contener fragmentos corregidos a mano (`[mm:ss.s] Hablante: texto`, con la cabecera `# window: inicio-fin`). El evaluador empareja las palabras por texto y mide el porcentaje con el hablante correcto:

```bash
python -m evaluation                    # output/ frente a output/reference/
python -m evaluation --errors debate    # lista las palabras mal atribuidas
```

## Licencia

El código se publica bajo licencia MIT (ver [LICENSE](LICENSE)). Los modelos no forman parte del repositorio: se descargan de Hugging Face la primera vez que se usan y cada uno tiene su propia licencia (ver la tabla de modelos al principio).

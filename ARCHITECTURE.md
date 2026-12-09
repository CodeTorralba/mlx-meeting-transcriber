# Arquitectura

## Visión general

Pipeline secuencial de 7 etapas que trabaja en memoria (sin ficheros
intermedios). Todos los modelos corren en la GPU de Apple con MLX a través de
mlx-audio; no hay PyTorch. Cada módulo es independiente, testeable y reutilizable.

```
input → [cargar audio] → [VAD] → [recortar] → [diarización + fusión de voces]
      → [transcripción por trozos] → [hablante por palabra + remapeo] → [identificación?] → output
```

Hasta el 2026-12-08 la arquitectura era Whisper (mlx-whisper) + alineación
wav2vec2 (whisperX) + pyannote community-1. El cambio se decidió midiendo con
una referencia corregida a mano.

## Módulos

Un módulo por responsabilidad, sin paquetes:

```
main.py            CLI (modo archivo y modo carpeta)
pipeline.py        Orquestador de las 7 etapas
runtime.py         Entorno (telemetría off), caché de modelos entre archivos, modelos de HF
                   offline-first y memoria de MLX
audio.py           ffmpeg → mono 16 kHz float32 (audio y vídeo)
vad.py             Silero VAD (MLX, por lotes), recorte de silencios y TimestampMap
diarization.py     Nemotron 3 Diarization, turnos exclusivos y fusión de voces iguales
asr.py             Troceo, detección de idioma y Cohere Transcribe 2
glossary.py        Correcciones fijas de términos (sin tocar tiempos)
speaker_turns.py   Hablante por palabra, islas, bordes de frase y división de segmentos
speaker_id.py      Embeddings ECAPA, centroides e identificación con muestras de voz
formatter.py       Salida .txt legible y .json
evaluation.py      Atribución de hablante frente a fragmentos corregidos a mano
tests/             Un fichero de tests por módulo (+ integración con modelos reales)
```

### Carga de audio (`audio.py`)

Una llamada a ffmpeg decodifica cualquier formato, extrae el audio de los
vídeos (`-vn`), mezcla a mono, remuestrea a 16 kHz y entrega float32 por una
tubería a numpy. Medido con 2 h de audio: 2,1 s y ~20 MB de RAM.

### VAD y recorte (`vad.py`)

Silero VAD (port a MLX, `mlx-community/silero-vad`) da una probabilidad de voz
cada 32 ms. El modelo arrastra estado entre ventanas, así que su recorrido es
secuencial (~50 s en 75 min); el audio se divide en tramos de 60 s que se
procesan en paralelo como un lote, cada uno con 1 s previo para calentar el
estado: 0,3-0,4 s por grabación. Las probabilidades se convierten en regiones
con el algoritmo de Silero (histéresis 0,5 / 0,35, voz ≥ 250 ms, silencio
≥ 100 ms); se amplían 200 ms por lado (con 30 ms se cortaba el inicio de
palabras) y se fusionan si están a menos de 0,5 s. En 3 reuniones reales
conserva el 99,3-99,5 % de la voz que detectaba la versión de PyTorch.

El recorte concatena las regiones con un fundido de 50 ms. Se mantiene a
propósito: con huecos largos (silencio, ruido o música) los modelos de ASR
alucinan, y es cómputo desperdiciado. Las uniones entre regiones son pausas
reales que el ASR aprovecha para trocear.

### Diarización (`diarization.py`)

- **Modelo**: NVIDIA Nemotron 3 Diarization (familia Sortformer, ~99 M
  parámetros, hasta 8 hablantes) da cada 10 ms una probabilidad independiente
  por hablante, de modo que varios pueden estar activos a la vez (solapes).
  Procesa por bloques con una caché de hablantes: sin límite de duración.
  ~4-6 s por grabación de 30-71 min de voz, < 1 GB. Se publica en bfloat16; se
  pasa a float32 al cargarlo para que las probabilidades no saturen en 1,0.
- **Turnos exclusivos**: un hablante por trama (el activo, p ≥ 0,5, más probable). En
  los empates (varios a menos de 0,001 del máximo, típico en solapes) se
  mantiene el de la trama anterior: elegir el primer índice mandaba todos los
  solapes al primer hablante. Se descartan hablantes con < 1 s de actividad
  total (restos). También da los silencios (nadie activo ≥ 0,2 s).
- **Fusión de voces iguales**: el modelo a veces abre una casilla nueva para una persona que
  ya tenía (medido: el mismo interlocutor partido en dos desde el minuto 16).
  Se comparan los centroides de voz (ECAPA) y se fusiona todo par con
  similitud ≥ 0,7 (misma persona partida: 0,96; personas distintas en 3
  reuniones: ≤ 0,38). Con `--speakers k` se siguen fusionando los pares más
  parecidos hasta k.

### Transcripción (`asr.py`)

- **Modelo**: Cohere Transcribe 2 (2.000 M parámetros, bf16, 4,3 GB) da el
  texto y el tiempo de cada palabra con sus propias cabezas de alineación (sin
  alineación forzada aparte). Cada trozo se transcribe por separado con la
  caché de MLX limitada a 0,5 GB (`runtime.cache_limit`): sin límite, la
  caché crecía hasta 6,7 GB en 30 min y el pico llegaba a 11-14 GB; con él,
  ~5 GB con la misma salida y velocidad. Modo `clean` por defecto (quita
  muletillas y repeticiones en inglés; en castellano el modelo da casi el
  mismo texto que en `verbatim`) o `verbatim`.
  Las palabras se agrupan en un segmento por frase.
- **Troceo**: trozos de 20-35 s. Se corta, por orden de preferencia, en
  una unión del VAD, en la mitad de un silencio de la diarización o, si no
  hay ninguno, en los 100 ms de menos energía de los últimos 5 s. El troceo
  interno de Cohere solo usa la energía y, sobre audio ya recortado, casi
  nunca encontraba una pausa real (9-15 % de los cortes; 7-11 % partían una
  palabra).
- **Idioma**: sin `--lang`, los primeros trozos se transcriben en modo
  automático y el idioma (es/en) se decide por las palabras funcionales más
  frecuentes; después se transcribe todo con el idioma fijado.

### Glosario (`glossary.py`)

Correcciones fijas `incorrecto => correcto` (también de varias palabras), sin
distinguir mayúsculas y conservando la puntuación pegada. Los tiempos no
cambian (una corrección de varias palabras ocupa del inicio de la primera al
final de la última). Cohere no admite prompt con vocabulario; esto lo sustituye
sin riesgo de inventar texto.

### Hablante por palabra (`speaker_turns.py`)

1. Cada palabra recibe el hablante del turno exclusivo con más solape (o el
   más cercano).
2. Islas: 1-2 palabras de otra persona pegadas (sin pausas) en mitad de un
   turno se devuelven a quien habla alrededor; cualquier fragmento mayor se
   respeta. Si la isla está en mitad de una frase (la palabra anterior no
   cierra frase y la isla empieza en minúscula) se admiten hasta 4 palabras y
   pausas de 0,5 s: son los turnos fantasma de < 1 s que crea la diarización
   cuando el otro hablante dice "sí" por encima.
3. Bordes de frase: si el cambio de hablante cae a 1-3 palabras de un punto,
   esas palabras pasan a la frase a la que pertenecen. Solo con puntuación a
   ambos lados, ≤ 1,5 s y pausa ≤ 0,6 s; sin puntuación no actúa.
4. Solapes: 1-2 palabras de un hablante pasan al vecino si van pegadas a sus
   palabras (≤ 0,3 s, sin fin de frase en medio) y la diarización también lo oye
   hablando durante ellas (≥ 50 % de las tramas). Es el "hm" o el ruido del otro
   justo cuando alguien retoma tras una pausa: en el solape gana por centésimas
   quien no habla, y las islas no actúan por la pausa de antes. Sin solape (una
   respuesta real tras una pausa) no cambia nada.
5. Cada segmento se divide donde cambia el hablante.
6. Las etiquetas se renombran a `Speaker_N` por orden de aparición.

Validado con la referencia corregida a mano: −21 % de errores de hablante con
pyannote y −30 % con Nemotron frente a las reglas anteriores.

### Identificación (`speaker_id.py`)

- **Embeddings**: ECAPA-TDNN (SpeechBrain VoxCeleb, port a MLX, 40 MB). El
  centroide de cada hablante es la media de los embeddings de sus 30 tramos
  más largos en solitario (≥ 1,5 s, o ≥ 0,8 s si no tiene; hasta 10 s cada
  uno): en los solapes el embedding mezclaría dos voces.
- **Emparejamiento**: Similitud coseno entre centroides y
  embeddings de las muestras; asignación uno a uno (algoritmo húngaro); un
  nombre se acepta si la similitud ≥ umbral (0,6) y supera al segundo
  candidato en ≥ 0,15. Con ECAPA, en 3 reuniones: 0,68-0,88 con la muestra
  correcta y ≤ 0,21 con las demás (calibrado con 3 personas).

### Memoria y entorno

- `runtime.release_memory()` vacía la caché de MLX entre etapas y
  `cache_limit()` la limita durante la transcripción.
- `runtime.configure()`: telemetría de huggingface_hub desactivada.
- `runtime.resolve_hf_model()`: resuelve los modelos desde la caché local
  sin red y solo descarga si faltan. Ningún modelo necesita token.

## Timestamp remapping (`vad.py`)

```
Original:  [0-5s voz] [5-10s silencio] [10-15s voz]
Recortado: [0-5s]     [5-10s]

trimmed_to_original(3.0)  → 3.0
trimmed_to_original(7.0)  → 12.0   (7 - 5 + 10)
```

Búsqueda binaria sobre los tramos: O(log n) por timestamp.

## JSON de salida

```json
{
  "metadata": {
    "audio": "debate.mp4",
    "duration": 3600.0,
    "language": "es",
    "model": "CohereLabs/cohere-transcribe-2.0",
    "diarization_model": "mlx-community/Nemotron-3-Diarization",
    "transcript_mode": "clean",
    "speaker_identification": [
      {"label": "Speaker_0", "name": "Juan", "best_match": "Juan", "score": 0.78, "margin": 0.6}
    ]
  },
  "segments": [
    {
      "start": 0.5,
      "end": 3.2,
      "speaker": "Juan",
      "text": "Buenos días a todos.",
      "words": [
        {"word": "Buenos", "start": 0.5, "end": 0.9, "speaker": "Juan"},
        {"word": "días", "start": 0.95, "end": 1.3, "speaker": "Juan"}
      ]
    }
  ]
}
```

`duration` es la del audio original y todos los timestamps están en su línea
temporal (no en la del audio recortado).

## Evaluación (`evaluation.py`)

Compara el JSON de salida con fragmentos corregidos a mano
(`output/reference/`). Empareja las palabras **por texto**: emparejar por tiempo
cargaba a un motor de ASR los desfases y omisiones de otro. Informa del
porcentaje de palabras emparejadas con el hablante correcto (con asignación
óptima de etiquetas, como en las métricas de diarización) y de las palabras
sin pareja de cada lado.

## Dependencias

| Paquete | Propósito |
|---------|-----------|
| mlx | Cómputo en la GPU de Apple |
| mlx-audio | Silero VAD, Nemotron 3 Diarization, Cohere Transcribe 2 y ECAPA en MLX |
| huggingface-hub | Resolución offline-first de modelos |
| transformers | Dependencia de mlx-audio |
| scipy | Asignación húngara (identificación y evaluación) |
| numpy | Operaciones numéricas |
| ffmpeg (externo) | Decodificación de audio y vídeo |

Versiones fijadas en `requirements.txt` (entorno de ~0,5 GB).

## Tests

- `pytest` (por defecto): tests rápidos sin modelos (< 1 s). Cubren la lógica
  de cada etapa y el cableado del pipeline con dobles ligeros.
- `pytest -m integration`: pipeline completo con modelos reales sobre un
  diálogo sintético generado con `say` de macOS (dos voces, un silencio largo
  y una voz distractora en las muestras).

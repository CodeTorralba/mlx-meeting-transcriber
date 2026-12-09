"""Orquestador: audio → VAD y recorte → diarización → transcripción → hablante por palabra → identificación.

Se diariza antes de transcribir porque es rápido (~5 s por hora de voz) y sus
silencios sirven para trocear el audio del ASR.
"""
import logging
import os
import shutil
from dataclasses import dataclass

from runtime import configure as _configure_runtime

_configure_runtime()

from asr import ASR_MODEL, CohereTranscriber, plan_chunks
from audio import AudioData, load_audio
from diarization import DIARIZATION_MODEL, MAX_SPEAKERS, NemotronDiarizer, merge_same_voices
from formatter import save_output
from glossary import apply_glossary, load_glossary
from runtime import RuntimeResources, cache_limit, metal_available, release_memory
from speaker_id import (
    DEFAULT_THRESHOLD, SpeakerMatch, VoiceEmbedder, apply_speaker_names, load_voice_samples,
    match_speakers,
)
from speaker_turns import attribute_speakers, relabel_speakers
from vad import detect_speech, remap_transcription, trim_audio

logger = logging.getLogger(__name__)

TOTAL_STEPS = 7
SAMPLE_RATE = 16000
# Sin límite, la caché de MLX crece con cada array de tamaño distinto (trozos de
# Cohere, tramos de ECAPA, bloques de Nemotron): el pico pasaba de ~7 a ~10 GB.
MLX_CACHE_LIMIT_GB = 0.5


@dataclass
class PipelineConfig:
    audio_path: str
    output_dir: str = "output"
    samples_dir: str | None = None      # muestras de voz para identificar
    lang: str | None = None             # None: se detecta
    num_speakers: int | None = None     # None: automático
    transcript_mode: str = "clean"      # "clean" o "verbatim"
    glossary_path: str | None = None
    skip_vad: bool = False
    sim_threshold: float = DEFAULT_THRESHOLD
    resources: RuntimeResources | None = None  # modelos compartidos entre archivos


def _step(n: int, message: str, *args) -> None:
    logger.info(f"[{n}/{TOTAL_STEPS}] {message}", *args)


def _cached(resources: RuntimeResources, attr: str, factory):
    """Modelo guardado en `resources`; lo carga la primera vez."""
    if getattr(resources, attr) is None:
        setattr(resources, attr, factory())
    return getattr(resources, attr)


def _trim(audio: AudioData, config: PipelineConfig, resources: RuntimeResources) -> tuple:
    """Etapas 2-3. Devuelve (audio a procesar, TimestampMap o None si no se recorta)."""
    if config.skip_vad:
        _step(2, "Deteccion de voz omitida (--no-vad)")
        _step(3, "Recorte de silencios omitido")
        return audio.samples, None

    _step(2, "Detectando regiones de voz...")
    regions = detect_speech(audio.samples, resources=resources)
    speech = sum(r.duration for r in regions)
    logger.info("  Regiones: %d | Voz: %.1fs de %.1fs", len(regions), speech, audio.duration)
    if not regions:
        _step(3, "Sin voz detectada: se procesa el audio completo")
        return audio.samples, None

    _step(3, "Recortando silencios...")
    trimmed, tmap = trim_audio(audio.samples, regions, audio.sample_rate)
    logger.info("  Audio a procesar: %.1fs", len(trimmed) / audio.sample_rate)
    return trimmed, tmap


def _identify(data: dict, centroids: dict, config: PipelineConfig,
              resources: RuntimeResources) -> list[SpeakerMatch]:
    """Etapa 7: pone nombres in-place en `data`."""
    embedder = _cached(resources, "embedder", VoiceEmbedder)
    references = {}
    for name, path in load_voice_samples(config.samples_dir).items():
        key = (path, os.path.getmtime(path))
        if key not in resources.sample_embeddings:
            resources.sample_embeddings[key] = embedder.embed(load_audio(path).samples)
        references[name] = resources.sample_embeddings[key]
    if not references:
        logger.warning("  No hay muestras de voz en %s", config.samples_dir)
        return []

    matches = match_speakers(centroids, references, threshold=config.sim_threshold)
    taken = {m.name: m for m in matches if m.name}
    for m in matches:
        if m.name:
            logger.info("  %s -> %s (similitud %.2f, margen %.2f)", m.label, m.name, m.score, m.margin)
        elif m.best_name in taken and m.score >= config.sim_threshold:
            logger.info("  %s sin identificar: se parece a %s (%.2f), ya asignado a %s (%.2f). "
                        "Si es la misma persona, prueba con --speakers.",
                        m.label, m.best_name, m.score, taken[m.best_name].label, taken[m.best_name].score)
        else:
            logger.info("  %s sin identificar (mejor: %s %.2f, margen %.2f; umbral %.2f)",
                        m.label, m.best_name, m.score, m.margin, config.sim_threshold)
    apply_speaker_names(data, matches)
    return matches


def preflight_check(config: PipelineConfig) -> None:
    """Falla pronto (no tras minutos de proceso) si falta algo o un parámetro no es válido."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg no encontrado en PATH. Instalar con: brew install ffmpeg")
    if config.samples_dir and not os.path.isdir(config.samples_dir):
        raise RuntimeError(
            f"Directorio de muestras no encontrado: {config.samples_dir}. "
            "Comprueba la ruta de --samples (ej: input/speakers/)."
        )
    if config.glossary_path:
        if not os.path.isfile(config.glossary_path):
            raise RuntimeError(f"Glosario no encontrado: {config.glossary_path}")
        load_glossary(config.glossary_path)  # un error de formato falla aquí, no tras transcribir
    if config.num_speakers is not None and not 1 <= config.num_speakers <= MAX_SPEAKERS:
        raise ValueError(f"--speakers debe estar entre 1 y {MAX_SPEAKERS} "
                         f"(limite de {DIARIZATION_MODEL})")
    if not metal_available():
        logger.warning("GPU de Apple (Metal) no disponible: MLX usara la CPU (mucho mas lento)")


def run_full_pipeline(config: PipelineConfig) -> tuple[str, str]:
    """Ejecuta el pipeline y guarda .txt y .json; devuelve sus rutas."""
    if not os.path.exists(config.audio_path):
        raise FileNotFoundError(f"Archivo no encontrado: {config.audio_path}")
    preflight_check(config)
    with cache_limit(MLX_CACHE_LIMIT_GB):
        return _run_stages(config, config.resources or RuntimeResources())


def _run_stages(config: PipelineConfig, resources: RuntimeResources) -> tuple[str, str]:
    name = os.path.splitext(os.path.basename(config.audio_path))[0]

    _step(1, "Cargando audio...")
    audio = load_audio(config.audio_path)
    logger.info("  Duracion: %.1fs", audio.duration)

    samples, tmap = _trim(audio, config, resources)

    _step(4, "Diarizando...")
    diar = _cached(resources, "diarizer", NemotronDiarizer).diarize(samples)
    embedder = _cached(resources, "embedder", VoiceEmbedder)
    centroids = embedder.centroids(samples, diar.probs, diar.stride, diar.labels)
    diar, centroids = merge_same_voices(diar, centroids, target=config.num_speakers)
    logger.info("  Hablantes: %d", len(diar.labels))
    release_memory()

    _step(5, "Transcribiendo con Cohere Transcribe 2...")
    pauses = [seg.trimmed_start for seg in tmap.segments[1:]] if tmap else []
    silences = [(a + b) / 2 for a, b in diar.silences()]
    chunks = plan_chunks(len(samples) / SAMPLE_RATE, pauses, silences, samples)
    transcription = _cached(resources, "transcriber", CohereTranscriber).transcribe(
        samples, chunks, language=config.lang, mode=config.transcript_mode)
    release_memory()
    if config.glossary_path:
        changes = apply_glossary(transcription.segments, load_glossary(config.glossary_path))
        logger.info("  Glosario: %d correccion(es)", changes)

    _step(6, "Asignando hablantes por palabra...")
    segments = attribute_speakers(transcription.segments, diar.turns, diar.active_share)
    mapping = relabel_speakers(segments)
    centroids = {mapping[k]: v for k, v in centroids.items() if k in mapping}
    data = {
        "metadata": {
            "audio": os.path.basename(config.audio_path),
            "duration": round(audio.duration, 3),
            "language": transcription.language,
            "model": ASR_MODEL,
            "diarization_model": DIARIZATION_MODEL,
            "transcript_mode": config.transcript_mode,
        },
        "segments": segments,
    }
    if tmap is not None:
        remap_transcription(data, tmap)
    logger.info("  Idioma: %s | Hablantes: %d | Segmentos: %d",
                transcription.language, len(mapping), len(segments))

    if config.samples_dir:
        _step(7, "Identificando hablantes con muestras de %s...", config.samples_dir)
        # Si falla, se conservan las etiquetas genéricas y se guarda igualmente
        # la transcripción: no se descarta el trabajo de las etapas anteriores.
        try:
            matches = _identify(data, centroids, config, resources)
            data["metadata"]["speaker_identification"] = [
                {"label": m.label, "name": m.name, "best_match": m.best_name,
                 "score": round(m.score, 3), "margin": round(m.margin, 3)}
                for m in matches
            ]
        except Exception as e:
            logger.error("Identificacion de hablantes fallo: %s. Se guardan etiquetas "
                         "genericas (Speaker_N).", e)
            logger.debug("Traceback completo:", exc_info=True)
    else:
        _step(7, "Identificacion de hablantes omitida (sin muestras de voz)")

    txt_path, json_path = save_output(data, config.output_dir, name)
    logger.info("Transcripcion: %s", txt_path)
    logger.info("JSON completo: %s", json_path)
    return txt_path, json_path

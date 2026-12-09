"""Transcripción con Cohere Transcribe 2 (MLX): texto y tiempo de cada palabra.

El audio se trocea aquí (no dentro del modelo) para cortar en pausas reales y
limitar la caché de MLX. Cohere no admite prompt: los términos que escribe mal
se corrigen con el glosario.
"""
import logging
import re
from dataclasses import dataclass

import numpy as np

from runtime import cache_limit, resolve_hf_model

logger = logging.getLogger(__name__)

ASR_MODEL = "CohereLabs/cohere-transcribe-2.0"
TRANSCRIPT_MODES = ("clean", "verbatim")
LANGUAGES = ("es", "en")
DEFAULT_LANGUAGE = "es"
SAMPLE_RATE = 16000
CACHE_LIMIT_GB = 0.5
MAX_CHUNK_SECONDS = 35.0   # máximo que Cohere transcribe de una vez
MIN_CHUNK_SECONDS = 20.0
MIN_LAST_CHUNK_SECONDS = 5.0
ENERGY_SEARCH_SECONDS = 5.0
ENERGY_WINDOW_SECONDS = 0.1
LANGUAGE_PROBE_CHUNKS = 3
LANGUAGE_PROBE_WORDS = 40
LANGUAGE_MIN_SHARE = 0.75  # por debajo, el idioma es dudoso y se avisa
_SENTENCE_END = re.compile(r"[.?!…]['\"”»)]*$")
# Palabras frecuentes y propias de cada idioma (sin las ambiguas: a, no, me…)
_FUNCTION_WORDS = {
    "es": set("""de la que el en y los se del las un por con una su para es al lo como más
pero sus le ya este sí porque esta entre cuando muy sin sobre también hasta hay donde
desde todo nos todos uno les ni otros ese eso esto antes qué unos yo otro otra él tanto
esa estos mucho nada muchos cual poco ella estar estas algo vale bueno entonces sea pues
está están creo hacer tiene""".split()),
    "en": set("""the be to of and in that have it for not on with he as you do at this but
his by from they we say her she or an will my one all would there their what so up out if
about who get which go when make can like just him know take people into your good some
could them see other than then now look only come its over think also back after use how
our work first well way even new want because any these give is are was yeah okay""".split()),
}


def quietest_point(samples: np.ndarray, start: float, end: float,
                   sample_rate: int = SAMPLE_RATE) -> float:
    """Centro de la ventana de ENERGY_WINDOW_SECONDS con menos energía en [start, end]."""
    win = int(ENERGY_WINDOW_SECONDS * sample_rate)
    a, b = int(start * sample_rate), min(int(end * sample_rate), len(samples))
    if b - a <= win:
        return end
    frames = samples[a:b - (b - a) % win].reshape(-1, win)
    quietest = float(np.argmin((frames ** 2).mean(axis=1)))
    return start + (quietest + 0.5) * ENERGY_WINDOW_SECONDS


def plan_chunks(duration: float, pauses: list[float], silences: list[float],
                samples: np.ndarray | None = None, sample_rate: int = SAMPLE_RATE,
                max_len: float = MAX_CHUNK_SECONDS, min_len: float = MIN_CHUNK_SECONDS,
                min_last: float = MIN_LAST_CHUNK_SECONDS) -> list[tuple[float, float]]:
    """Trozos (inicio, fin) de min_len-max_len s que cubren [0, duration].

    Se corta en la última unión del VAD (`pauses`) dentro del margen; si no hay,
    en el último silencio de la diarización (`silences`); si no, en el punto
    de menos energía de los últimos 5 s (lo que hace Cohere por dentro). Medido
    frente a cortar solo por energía: no cambia la calidad, pero no parte palabras.
    """
    pauses, silences = sorted(pauses), sorted(silences)
    chunks, pos = [], 0.0
    while duration - pos > max_len:
        lo, hi = pos + min_len, min(pos + max_len, duration - min_last)
        cut = None
        for candidates in (pauses, silences):
            inside = [c for c in candidates if lo <= c <= hi]
            if inside:
                cut = inside[-1]
                break
        if cut is None:
            cut = (quietest_point(samples, hi - ENERGY_SEARCH_SECONDS, hi, sample_rate)
                   if samples is not None else hi)
        chunks.append((pos, cut))
        pos = cut
    chunks.append((pos, duration))
    return chunks


def guess_language(text: str) -> tuple[str | None, float]:
    """Idioma con más palabras funcionales y su proporción (None si no hay ninguna)."""
    tokens = re.findall(r"[a-záéíóúñü']+", text.lower())
    counts = {lang: sum(t in words for t in tokens) for lang, words in _FUNCTION_WORDS.items()}
    total = sum(counts.values())
    if total == 0:
        return None, 0.0
    lang = max(counts, key=counts.get)
    return lang, counts[lang] / total


@dataclass
class TranscriptionResult:
    segments: list[dict]  # una frase por segmento, con "words" temporizadas
    language: str


def words_to_segments(words: list[dict]) -> list[dict]:
    """Agrupa las palabras en segmentos que terminan en fin de frase."""
    segments, current = [], []
    for w in words:
        current.append(w)
        if _SENTENCE_END.search(w["word"]):
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return [{"start": seg[0]["start"], "end": seg[-1]["end"],
             "text": " ".join(w["word"] for w in seg), "words": seg} for seg in segments]


class CohereTranscriber:
    def __init__(self):
        from mlx_audio.stt import load

        self._model = load(resolve_hf_model(ASR_MODEL))

    def _chunk_words(self, chunk: np.ndarray, offset: float, language: str,
                     mode: str) -> list[dict]:
        result = self._model.generate(chunk, language=language, transcript_mode=mode,
                                      word_timestamps=True, sample_rate=SAMPLE_RATE)
        words = []
        for seg in result.segments:
            for w in seg.get("words", []):
                text = w["word"].strip()
                if text:
                    words.append({"word": text, "start": round(offset + w["start"], 3),
                                  "end": round(offset + w["end"], 3)})
        return words

    def _detect_language(self, samples: np.ndarray, chunks: list[tuple[float, float]],
                         mode: str) -> str:
        """Transcribe los primeros trozos en modo automático y decide por las palabras funcionales.

        Cohere acepta language="auto" pero no dice qué idioma ha detectado.
        """
        text = []
        for a, b in chunks[:LANGUAGE_PROBE_CHUNKS]:
            words = self._chunk_words(samples[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)],
                                      a, "auto", mode)
            text += [w["word"] for w in words]
            if len(text) >= LANGUAGE_PROBE_WORDS:
                break
        language, share = guess_language(" ".join(text))
        if language is None:
            logger.warning("No se pudo detectar el idioma: se usa '%s'. Fijalo con --lang.",
                           DEFAULT_LANGUAGE)
            return DEFAULT_LANGUAGE
        if share < LANGUAGE_MIN_SHARE:
            logger.warning("  Idioma dudoso: %s (solo %.0f %% de las palabras funcionales). "
                           "Si no es correcto, fijalo con --lang.", language, 100 * share)
        else:
            logger.info("  Idioma detectado: %s (%.0f %% de las palabras funcionales)",
                        language, 100 * share)
        return language

    def transcribe(self, samples: np.ndarray, chunks: list[tuple[float, float]],
                   language: str | None = None, mode: str = "clean") -> TranscriptionResult:
        """Transcribe trozo a trozo; sin `language`, lo detecta y luego lo fija."""
        if language is not None and language not in LANGUAGES:
            raise ValueError(f"Idioma no soportado: {language} (es, en)")
        if mode not in TRANSCRIPT_MODES:
            raise ValueError(f"Modo no soportado: {mode} ({', '.join(TRANSCRIPT_MODES)})")
        words: list[dict] = []
        with cache_limit(CACHE_LIMIT_GB):
            if language is None:
                language = self._detect_language(samples, chunks, mode)
            for i, (a, b) in enumerate(chunks, 1):
                words += self._chunk_words(
                    samples[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)], a, language, mode)
                if i % 20 == 0 or i == len(chunks):
                    logger.info("  %d/%d trozos transcritos", i, len(chunks))
        return TranscriptionResult(words_to_segments(words), language)

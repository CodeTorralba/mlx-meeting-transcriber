"""Detección de voz (Silero VAD en MLX), recorte de silencios y mapa de tiempos recortado → original.

Se recortan los silencios largos porque los modelos de ASR alucinan con ellos
(y es cómputo desperdiciado). Las uniones entre regiones son pausas reales
que el ASR aprovecha para trocear.
"""
import bisect
from dataclasses import dataclass

import numpy as np

from runtime import resolve_hf_model

VAD_MODEL = "mlx-community/silero-vad"
VAD_SAMPLE_RATE = 16000
DEFAULT_VAD_THRESHOLD = 0.5
DEFAULT_MERGE_GAP = 0.5
DEFAULT_MIN_DURATION = 0.25
# Con el margen por defecto de Silero (30 ms) se cortaba el arranque de algunas
# palabras ("Aquí" se transcribía como "Y").
SPEECH_PAD_MS = 200
# Parámetros de Silero (los mismos que el paquete original)
WINDOW = 512           # muestras por ventana (32 ms)
CONTEXT = 64           # muestras de contexto que ve cada ventana
MIN_SPEECH_MS = 250
MIN_SILENCE_MS = 100
NEG_THRESHOLD_DROP = 0.15
# Silero arrastra estado entre ventanas y su recorrido es secuencial (~50 s en
# 75 min). Tramos de 60 s en paralelo, cada uno con 1 s de calentamiento:
# 0,3-0,4 s por grabación y las mismas regiones.
STREAM_SECONDS = 60.0
WARMUP_SECONDS = 1.0
DEFAULT_CROSSFADE_MS = 50


@dataclass
class SpeechRegion:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _merge_regions(regions: list[SpeechRegion], merge_gap: float = DEFAULT_MERGE_GAP,
                   min_duration: float = DEFAULT_MIN_DURATION) -> list[SpeechRegion]:
    """Fusiona regiones separadas por ≤ `merge_gap` y descarta las de menos de `min_duration`."""
    merged: list[SpeechRegion] = []
    for region in sorted(regions, key=lambda r: r.start):
        if merged and region.start - merged[-1].end <= merge_gap:
            merged[-1] = SpeechRegion(merged[-1].start, max(merged[-1].end, region.end))
        else:
            merged.append(SpeechRegion(region.start, region.end))
    return [r for r in merged if r.duration >= min_duration]


def _load_silero(resources=None):
    if resources is not None and resources.vad_model is not None:
        return resources.vad_model
    from mlx_audio.vad import load

    model = load(resolve_hf_model(VAD_MODEL))
    if resources is not None:
        resources.vad_model = model
    return model


def speech_probabilities(model, samples: np.ndarray) -> np.ndarray:
    """Probabilidad de voz por ventana de 32 ms, procesando tramos en paralelo."""
    import mlx.core as mx

    n = -(-len(samples) // WINDOW)
    stream = max(1, int(STREAM_SECONDS * VAD_SAMPLE_RATE) // WINDOW)
    warmup = int(WARMUP_SECONDS * VAD_SAMPLE_RATE) // WINDOW
    starts = list(range(0, n, stream))
    steps = stream + warmup
    # audio con ceros delante (calentamiento + contexto) y detrás (último tramo)
    lead = warmup * WINDOW + CONTEXT
    padded = np.zeros(lead + n * WINDOW + steps * WINDOW, dtype=np.float32)
    padded[lead:lead + len(samples)] = samples
    state, outputs = None, []
    for k in range(steps):
        offsets = [lead + (s - warmup + k) * WINDOW - CONTEXT for s in starts]
        batch = np.stack([padded[o:o + CONTEXT + WINDOW] for o in offsets])
        out, state = model(mx.array(batch), state=state, sample_rate=VAD_SAMPLE_RATE)
        outputs.append(out)
        if k % 16 == 0:
            mx.async_eval(out, state)
    probs = np.array(mx.concatenate(outputs, axis=1))  # (tramos, pasos)
    return np.concatenate([probs[b, warmup:] for b in range(len(starts))])[:n]


def probabilities_to_regions(probs: np.ndarray, threshold: float, n_samples: int,
                             sample_rate: int = VAD_SAMPLE_RATE) -> list[SpeechRegion]:
    """Algoritmo de Silero: histéresis, duraciones mínimas y margen de SPEECH_PAD_MS."""
    neg = max(threshold - NEG_THRESHOLD_DROP, 0.01)
    min_speech = sample_rate * MIN_SPEECH_MS / 1000
    min_silence = sample_rate * MIN_SILENCE_MS / 1000
    pad = int(sample_rate * SPEECH_PAD_MS / 1000)
    speeches: list[list[int]] = []
    triggered, start, temp_end = False, 0, 0
    for i, p in enumerate(probs.tolist()):
        pos = i * WINDOW
        if p >= threshold:
            if not triggered:
                triggered, start = True, pos
            temp_end = 0
        elif triggered and p < neg:
            temp_end = temp_end or pos
            if pos - temp_end >= min_silence:
                if temp_end - start >= min_speech:
                    speeches.append([start, temp_end])
                triggered, temp_end = False, 0
    if triggered:
        end = min(n_samples, len(probs) * WINDOW)
        if end - start >= min_speech:
            speeches.append([start, end])
    regions: list[list[int]] = []
    for a, b in speeches:
        a, b = max(0, a - pad), min(n_samples, b + pad)
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    return [SpeechRegion(a / sample_rate, b / sample_rate) for a, b in regions]


def detect_speech(samples: np.ndarray, threshold: float = DEFAULT_VAD_THRESHOLD,
                  merge_gap: float = DEFAULT_MERGE_GAP, min_duration: float = DEFAULT_MIN_DURATION,
                  resources=None) -> list[SpeechRegion]:
    """Regiones de voz de un audio mono a 16 kHz (vacía si no hay voz)."""
    if len(samples) == 0:
        return []
    probs = speech_probabilities(_load_silero(resources), samples)
    regions = probabilities_to_regions(probs, threshold, len(samples))
    return _merge_regions(regions, merge_gap=merge_gap, min_duration=min_duration)


@dataclass
class _Segment:
    """Tramo del mapa: posición en el audio recortado y en el original (s)."""
    trimmed_start: float
    trimmed_end: float
    original_start: float
    original_end: float


class TimestampMap:
    """Traduce tiempos del audio recortado al original (búsqueda binaria)."""

    def __init__(self, segments: list[_Segment]):
        self._segments = segments
        self._starts = [s.trimmed_start for s in segments]

    def trimmed_to_original(self, t: float) -> float:
        """Las fronteras pertenecen al tramo siguiente; fuera de rango se extrapola."""
        if not self._segments:
            return t
        idx = max(0, bisect.bisect_right(self._starts, t) - 1)
        seg = self._segments[idx]
        return seg.original_start + (t - seg.trimmed_start)

    @property
    def segments(self) -> list[_Segment]:
        return self._segments


def _apply_fade(chunk: np.ndarray, fade_samples: int, fade_out: bool) -> np.ndarray:
    if fade_samples <= 0 or len(chunk) <= fade_samples:
        return chunk
    chunk = chunk.copy()
    chunk[:fade_samples] *= np.linspace(0, 1, fade_samples, dtype=chunk.dtype)
    if fade_out:
        chunk[-fade_samples:] *= np.linspace(1, 0, fade_samples, dtype=chunk.dtype)
    return chunk


def trim_audio(samples: np.ndarray, regions: list[SpeechRegion], sample_rate: int = 16000,
               crossfade_ms: int = DEFAULT_CROSSFADE_MS) -> tuple[np.ndarray, TimestampMap]:
    """Concatena las regiones de voz (con un fundido en cada unión para evitar clics)."""
    if not regions:
        raise ValueError("No se detectaron regiones de voz")

    fade = int(sample_rate * crossfade_ms / 1000)
    parts, segments = [], []
    offset = 0.0
    for i, region in enumerate(regions):
        start = max(0, min(int(region.start * sample_rate), len(samples)))
        end = max(0, min(int(region.end * sample_rate), len(samples)))
        if end <= start:
            continue
        chunk = _apply_fade(samples[start:end], fade, fade_out=i < len(regions) - 1)
        duration = len(chunk) / sample_rate
        segments.append(_Segment(offset, offset + duration,
                                 start / sample_rate, end / sample_rate))
        parts.append(chunk)
        offset += duration

    if not parts:
        raise ValueError("No se generaron segmentos de audio")
    return np.concatenate(parts), TimestampMap(segments)


def remap_transcription(data: dict, timestamp_map: TimestampMap) -> dict:
    """Pasa in-place los tiempos de segmentos y palabras al audio original."""
    to_orig = timestamp_map.trimmed_to_original
    for segment in data.get("segments", []):
        for item in [segment, *segment.get("words", [])]:
            for key in ("start", "end"):
                if key in item:
                    item[key] = round(to_orig(item[key]), 3)
    return data

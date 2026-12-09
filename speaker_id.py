"""Identificación de hablantes con muestras de voz (embeddings ECAPA-TDNN en MLX).

Cada hablante diarizado se resume en un centroide de voz (media de los
embeddings de sus tramos en solitario: en los solapes se mezclarían dos voces)
y se compara con el embedding de cada muestra. Un nombre solo se acepta si la
similitud ≥ umbral, supera en ≥ margen al segundo candidato y la asignación es
uno a uno (algoritmo húngaro): antes etiqueta genérica que nombre erróneo.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from runtime import resolve_hf_model

EMBEDDING_MODEL = "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX"
SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac"}
# Con ECAPA, en 3 reuniones: 0,67-0,89 con la muestra correcta y ≤ 0,21 con las
# demás (calibrado con 3 personas). Mismo margen frente a impostores que 0,7 con pyannote.
DEFAULT_THRESHOLD = 0.6
DEFAULT_MIN_MARGIN = 0.15
MIN_STRETCH_SECONDS = 1.5
FALLBACK_STRETCH_SECONDS = 0.8
MAX_STRETCH_SECONDS = 10.0
MAX_STRETCHES = 30
ACTIVE = 0.5


@dataclass
class SpeakerMatch:
    label: str              # Speaker_N
    name: str | None        # nombre asignado, o None
    best_name: str | None   # muestra más parecida, aunque no se asigne
    score: float            # similitud con best_name
    margin: float           # ventaja sobre el segundo candidato


def load_voice_samples(samples_dir: str) -> dict[str, str]:
    """{nombre: ruta}: un fichero de audio por hablante, el nombre del fichero es el nombre."""
    return {
        entry.stem: str(entry)
        for entry in sorted(Path(samples_dir).iterdir())
        if entry.is_file() and entry.suffix.lower() in AUDIO_EXTENSIONS
    }


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def match_speakers(centroids: dict[str, np.ndarray], references: dict[str, np.ndarray],
                   threshold: float = DEFAULT_THRESHOLD,
                   min_margin: float = DEFAULT_MIN_MARGIN) -> list[SpeakerMatch]:
    """Una SpeakerMatch por hablante diarizado (name=None si no se identifica)."""
    from scipy.optimize import linear_sum_assignment

    labels, names = list(centroids), list(references)
    if not labels or not names:
        return [SpeakerMatch(label, None, None, 0.0, 0.0) for label in labels]

    scores = _cosine_matrix(np.stack([centroids[l] for l in labels]),
                            np.stack([references[n] for n in names]))
    rows, cols = linear_sum_assignment(-scores)
    assigned = dict(zip(rows, cols))

    matches = []
    for r, label in enumerate(labels):
        order = np.argsort(scores[r])[::-1]
        best = int(order[0])
        second = float(scores[r, order[1]]) if len(names) > 1 else 0.0
        c = assigned.get(r)
        name = None
        if c is not None:
            score = float(scores[r, c])
            others = [float(scores[r, j]) for j in range(len(names)) if j != c]
            margin = score - (max(others) if others else 0.0)
            if score >= threshold and margin >= min_margin:
                name = names[c]
        matches.append(SpeakerMatch(
            label=label, name=name, best_name=names[best],
            score=float(scores[r, best]), margin=float(scores[r, best]) - second,
        ))
    return matches


def apply_speaker_names(data: dict, matches: list[SpeakerMatch]) -> dict:
    """Sustituye in-place las etiquetas identificadas por nombres (segmentos y palabras)."""
    mapping = {m.label: m.name for m in matches if m.name}
    for seg in data.get("segments", []):
        seg["speaker"] = mapping.get(seg["speaker"], seg["speaker"])
        for word in seg.get("words", []):
            if "speaker" in word:
                word["speaker"] = mapping.get(word["speaker"], word["speaker"])
    return data


def solo_stretches(probs: np.ndarray, stride: float) -> dict[int, list[tuple[int, int]]]:
    """Por hablante, sus tramos más largos (en tramas) en los que es el único activo.

    Hasta MAX_STRETCHES de al menos MIN_STRETCH_SECONDS (o FALLBACK si no tiene
    ninguno), recortados a MAX_STRETCH_SECONDS. Sin entrada si no tiene tramos.
    """
    active = probs >= ACTIVE
    alone = active & (active.sum(axis=1, keepdims=True) == 1)
    out = {}
    for k in range(probs.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[0, alone[:, k].astype(int), 0]))
        runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
        for min_seconds in (MIN_STRETCH_SECONDS, FALLBACK_STRETCH_SECONDS):
            chosen = [(a, b) for a, b in runs if (b - a) * stride >= min_seconds]
            if chosen:
                break
        chosen = sorted(chosen, key=lambda r: r[0] - r[1])[:MAX_STRETCHES]
        cap = int(MAX_STRETCH_SECONDS / stride)
        if chosen:
            out[k] = [(a, min(b, a + cap)) for a, b in chosen]
    return out


def mean_direction(vectors: list[np.ndarray]) -> np.ndarray:
    c = np.mean(vectors, axis=0)
    return c / max(float(np.linalg.norm(c)), 1e-12)


class VoiceEmbedder:
    def __init__(self):
        from mlx_audio.codec import EcapaSpeakerEmbeddingExtractor

        self._extractor = EcapaSpeakerEmbeddingExtractor.from_pretrained(
            resolve_hf_model(EMBEDDING_MODEL))

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """Embedding de 192 dimensiones, norma 1 (lo normaliza mlx-audio)."""
        import mlx.core as mx

        return np.array(self._extractor.encode(mx.array(samples, dtype=mx.float32)))

    def centroids(self, samples: np.ndarray, probs: np.ndarray, stride: float,
                  labels: list[str]) -> dict[str, np.ndarray]:
        """{etiqueta: centroide}; un hablante sin tramos en solitario no aparece."""
        step = stride * SAMPLE_RATE
        out = {}
        for k, stretches in solo_stretches(probs, stride).items():
            embs = [self.embed(samples[int(a * step):int(b * step)]) for a, b in stretches]
            out[labels[k]] = mean_direction(embs)
        return out

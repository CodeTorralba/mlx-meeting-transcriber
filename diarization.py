"""Diarización con NVIDIA Nemotron 3 Diarization (MLX): quién habla en cada instante.

Nemotron da cada 10 ms una probabilidad independiente para cada uno de hasta 8
hablantes (varios pueden estar activos a la vez). De ahí salen los turnos
exclusivos (un hablante por instante) que se cruzan con las palabras.
"""
import logging
from dataclasses import dataclass

import numpy as np

from runtime import resolve_hf_model

logger = logging.getLogger(__name__)

DIARIZATION_MODEL = "mlx-community/Nemotron-3-Diarization"
MAX_SPEAKERS = 8
THRESHOLD = 0.5
# Solo empates exactos: tratar como empate diferencias < 0,001 y mantener al
# hablante anterior daba la interjección del que escucha ("sí", "vale") al que
# habla (58 palabras mal frente a 44 en la referencia).
TIE_EPS = 0.0
MIN_SPEAKER_SECONDS = 1.0
MIN_SILENCE_SECONDS = 0.2
# Misma persona partida en dos por el modelo: similitud de voz 0,96; personas
# distintas en 3 reuniones: ≤ 0,38.
SAME_VOICE = 0.7
SILENT = -1


def drop_residual_speakers(probs: np.ndarray, stride: float, threshold: float = THRESHOLD,
                           min_seconds: float = MIN_SPEAKER_SECONDS) -> list[int]:
    """Columnas de los hablantes con al menos `min_seconds` de actividad (el resto son restos)."""
    active_seconds = (probs >= threshold).sum(axis=0) * stride
    return [k for k in range(probs.shape[1]) if active_seconds[k] >= min_seconds]


def exclusive_labels(probs: np.ndarray, threshold: float = THRESHOLD,
                     tie_eps: float = TIE_EPS) -> np.ndarray:
    """Un hablante (columna) por trama: el activo más probable, o SILENT.

    En los empates se mantiene el hablante de la trama anterior (en
    bfloat16 dos hablantes saturan a 1,0 en los solapes y argmax los mandaba
    todos al primero; en float32 casi no hay empates).
    """
    if probs.shape[1] == 0:
        return np.full(len(probs), SILENT, dtype=int)
    best = probs.max(axis=1)
    labels = np.where(best >= threshold, probs.argmax(axis=1), SILENT)
    tied = (probs >= threshold) & (probs >= best[:, None] - tie_eps)
    for i in np.flatnonzero(tied.sum(axis=1) >= 2):
        if i > 0 and labels[i - 1] != SILENT and tied[i, labels[i - 1]]:
            labels[i] = labels[i - 1]
    return labels


def labels_to_turns(labels: np.ndarray, stride: float,
                    names: list[str]) -> list[tuple[float, float, str]]:
    turns = []
    change = np.flatnonzero(np.diff(labels)) + 1
    for a, b in zip(np.r_[0, change], np.r_[change, len(labels)]):
        if labels[a] != SILENT:
            turns.append((a * stride, b * stride, names[labels[a]]))
    return turns


def silences(labels: np.ndarray, stride: float,
             min_seconds: float = MIN_SILENCE_SECONDS) -> list[tuple[float, float]]:
    """Tramos de al menos `min_seconds` en los que no habla nadie."""
    out = []
    silent = np.r_[False, labels == SILENT, False]
    edges = np.flatnonzero(np.diff(silent.astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) * stride >= min_seconds:
            out.append((a * stride, b * stride))
    return out


def merge_columns(probs: np.ndarray, keep: int, drop: int) -> np.ndarray:
    """La columna `keep` pasa a ser el máximo de ambas y `drop` se quita."""
    merged = probs.copy()
    merged[:, keep] = np.maximum(probs[:, keep], probs[:, drop])
    return np.delete(merged, drop, axis=1)


@dataclass
class DiarizationResult:
    probs: np.ndarray   # (tramas, hablantes), float32
    labels: list[str]   # etiqueta de cada columna
    stride: float       # segundos por trama

    def frame_labels(self) -> np.ndarray:
        return exclusive_labels(self.probs)

    @property
    def turns(self) -> list[tuple[float, float, str]]:
        return labels_to_turns(self.frame_labels(), self.stride, self.labels)

    def silences(self) -> list[tuple[float, float]]:
        return silences(self.frame_labels(), self.stride)

    def active_share(self, label: str, start: float, end: float) -> float:
        """Fracción de las tramas de [start, end] en que `label` está activo (p ≥ THRESHOLD)."""
        if label not in self.labels:
            return 0.0
        a = int(start / self.stride)
        frames = self.probs[a:max(a + 1, int(np.ceil(end / self.stride))), self.labels.index(label)]
        return float((frames >= THRESHOLD).mean()) if len(frames) else 0.0

    def without(self, label: str) -> "DiarizationResult":
        """Copia sin `label` (sus tramos pasan a quien más hable o a silencio)."""
        k = self.labels.index(label)
        return DiarizationResult(np.delete(self.probs, k, axis=1),
                                 [lab for lab in self.labels if lab != label], self.stride)

    def merged(self, keep: str, drop: str) -> "DiarizationResult":
        k, d = self.labels.index(keep), self.labels.index(drop)
        return DiarizationResult(merge_columns(self.probs, k, d),
                                 [lab for lab in self.labels if lab != drop], self.stride)


def build_result(probs: np.ndarray, stride: float) -> DiarizationResult:
    """Resultado a partir de las probabilidades del modelo, sin los hablantes residuales."""
    probs = np.asarray(probs, dtype=np.float32)
    kept = drop_residual_speakers(probs, stride)
    dropped = [k for k in range(probs.shape[1]) if k not in kept and (probs[:, k] >= THRESHOLD).any()]
    if dropped:
        logger.debug("Hablantes residuales descartados: %s", dropped)
    return DiarizationResult(probs[:, kept], [f"SPEAKER_{i:02d}" for i in range(len(kept))], stride)


class NemotronDiarizer:
    def __init__(self):
        import mlx.core as mx
        from mlx_audio.vad import load

        self._model = load(resolve_hf_model(DIARIZATION_MODEL))
        # Se publica en bfloat16; en float32 las probabilidades no saturan en 1,0
        self._model.set_dtype(mx.float32)

    def diarize(self, samples: np.ndarray, sample_rate: int = 16000) -> DiarizationResult:
        import mlx.core as mx

        out = self._model.generate(samples, sample_rate=sample_rate)
        # 10 ms por trama (mlx-audio no expone el salto del extractor en una API pública)
        hop = getattr(getattr(self._model, "_processor_config", None), "hop_length", 160)
        stride = hop * self._model.config.output_subsampling_factor / sample_rate
        probs = np.array(out.speaker_probs.astype(mx.float32))
        return build_result(probs, stride)


def _closest_pair(centroids: dict[str, np.ndarray]) -> tuple[str, str, float] | None:
    labels = sorted(centroids)
    best = None
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            sim = float(centroids[a] @ centroids[b])
            if best is None or sim > best[2]:
                best = (a, b, sim)
    return best


def merge_same_voices(diar: DiarizationResult, centroids: dict[str, np.ndarray],
                      target: int | None = None,
                      same_voice: float = SAME_VOICE) -> tuple[DiarizationResult, dict]:
    """Fusiona hablantes con la misma voz (centroides ECAPA).

    Nemotron a veces abre a mitad de grabación una casilla nueva para alguien
    que ya tenía. Sin `target` se fusiona todo par con similitud ≥ `same_voice`.
    Con `target` (--speakers) manda el número pedido: si sobran hablantes, se
    descartan primero los que no tienen centroide (solo hablan en solapes),
    luego se fusionan los pares más parecidos, y nunca se baja de `target`.
    """
    centroids = dict(centroids)
    weight = {lab: float((diar.probs[:, k] >= 0.5).sum()) for k, lab in enumerate(diar.labels)}
    while target is not None and len(diar.labels) > target:
        orphans = [lab for lab in diar.labels if lab not in centroids]
        if not orphans:
            break
        drop = min(orphans, key=weight.get)
        logger.info("  %s descartado (sin tramos en solitario; --speakers %d)", drop, target)
        diar = diar.without(drop)
        weight.pop(drop)
    while True:
        pair = _closest_pair(centroids)
        if pair is None:
            break
        a, b, sim = pair
        if target is not None and len(diar.labels) <= target:
            break
        if target is None and sim < same_voice:
            break
        keep, drop = sorted((a, b), key=diar.labels.index)
        logger.info("  %s y %s fusionados (similitud de voz %.2f%s)", keep, drop, sim,
                    f", --speakers {target}" if target is not None else "")
        diar = diar.merged(keep, drop)
        merged = weight[keep] * centroids[keep] + weight[drop] * centroids[drop]
        centroids[keep] = merged / max(float(np.linalg.norm(merged)), 1e-12)
        weight[keep] += weight.pop(drop)
        del centroids[drop]
    if target is not None and len(diar.labels) != target:
        logger.warning("  Se han encontrado %d hablantes (pedidos: %d)", len(diar.labels), target)
    return diar, centroids

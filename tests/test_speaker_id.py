"""Tests de identificación por muestras de voz y de los tramos para los centroides."""
import numpy as np

from speaker_id import (
    apply_speaker_names, load_voice_samples, match_speakers, mean_direction, solo_stretches,
)


def _vec(*xs):
    return np.array(xs, dtype=float)


def _with_cosine(base: np.ndarray, other: np.ndarray, cos: float) -> np.ndarray:
    """Vector con similitud coseno exacta `cos` respecto a `base` (other ⟂ base)."""
    return cos * base + np.sqrt(1 - cos ** 2) * other


E1, E2, E3, E4 = np.eye(4)


def _names(matches):
    return {m.label: m.name for m in matches}


def test_clear_matches_are_named():
    refs = {"Ana": E1, "Luis": E2, "Marta": E3}
    centroids = {"Speaker_0": _with_cosine(E1, E4, 0.72), "Speaker_1": _with_cosine(E2, E4, 0.78)}
    assert _names(match_speakers(centroids, refs)) == {"Speaker_0": "Ana", "Speaker_1": "Luis"}


def test_strict_default_threshold_keeps_generic_label():
    """0.58 con margen enorme no basta con el umbral estricto por defecto (0.6, ECAPA)."""
    centroids = {"Speaker_0": _with_cosine(E1, E4, 0.58)}
    matches = match_speakers(centroids, {"Ana": E1, "Luis": E2})
    assert matches[0].name is None and matches[0].best_name == "Ana"
    assert _names(match_speakers(centroids, {"Ana": E1, "Luis": E2}, threshold=0.55)) == \
        {"Speaker_0": "Ana"}


def test_ambiguous_between_two_samples_is_not_named():
    """Supera el umbral pero se parece igual a dos muestras: sin margen, no se nombra."""
    centroid = _with_cosine((E1 + E2) / np.sqrt(2), E4, 0.95)  # coseno 0.67 con ambos
    matches = match_speakers({"Speaker_0": centroid}, {"Ana": E1, "Luis": E2}, threshold=0.5)
    assert matches[0].name is None and matches[0].score > 0.5


def test_one_name_per_speaker():
    """Dos hablantes parecidos a la misma muestra: solo el más parecido recibe el nombre."""
    centroids = {"Speaker_0": _with_cosine(E1, E4, 0.75), "Speaker_1": _with_cosine(E1, E3, 0.90)}
    assert _names(match_speakers(centroids, {"Luis": E1, "Ana": E2})) == \
        {"Speaker_0": None, "Speaker_1": "Luis"}


def test_apply_names_and_unknown_speakers_keep_label():
    data = {"segments": [
        {"speaker": "Speaker_0", "words": [{"word": "a", "speaker": "Speaker_0"}]},
        {"speaker": "Speaker_1", "words": []},
    ]}
    centroids = {"Speaker_0": _with_cosine(E1, E4, 0.8), "Speaker_1": E3}
    apply_speaker_names(data, match_speakers(centroids, {"Luis": E1, "Ana": E2}))
    assert [s["speaker"] for s in data["segments"]] == ["Luis", "Speaker_1"]
    assert data["segments"][0]["words"][0]["speaker"] == "Luis"


def test_load_voice_samples_filters_audio_files(tmp_path):
    for name in ["Luis.mp3", "Ana.WAV", "notas.txt"]:
        (tmp_path / name).write_bytes(b"")
    assert set(load_voice_samples(str(tmp_path))) == {"Luis", "Ana"}


def test_only_solo_stretches_long_enough_are_used():
    probs = np.zeros((500, 2), dtype=np.float32)
    probs[0:200, 0] = 0.9      # 2 s solo de A
    probs[150:200, 1] = 0.9    # solapa con A al final: A solo de 0 a 1,5 s
    probs[300:390, 1] = 0.9    # 0,9 s solo de B: solo vale como reserva (≥ 0,8 s)
    stretches = solo_stretches(probs, 0.01)
    assert stretches == {0: [(0, 150)], 1: [(300, 390)]}


def test_long_stretches_are_capped():
    probs = np.zeros((2000, 1), dtype=np.float32)
    probs[:, 0] = 0.9
    assert solo_stretches(probs, 0.01) == {0: [(0, 1000)]}


def test_mean_direction_is_unit_length():
    v = mean_direction([np.array([1.0, 0.0]), np.array([0.0, 1.0])])
    assert np.isclose(np.linalg.norm(v), 1.0)

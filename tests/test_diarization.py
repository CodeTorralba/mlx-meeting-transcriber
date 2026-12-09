"""Tests de turnos exclusivos, empates, residuales, silencios y fusión de voces."""
import numpy as np

import diarization as T
from diarization import DiarizationResult, build_result, merge_same_voices


def test_ties_keep_the_previous_speaker_instead_of_the_first_index():
    """Solape saturado (los dos a 1,0): sigue quien hablaba, no el hablante 0."""
    probs = np.array([[0.0, 0.9], [1.0, 1.0], [1.0, 1.0], [0.9, 0.2]], dtype=np.float32)
    assert T.exclusive_labels(probs).tolist() == [1, 1, 1, 0]


def test_silence_and_turns():
    probs = np.array([[0.9, 0.0], [0.9, 0.0], [0.1, 0.2], [0.0, 0.8]], dtype=np.float32)
    labels = T.exclusive_labels(probs)
    assert labels.tolist() == [0, 0, T.SILENT, 1]
    assert T.labels_to_turns(labels, 0.5, ["A", "B"]) == [(0.0, 1.0, "A"), (1.5, 2.0, "B")]
    assert T.silences(labels, 0.5, min_seconds=0.5) == [(1.0, 1.5)]
    assert T.silences(labels, 0.5, min_seconds=1.0) == []


def test_residual_speakers_are_dropped():
    probs = np.zeros((300, 3), dtype=np.float32)
    probs[:, 0] = 0.9
    probs[:20, 1] = 0.9      # 0,2 s activo: residual
    probs[:150, 2] = 0.9     # 1,5 s activo
    assert T.drop_residual_speakers(probs, 0.01) == [0, 2]


def test_merge_columns_takes_the_maximum():
    probs = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.0]], dtype=np.float32)
    assert np.allclose(T.merge_columns(probs, 0, 1), [[0.9, 0.0], [0.8, 0.0]])


def _diar(n_speakers):
    probs = np.zeros((100 * n_speakers, n_speakers), dtype=np.float32)
    for k in range(n_speakers):
        probs[100 * k:100 * (k + 1), k] = 0.9
    return DiarizationResult(probs, [f"S{k}" for k in range(n_speakers)], 0.05)


def _unit(*v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def test_same_voice_split_is_merged_into_the_earlier_speaker():
    """Nemotron parte a la misma persona en S1 y S2 (similitud 0,96): se fusionan en S1."""
    centroids = {"S0": _unit(1, 0, 0), "S1": _unit(0, 1, 0), "S2": _unit(0, 0.96, 0.28)}
    diar, cents = merge_same_voices(_diar(3), centroids)
    assert diar.labels == ["S0", "S1"] and set(cents) == {"S0", "S1"}
    assert [t[2] for t in diar.turns] == ["S0", "S1"]  # los turnos de S2 pasan a S1


def test_different_voices_are_kept_unless_fewer_speakers_are_requested():
    centroids = {"S0": _unit(1, 0, 0), "S1": _unit(0, 1, 0), "S2": _unit(0.3, 0, 1)}
    diar, _ = merge_same_voices(_diar(3), centroids)
    assert diar.labels == ["S0", "S1", "S2"]
    diar, _ = merge_same_voices(_diar(3), centroids, target=2)
    assert diar.labels == ["S0", "S1"]  # el par más parecido (S0-S2) se fusiona


def test_requested_count_drops_speakers_without_voice_first_and_never_goes_below():
    """--speakers 3 con un 4.º hablante sin centroide (solo habló en solape): se descarta
    ese, no se fusiona a dos personas reales. Y con el número ya alcanzado, no se fusiona."""
    centroids = {"S0": _unit(1, 0, 0), "S1": _unit(0, 1, 0), "S2": _unit(0.3, 0, 1)}
    diar, _ = merge_same_voices(_diar(4), centroids, target=3)
    assert diar.labels == ["S0", "S1", "S2"]
    similar = {"S0": _unit(1, 0, 0), "S1": _unit(0, 1, 0), "S2": _unit(0, 0.75, 0.66)}
    diar, _ = merge_same_voices(_diar(3), similar, target=3)
    assert diar.labels == ["S0", "S1", "S2"]


def test_build_result_drops_residual_speakers_and_relabels():
    probs = np.zeros((300, 3), dtype=np.float32)
    probs[:, 0] = probs[:, 2] = 0.9
    probs[:5, 1] = 0.9
    result = build_result(probs, 0.01)
    assert result.labels == ["SPEAKER_00", "SPEAKER_01"] and result.probs.shape == (300, 2)

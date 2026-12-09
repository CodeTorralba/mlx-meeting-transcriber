"""Tests del troceo, la detección de idioma y el transcriptor (con un modelo simulado)."""
import numpy as np
import pytest

import asr
from asr import CohereTranscriber, guess_language, plan_chunks, quietest_point, words_to_segments


SR = 16000


def test_short_audio_is_one_chunk():
    assert plan_chunks(30.0, [10.0], [5.0]) == [(0.0, 30.0)]


def test_cut_preference_vad_pause_then_silence_then_limit():
    # Primer trozo: la última pausa del VAD dentro de [20, 35]; segundo: sin pausas,
    # el último silencio de la diarización; tercero: sin candidatos, en el máximo.
    chunks = plan_chunks(110.0, pauses=[12.0, 26.0, 30.0], silences=[33.0, 55.0, 60.0])
    assert chunks == [(0.0, 30.0), (30.0, 60.0), (60.0, 95.0), (95.0, 110.0)]
    assert all(b - a <= 35.0 for a, b in chunks)


def test_energy_fallback_cuts_at_the_quietest_window():
    samples = np.ones(50 * SR, dtype=np.float32)
    samples[int(32.0 * SR):int(32.1 * SR)] = 0.0  # 100 ms de silencio en el segundo 32
    assert quietest_point(samples, 30.0, 35.0) == pytest.approx(32.05)  # centro del silencio
    assert plan_chunks(50.0, [], [], samples) == [(0.0, pytest.approx(32.05)),
                                                 (pytest.approx(32.05), 50.0)]


def test_last_chunk_is_never_tiny():
    """35,1 s sin pausas: el corte se adelanta para que el último trozo tenga ≥ 5 s."""
    chunks = plan_chunks(35.1, [], [])
    assert chunks == [(0.0, pytest.approx(30.1)), (pytest.approx(30.1), 35.1)]


def test_spanish_and_english():
    assert guess_language("Entonces lo que hay que hacer es pedirle los datos, ¿vale?")[0] == "es"
    assert guess_language("So what we need is the data from the last week, okay?")[0] == "en"


def test_no_function_words():
    assert guess_language("GPU RAM SSD") == (None, 0.0)


class _Result:
    def __init__(self, words):
        self.segments = [{"words": words}]


class FakeModel:
    """Devuelve dos palabras por trozo con tiempos relativos al trozo."""

    def __init__(self):
        self.calls = []

    def generate(self, chunk, language, transcript_mode, word_timestamps, sample_rate):
        self.calls.append((len(chunk) / sample_rate, language))
        text = ["Hola,", "vale."] if language in ("es", "auto") else ["Hi", "there."]
        return _Result([{"word": f" {w}", "start": 0.5 + i, "end": 0.9 + i}
                        for i, w in enumerate(text)])


def _transcriber():
    t = CohereTranscriber.__new__(CohereTranscriber)
    t._model = FakeModel()
    return t


def test_words_get_absolute_times_and_sentence_segments():
    t = _transcriber()
    result = t.transcribe(np.zeros(60 * 16000, np.float32), [(0.0, 30.0), (30.0, 60.0)],
                          language="es")
    assert result.language == "es"
    assert [(s["text"], s["start"]) for s in result.segments] == [("Hola, vale.", 0.5),
                                                                 ("Hola, vale.", 30.5)]
    assert t._model.calls == [(30.0, "es"), (30.0, "es")]


def test_language_is_detected_then_fixed(monkeypatch):
    monkeypatch.setattr(asr, "LANGUAGE_PROBE_WORDS", 1)
    t = _transcriber()
    result = t.transcribe(np.zeros(40 * 16000, np.float32), [(0.0, 20.0), (20.0, 40.0)])
    assert result.language == "es"
    assert [lang for _, lang in t._model.calls] == ["auto", "es", "es"]


def test_words_to_segments_keeps_an_unfinished_tail():
    words = [{"word": w, "start": i, "end": i + 0.5} for i, w in enumerate(["Sí.", "Pero", "no"])]
    assert [s["text"] for s in words_to_segments(words)] == ["Sí.", "Pero no"]

"""Tests de fusión de regiones, recorte de silencios y remapeo de timestamps."""
import numpy as np
import pytest

from vad import SpeechRegion, _merge_regions, remap_transcription, trim_audio

SR = 16000


def test_merge_regions_joins_close_and_drops_short():
    regions = [SpeechRegion(5.0, 6.0), SpeechRegion(0.0, 1.0), SpeechRegion(1.3, 2.0),
               SpeechRegion(9.0, 9.1)]
    merged = _merge_regions(regions, merge_gap=0.5, min_duration=0.25)
    assert [(r.start, r.end) for r in merged] == [(0.0, 2.0), (5.0, 6.0)]


def test_trim_removes_gaps_and_maps_back_to_original():
    """Audio: voz 0-2 s, silencio 2-12 s, voz 12-14 s → 4 s recortados."""
    samples = np.zeros(14 * SR, dtype=np.float32)
    samples[:2 * SR] = 0.5
    samples[12 * SR:] = 0.5
    trimmed, tmap = trim_audio(samples, [SpeechRegion(0, 2), SpeechRegion(12, 14)], SR)

    assert len(trimmed) == 4 * SR
    assert tmap.trimmed_to_original(1.0) == pytest.approx(1.0)
    assert tmap.trimmed_to_original(3.0) == pytest.approx(13.0)
    assert tmap.trimmed_to_original(2.0) == pytest.approx(12.0)  # frontera → tramo siguiente
    assert tmap.trimmed_to_original(5.0) == pytest.approx(15.0)  # extrapolación final


def test_trim_without_regions_raises():
    with pytest.raises(ValueError):
        trim_audio(np.zeros(SR, dtype=np.float32), [], SR)


def test_remap_transcription_updates_segments_and_words():
    samples = np.ones(14 * SR, dtype=np.float32)
    _, tmap = trim_audio(samples, [SpeechRegion(0, 2), SpeechRegion(12, 14)], SR)
    data = {"segments": [{"start": 2.5, "end": 3.0, "text": "hola",
                          "words": [{"word": "hola", "start": 2.5, "end": 3.0}]}]}
    remap_transcription(data, tmap)
    seg = data["segments"][0]
    assert (seg["start"], seg["end"]) == (12.5, 13.0)
    assert (seg["words"][0]["start"], seg["words"][0]["end"]) == (12.5, 13.0)


def test_probabilities_to_regions_hysteresis_and_padding():
    """Voz en las ventanas 10-19 (p 0,9), un valle de 2 ventanas (p 0,4, por encima del
    umbral de salida 0,35) no la corta; 15 ventanas de silencio sí."""
    from vad import WINDOW, probabilities_to_regions
    probs = np.zeros(60)
    probs[10:20] = 0.9
    probs[20:22] = 0.4
    probs[22:30] = 0.9
    regions = probabilities_to_regions(probs, 0.5, 60 * WINDOW)
    assert len(regions) == 1
    assert regions[0].start == pytest.approx(10 * WINDOW / SR - 0.2)
    assert regions[0].end == pytest.approx(30 * WINDOW / SR + 0.2)

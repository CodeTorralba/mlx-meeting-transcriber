"""Tests del orquestador: cableado de etapas, metadatos, remapeo y robustez.

Las etapas con modelos se sustituyen por dobles ligeros para que el test sea
instantáneo; el comportamiento real de los modelos lo cubre test_integration.py.
"""
import json

import numpy as np
import pytest

import pipeline
from asr import TranscriptionResult
from audio import AudioData
from diarization import DiarizationResult
from vad import SpeechRegion

SR = 16000
E1, E2 = np.eye(2)


def _words(text, start, step=0.3):
    return [{"word": w, "start": round(start + i * step, 2), "end": round(start + i * step + 0.2, 2)}
            for i, w in enumerate(text.split())]


class FakeDiarizer:
    """Audio recortado de 8 s: SPEAKER_00 habla de 0 a 4 s y SPEAKER_01 de 4 a 8 s."""

    def diarize(self, samples):
        assert len(samples) == 8 * SR  # recibe el audio recortado
        probs = np.zeros((800, 2), dtype=np.float32)
        probs[:400, 0] = probs[400:, 1] = 0.9
        return DiarizationResult(probs, ["SPEAKER_00", "SPEAKER_01"], 0.01)


class FakeEmbedder:
    fail = False

    def centroids(self, samples, probs, stride, labels):
        return dict(zip(labels, [E1, E2]))

    def embed(self, samples):
        if self.fail:
            raise RuntimeError("fallo simulado")
        return E1 if samples[0] == pytest.approx(0.1) else E2


class FakeTranscriber:
    chunks = None

    def transcribe(self, samples, chunks, language=None, mode="clean"):
        FakeTranscriber.chunks = chunks
        seg1, seg2 = _words("Hola, ¿qué tal?", 0.5), _words("Bien, Yutub.", 4.5)
        return TranscriptionResult(language="es", segments=[
            {"start": 0.5, "end": 1.3, "text": "Hola, ¿qué tal?", "words": seg1},
            {"start": 4.5, "end": 5.0, "text": "Bien, Yutub.", "words": seg2},
        ])


@pytest.fixture
def fake_stages(monkeypatch, tmp_path):
    """Audio de 14 s (voz 0-4 s y 10-14 s) con dos muestras de voz: Ana y Luis."""
    def fake_load(path):
        value = {"Ana.wav": 0.1, "Luis.wav": 0.2}.get(path.split("/")[-1])
        if value:
            return AudioData(np.full(SR, value, dtype=np.float32))
        return AudioData(np.ones(14 * SR, dtype=np.float32))

    embedder = FakeEmbedder()
    monkeypatch.setattr(pipeline, "load_audio", fake_load)
    monkeypatch.setattr(pipeline, "detect_speech",
                        lambda s, resources=None: [SpeechRegion(0, 4), SpeechRegion(10, 14)])
    monkeypatch.setattr(pipeline, "NemotronDiarizer", FakeDiarizer)
    monkeypatch.setattr(pipeline, "VoiceEmbedder", lambda: embedder)
    monkeypatch.setattr(pipeline, "CohereTranscriber", FakeTranscriber)

    audio = tmp_path / "debate.m4a"
    audio.write_bytes(b"")
    samples = tmp_path / "speakers"
    samples.mkdir()
    for name in ["Ana.wav", "Luis.wav"]:
        (samples / name).write_bytes(b"")
    glossary = tmp_path / "glosario.txt"
    glossary.write_text("Yutub => YouTube\n", encoding="utf-8")
    config = pipeline.PipelineConfig(audio_path=str(audio), output_dir=str(tmp_path / "output"),
                                     samples_dir=str(samples), glossary_path=str(glossary))
    return config, embedder


def test_full_flow_names_metadata_and_original_timestamps(fake_stages):
    config, _ = fake_stages
    txt, js = pipeline.run_full_pipeline(config)

    assert FakeTranscriber.chunks == [(0.0, 8.0)]  # audio recortado: un solo trozo
    assert open(txt, encoding="utf-8").read() == "Ana: Hola, ¿qué tal?\n\nLuis: Bien, YouTube.\n"
    data = json.load(open(js, encoding="utf-8"))
    assert data["metadata"]["audio"] == "debate.m4a"          # no el WAV intermedio
    assert data["metadata"]["duration"] == pytest.approx(14.0)  # duración original
    assert data["segments"][1]["start"] == pytest.approx(10.5)  # remapeado al original
    assert data["segments"][1]["words"][0]["speaker"] == "Luis"
    assert [m["name"] for m in data["metadata"]["speaker_identification"]] == ["Ana", "Luis"]


def test_speaker_id_failure_still_saves_generic_labels(fake_stages):
    config, embedder = fake_stages
    embedder.fail = True
    txt, _ = pipeline.run_full_pipeline(config)
    assert open(txt, encoding="utf-8").read().startswith("Speaker_0: Hola")


def test_preflight_fails_fast(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="muestras"):
        pipeline.preflight_check(pipeline.PipelineConfig(audio_path="x",
                                                         samples_dir=str(tmp_path / "no")))
    with pytest.raises(RuntimeError, match="Glosario"):
        pipeline.preflight_check(pipeline.PipelineConfig(audio_path="x",
                                                         glossary_path=str(tmp_path / "no.txt")))
    with pytest.raises(ValueError, match="speakers"):
        pipeline.preflight_check(pipeline.PipelineConfig(audio_path="x", num_speakers=9))
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        pipeline.preflight_check(pipeline.PipelineConfig(audio_path="x"))

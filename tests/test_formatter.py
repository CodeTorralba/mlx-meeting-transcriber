"""Tests del formateador de salida (.txt legible y .json)."""
import json

from formatter import format_transcription, save_output


def _data():
    return {
        "metadata": {"audio": "test.m4a", "duration": 20.0, "language": "es", "model": "turbo"},
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "Hola a todos.", "speaker": "Juan"},
            {"start": 3.0, "end": 5.0, "text": "Bienvenidos.", "speaker": "Juan"},
            {"start": 5.5, "end": 8.0, "text": "Gracias.", "speaker": "Maria"},
            {"start": 8.5, "end": 12.0, "text": " ", "speaker": "Maria"},
            {"start": 12.5, "end": 15.0, "text": "Empecemos.", "speaker": "Speaker_2"},
        ],
    }


def test_groups_consecutive_segments_by_speaker():
    assert format_transcription(_data()) == (
        "Juan: Hola a todos. Bienvenidos.\n\nMaria: Gracias.\n\nSpeaker_2: Empecemos.\n"
    )


def test_empty_transcription():
    assert format_transcription({"metadata": {}, "segments": []}) == ""


def test_save_output_writes_txt_and_json(tmp_path):
    txt, js = save_output(_data(), str(tmp_path / "output"), "debate")
    assert open(txt, encoding="utf-8").read() == format_transcription(_data())
    assert json.load(open(js, encoding="utf-8"))["metadata"]["audio"] == "test.m4a"

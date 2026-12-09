"""Tests de carga de audio con ffmpeg (audio y vídeo → mono 16 kHz en memoria)."""
import shutil
import subprocess

import numpy as np
import pytest

from audio import SAMPLE_RATE, load_audio

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requiere ffmpeg")


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


def test_stereo_44k_to_mono_16k(tmp_path):
    """Un m4a estéreo a 44,1 kHz se convierte a mono 16 kHz float32 con su duración."""
    path = tmp_path / "stereo.m4a"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1.5:sample_rate=44100",
            "-ac", "2", str(path))
    audio = load_audio(str(path))
    assert audio.sample_rate == SAMPLE_RATE
    assert audio.samples.dtype == np.float32 and audio.samples.ndim == 1
    assert audio.duration == pytest.approx(1.5, abs=0.05)
    assert 0.05 < np.abs(audio.samples).max() <= 1.0


def test_extracts_audio_from_video(tmp_path):
    """De un vídeo se extrae la pista de audio (sin etapa separada)."""
    path = tmp_path / "video.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=10",
            "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "mpeg4", "-shortest", str(path))
    assert load_audio(str(path)).duration == pytest.approx(1.0, abs=0.1)


def test_video_without_audio_raises(tmp_path):
    """Un vídeo sin pista de audio da un error claro."""
    path = tmp_path / "mudo.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=duration=1:size=64x64:rate=10", "-c:v", "mpeg4", str(path))
    with pytest.raises(ValueError):
        load_audio(str(path))


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_audio("no_existe.mp3")

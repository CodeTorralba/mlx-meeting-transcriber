"""Cualquier audio o vídeo → mono 16 kHz float32 en memoria, con una sola llamada a ffmpeg."""
import os
import subprocess
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class AudioData:
    samples: np.ndarray  # mono float32 en [-1, 1]
    sample_rate: int = SAMPLE_RATE

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> AudioData:
    """Raises FileNotFoundError si no existe y ValueError si no se puede decodificar o no hay audio."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Archivo no encontrado: {path}")

    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-vn",                      # ignorar pista de vídeo si la hay
        "-ac", "1",                 # mono
        "-ar", str(sample_rate),    # remuestreo
        "-f", "f32le", "-",         # float32 crudo por stdout
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip()[:500]
        raise ValueError(f"ffmpeg no pudo decodificar {path}: {detail}")

    # bytearray -> buffer escribible (algunas librerías avisan con buffers de solo lectura)
    samples = np.frombuffer(bytearray(proc.stdout), dtype=np.float32)
    if samples.size == 0:
        raise ValueError(f"El archivo no contiene audio: {path}")
    return AudioData(samples=samples, sample_rate=sample_rate)

"""Test de extremo a extremo con modelos reales sobre un diálogo sintético.

Genera con las voces del sistema (`say` de macOS) un diálogo en español de dos
hablantes con un silencio largo en medio, más muestras de voz de ambos y de
una tercera voz que no habla (distractor). Como el guion es conocido, se
comprueba quién dice qué, la identificación por nombre, que el recorte de
silencios no descoloca los timestamps y que no se inventa texto en el hueco.

No necesita audio grabado ni ficheros en el repo. Requiere macOS con `say`,
ffmpeg y los modelos ya descargados. Ejecutar con: pytest -m integration
"""
import json
import shutil
import subprocess
import wave

import numpy as np
import pytest

SR = 16000
VOICE_A, VOICE_B = "Mónica", "Eddy (Español (España))"
# Voz de otro motor de síntesis: las voces Eloquence de macOS (Eddy, Grandpa,
# Reed…) son casi la misma para un modelo de embeddings de voz (ECAPA: Eddy-Grandpa
# 0,68, Eddy-Reed 0,96), y la identificación, con razón, no elige entre dos muestras
# que encajan casi igual. Paulina: 0,30 con Mónica y 0,12 con Eddy, como dos
# personas distintas (en reuniones reales, ≤ 0,38).
DISTRACTOR = "Paulina"
GAP_SECONDS = 8.0

DIALOGUE = [
    (VOICE_A, "Buenos días. Hoy vamos a hablar del presupuesto del proyecto para el año que viene."),
    (VOICE_B, "¿Y cuánto dinero tenemos?"),
    (VOICE_A, "Tenemos unos cincuenta mil euros, pero hay que repartirlos entre tres equipos."),
    (VOICE_B, "Me parece poco. Yo propondría pedir una ampliación al comité antes de septiembre."),
]
ENROLLMENT = {
    "Monica": (VOICE_A, "Me gusta pasear por la playa al atardecer y leer novelas de misterio "
                        "durante las vacaciones de verano con mi familia."),
    "Eddy": (VOICE_B, "Esta mañana he ido al mercado a comprar fruta fresca y pan, y después "
                      "he quedado con unos amigos para tomar un café en la plaza."),
    "Paula": (DISTRACTOR, "Cuando era joven trabajaba en el campo desde muy temprano y por la "
                          "tarde arreglaba las herramientas del taller con mi hermano."),
}


def _models_ready() -> bool:
    if not (shutil.which("say") and shutil.which("ffmpeg")):
        return False
    from asr import ASR_MODEL
    from diarization import DIARIZATION_MODEL
    from runtime import is_cached
    from speaker_id import EMBEDDING_MODEL
    from vad import VAD_MODEL
    return all(is_cached(m) for m in (ASR_MODEL, DIARIZATION_MODEL, EMBEDDING_MODEL, VAD_MODEL))


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _models_ready(), reason="requiere macOS (say), ffmpeg y modelos descargados"),
]


def _say(voice: str, text: str, tmp_path) -> np.ndarray:
    from audio import load_audio
    path = tmp_path / f"tts_{abs(hash((voice, text)))}.aiff"
    subprocess.run(["say", "-v", voice, "-o", str(path), text], check=True)
    return load_audio(str(path)).samples


def _write_wav(path, samples: np.ndarray) -> None:
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Construye el diálogo, ejecuta el pipeline y devuelve (txt, json, inicio de cada turno)."""
    from pipeline import PipelineConfig, run_full_pipeline

    tmp = tmp_path_factory.mktemp("integration")
    parts, starts, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5
    for i, (voice, text) in enumerate(DIALOGUE):
        pause = GAP_SECONDS if i == 2 else 0.7  # silencio largo antes del tercer turno
        if i:
            parts.append(np.zeros(int(pause * SR), np.float32))
            t += pause
        clip = _say(voice, text, tmp)
        starts.append(t)
        parts.append(clip)
        t += len(clip) / SR
    parts.append(np.zeros(int(0.5 * SR), np.float32))
    _write_wav(tmp / "dialogo.wav", np.concatenate(parts))

    samples_dir = tmp / "speakers"
    samples_dir.mkdir()
    for name, (voice, text) in ENROLLMENT.items():
        _write_wav(samples_dir / f"{name}.wav", _say(voice, text, tmp))

    config = PipelineConfig(audio_path=str(tmp / "dialogo.wav"), output_dir=str(tmp / "output"),
                            samples_dir=str(samples_dir), lang="es")
    txt, js = run_full_pipeline(config)
    return open(txt, encoding="utf-8").read(), json.load(open(js, encoding="utf-8")), starts


def test_turns_and_names_follow_the_script(run):
    txt, _, _ = run
    blocks = [b.split(":", 1) for b in txt.strip().split("\n\n")]
    assert [name for name, _ in blocks] == ["Monica", "Eddy", "Monica", "Eddy"]
    assert "Paula" not in txt  # la voz distractora no se asigna a nadie
    text = txt.lower()
    for word in ["presupuesto", "cuánto dinero", "comité"]:
        assert word in text
    assert "50.000" in text or "cincuenta mil" in text


def test_timestamps_are_in_original_timeline(run):
    _, data, starts = run
    assert data["metadata"]["audio"] == "dialogo.wav"
    turn_starts = []
    for seg in data["segments"]:
        if not turn_starts or seg["speaker"] != turn_starts[-1][0]:
            turn_starts.append((seg["speaker"], seg["words"][0]["start"]))
    # El tercer turno va tras un silencio de 8 s recortado: tiene que volver a su sitio
    for (_, got), expected in zip(turn_starts, starts):
        assert got == pytest.approx(expected, abs=0.6)
    gap_start = starts[2] - GAP_SECONDS
    in_gap = [w for s in data["segments"] for w in s["words"]
              if gap_start + 0.5 < w.get("start", 0) < starts[2] - 0.5]
    assert in_gap == []  # nada inventado en el silencio

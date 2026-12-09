"""Salida: .txt legible (un bloque por intervención) y .json completo."""
import json
import os


def format_transcription(data: dict) -> str:
    """"Hablante: texto", uniendo los segmentos consecutivos del mismo hablante."""
    segments = data.get("segments", [])
    if not segments:
        return ""

    blocks = []
    current_speaker = None
    current_texts = []

    for seg in segments:
        speaker = seg.get("speaker", "Unknown")
        text = seg.get("text", "").strip()
        if not text:
            continue

        if speaker == current_speaker:
            current_texts.append(text)
        else:
            if current_speaker is not None:
                blocks.append(f"{current_speaker}: {' '.join(current_texts)}")
            current_speaker = speaker
            current_texts = [text]

    if current_speaker is not None:
        blocks.append(f"{current_speaker}: {' '.join(current_texts)}")

    return "\n\n".join(blocks) + "\n" if blocks else ""


def save_output(data: dict, output_dir: str, name: str) -> tuple[str, str]:
    """Guarda <name>.txt y <name>.json en `output_dir`; devuelve sus rutas."""
    os.makedirs(output_dir, exist_ok=True)

    txt_path = os.path.join(output_dir, f"{name}.txt")
    json_path = os.path.join(output_dir, f"{name}.json")

    text = format_transcription(data)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return txt_path, json_path

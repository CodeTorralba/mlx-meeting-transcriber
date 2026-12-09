"""Tests del glosario de correcciones fijas."""
import pytest

from glossary import apply_glossary, load_glossary


def _seg(*tokens):
    words = [{"word": t, "start": float(i), "end": i + 0.5} for i, t in enumerate(tokens)]
    return {"text": " ".join(tokens), "words": words}


def test_single_and_multi_word_corrections_keep_punctuation_and_times(tmp_path):
    path = tmp_path / "g.txt"
    path.write_text("# términos\nYutub => YouTube\nmicro ondas => microondas\n",
                    encoding="utf-8")
    seg = _seg("¿Yutub?", "Horno", "micro", "ondas.", "Micro,", "ondas")
    assert apply_glossary([seg], load_glossary(path)) == 2  # "Micro, ondas" no cambia
    assert seg["text"] == "¿YouTube? Horno microondas. Micro, ondas"
    assert (seg["words"][2]["start"], seg["words"][2]["end"]) == (2.0, 3.5)


def test_bad_line_is_reported(tmp_path):
    path = tmp_path / "g.txt"
    path.write_text("Yutub YouTube\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        load_glossary(path)

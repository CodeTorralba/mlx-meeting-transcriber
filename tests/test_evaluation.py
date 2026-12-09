"""Tests del evaluador de atribución de hablante."""
import pytest

from evaluation import Reference, parse_reference, score


def _hyp(*items):
    """Palabras de hipótesis a partir de tuplas (palabra, hablante)."""
    return [{"word": w, "start": float(i), "speaker": s} for i, (w, s) in enumerate(items)]


def test_parse_reference(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("# window: 10.5-20.0\n# comentario\n\n[00:10.5] Ana: Hola, ¿qué tal?\n"
                    "Luis: Bien. —\n?: mm\n", encoding="utf-8")
    ref = parse_reference(path)
    assert (ref.start, ref.end) == (10.5, 20.0)
    assert ref.words == [("Hola,", "Ana"), ("¿qué", "Ana"), ("tal?", "Ana"),
                         ("Bien.", "Luis"), ("mm", "?")]


def test_parse_reference_requires_window(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("Ana: hola\n", encoding="utf-8")
    with pytest.raises(ValueError, match="window"):
        parse_reference(path)


def test_labels_are_mapped_optimally_and_text_decides_the_pairs():
    """Speaker_0/Speaker_1 se asignan a Ana/Luis; una palabra omitida no desplaza al resto."""
    ref = Reference(0, 10, [("Hola", "Ana"), ("qué", "Ana"), ("tal.", "Ana"),
                            ("Bien,", "Luis"), ("gracias.", "Luis"), ("Vale.", "Ana")])
    hyp = _hyp(("hola", "Speaker_0"), ("tal", "Speaker_0"), ("bien", "Speaker_1"),
               ("gracias", "Speaker_0"), ("vale", "Speaker_0"))
    s = score(ref, hyp)
    assert s.mapping == {"Speaker_0": "Ana", "Speaker_1": "Luis"}
    assert (s.matched, s.correct) == (5, 4)
    assert s.errors[0][1:] == ("gracias.", "Luis", "Ana")
    assert (s.ref_unmatched, s.hyp_unmatched) == (1, 0)


def test_doubtful_words_are_not_scored():
    ref = Reference(0, 10, [("sí", "?"), ("vale", "Ana")])
    s = score(ref, _hyp(("sí", "Speaker_0"), ("vale", "Speaker_0")))
    assert (s.matched, s.correct) == (1, 1)

"""Tests de asignación de hablante por palabra, ajuste a frases y división de segmentos."""
from speaker_turns import attribute_speakers, relabel_speakers


def _seg(*words):
    """Segmento a partir de tuplas (palabra, inicio, fin)."""
    ws = [{"word": w, "start": s, "end": e} for w, s, e in words]
    return {"start": ws[0]["start"], "end": ws[-1]["end"],
            "text": " ".join(w["word"] for w in ws), "words": ws}


def _speakers(segments):
    return [(s["speaker"], s["text"]) for s in segments]


def test_segment_with_speaker_change_is_split():
    """Un segmento de Whisper con dos hablantes se divide (antes ganaba uno solo)."""
    seg = _seg(("Hasta", 0.0, 0.4), ("luego.", 0.5, 1.0), ("Adiós.", 1.2, 1.6))
    out = attribute_speakers([seg], [(0.0, 1.1, "A"), (1.1, 2.0, "B")])
    assert _speakers(out) == [("A", "Hasta luego."), ("B", "Adiós.")]


def test_word_in_gap_takes_nearest_turn():
    seg = _seg(("Sí.", 5.0, 5.3))
    out = attribute_speakers([seg], [(0.0, 1.0, "A"), (5.5, 6.0, "B")])
    assert out[0]["speaker"] == "B" and "Speaker_unknown" not in str(out)


def test_island_inside_a_turn_is_fixed():
    """1-2 palabras de otro hablante pegadas en mitad de un turno: error de frontera."""
    seg = _seg(("vamos", 0.0, 0.3), ("a", 0.35, 0.4), ("coger", 0.45, 0.7),
               ("el", 0.75, 0.8), ("martes", 0.85, 1.2), ("como", 1.25, 1.4), ("ejemplo.", 1.45, 1.9))
    out = attribute_speakers([seg], [(0.0, 0.74, "A"), (0.74, 1.21, "B"), (1.21, 2.0, "A")])
    assert _speakers(out) == [("A", "vamos a coger el martes como ejemplo.")]


def test_real_turn_inside_unpunctuated_run_is_kept():
    """Caso verificado de oído: turno real de B sin puntuación entre dos turnos de A.
    La regla anterior por frases se lo asignaba a A."""
    a1 = [(w, i * 0.3, i * 0.3 + 0.2) for i, w in
          enumerate("estos son los datos de la semana pasada y el informe nuevo a ver".split())]
    b = [(w, 4.5 + i * 0.12, 4.5 + i * 0.12 + 0.1) for i, w in
         enumerate("eso es así que nada esas son mis noticias de esta semana".split())]
    a2 = [(w, 7.0 + i * 0.3, 7.0 + i * 0.3 + 0.2) for i, w in
          enumerate("están en la carpeta de siempre".split())]
    seg = _seg(*a1, *b, *a2)
    out = attribute_speakers([seg], [(0.0, 4.2, "A"), (4.4, 6.5, "B"), (6.8, 9.0, "A")])
    assert [s["speaker"] for s in out] == ["A", "B", "A"]
    assert out[1]["text"] == "eso es así que nada esas son mis noticias de esta semana"


def test_interjection_forming_its_own_sentence_is_kept():
    """Una interjección real del otro hablante (frase propia) no se absorbe."""
    seg = _seg(("Si", 0.0, 0.2), ("se", 0.3, 0.4), ("alquilara...", 0.5, 1.0),
               ("¿Y", 1.2, 1.3), ("qué", 1.4, 1.5), ("son", 1.6, 1.7), ("los", 1.8, 1.9),
               ("50?", 2.0, 2.3), ("No,", 2.6, 2.8), ("eran", 2.9, 3.1), ("500.", 3.2, 3.6))
    out = attribute_speakers([seg], [(0.0, 1.1, "A"), (1.1, 2.4, "B"), (2.4, 4.0, "A")])
    assert _speakers(out) == [("A", "Si se alquilara..."), ("B", "¿Y qué son los 50?"),
                              ("A", "No, eran 500.")]


def test_long_minority_inside_sentence_is_kept():
    """Si la parte del otro hablante supera 2 s, se respeta el cambio."""
    seg = _seg(("uno", 0.0, 1.0), ("dos", 1.0, 2.0), ("tres", 2.0, 3.0), ("cuatro", 3.0, 4.0),
               ("cinco", 4.0, 5.0), ("seis.", 5.0, 6.0))
    out = attribute_speakers([seg], [(0.0, 3.5, "A"), (3.5, 6.0, "B")])
    assert [s["speaker"] for s in out] == ["A", "B"]


def _timeline(start, *words, step=0.3, dur=0.2):
    """Tuplas (palabra, inicio, fin) consecutivas desde `start`."""
    return [(w, start + i * step, start + i * step + dur) for i, w in enumerate(words)]


def test_midsentence_phantom_turn_is_fixed():
    """Caso real: turno fantasma de 0,7 s (4 palabras, pausa de 0,4 s) en mitad
    de una frase: la regla básica de islas no lo cubría."""
    seg = _seg(("Okay,", 0.0, 0.3), ("okay.", 0.35, 0.7), ("Then", 1.1, 1.2), ("we", 1.22, 1.26),
               ("can", 1.28, 1.4), ("like", 1.44, 1.54), ("get", 1.58, 1.68),
               ("back", 1.70, 1.98), ("to", 2.02, 2.10), ("you.", 2.5, 2.8))
    out = attribute_speakers([seg], [(0.0, 1.42, "A"), (1.42, 2.12, "B"), (2.12, 3.0, "A")])
    assert _speakers(out) == [("A", "Okay, okay. Then we can like get back to you.")]


def test_midsentence_phantom_closing_the_sentence_is_fixed():
    """Una isla en minúscula que cierra la frase de quien la rodea, con pausas
    cortas a ambos lados ("Ya me lo ‖ sé. ‖ Vamos…"), vuelve a esa persona.
    (En el caso real la pausa posterior era de 2,3 s y la regla no se aplica.)"""
    seg = _seg(*_timeline(0.0, "lo", "dejamos", "así."), *_timeline(1.0, "Ya", "me", "lo"),
               ("sé.", 2.0, 2.2), *_timeline(2.6, "Vamos", "allá,", "pues."))
    out = attribute_speakers([seg], [(0.0, 1.95, "A"), (1.95, 2.3, "B"), (2.3, 3.6, "A")])
    assert _speakers(out) == [("A", "lo dejamos así. Ya me lo sé. Vamos allá, pues.")]


def test_short_turn_after_full_stop_is_kept():
    """La isla ampliada solo vale en mitad de una frase: tras un punto es un turno real."""
    seg = _seg(*_timeline(0.0, "Lo", "vemos", "en", "el", "proyecto."),
               *_timeline(1.6, "y", "luego", "qué", step=0.2, dur=0.15),
               *_timeline(2.4, "Bien,", "sigamos."))
    out = attribute_speakers([seg], [(0.0, 1.5, "A"), (1.5, 2.3, "B"), (2.3, 3.5, "A")])
    assert [s["speaker"] for s in out] == ["A", "B", "A"]


def test_sentence_tail_given_to_next_speaker_returns():
    """Caso real: "…it's ‖ fine. Exactly." → "fine." vuelve a quien dijo "it's"."""
    seg = _seg(*_timeline(0.0, "It's", "not", "different", "for", "each", "sample,"),
               ("it's", 2.0, 2.3), ("fine.", 2.4, 2.65),
               *_timeline(3.3, "Exactly.", "That", "is", "what", "we", "need."))
    out = attribute_speakers([seg], [(0.0, 2.45, "A"), (2.45, 5.5, "B")])
    assert _speakers(out) == [("A", "It's not different for each sample, it's fine."),
                              ("B", "Exactly. That is what we need.")]


def test_sentence_start_given_to_previous_speaker_moves():
    """Caso real: "…from. We ‖ ordered…" → "We" pasa a quien sigue."""
    seg = _seg(*_timeline(0.0, "for", "buying", "the", "things", "from."), ("We", 1.6, 1.78),
               *_timeline(2.2, "ordered", "the", "new", "chairs", "yesterday."))
    out = attribute_speakers([seg], [(0.0, 2.0, "A"), (2.0, 4.0, "B")])
    assert _speakers(out) == [("A", "for buying the things from."),
                              ("B", "We ordered the new chairs yesterday.")]


def test_one_word_phantom_does_not_take_the_sentence_end():
    """Caso real: "…files ‖ in ‖ the archive." — el "in" suelto (pausa larga antes,
    no es isla) no se lleva "the archive.": la frase no empezó en su turno."""
    seg = _seg(*_timeline(0.0, "We", "got", "almost", "30k", "files"), ("in", 2.0, 2.12),
               *_timeline(2.6, "the", "archive.", "So", "that", "means", "faster."))
    out = attribute_speakers([seg], [(0.0, 1.5, "A"), (1.9, 2.3, "B"), (2.3, 4.5, "A")])
    assert [s["speaker"] for s in out] == ["A", "B", "A"]
    assert out[2]["text"].startswith("the archive.")


def test_reply_after_long_pause_is_kept():
    """Caso real: "…no, ‖ (1,2 s) no. What I mean…" es del otro hablante."""
    seg = _seg(*_timeline(0.0, "we", "talked", "about", "the", "results,", "no,"),
               ("no.", 2.9, 3.1), *_timeline(3.5, "What", "I", "mean", "is", "this."))
    out = attribute_speakers([seg], [(0.0, 1.8, "A"), (2.8, 5.0, "B")])
    assert _speakers(out) == [("A", "we talked about the results, no,"),
                              ("B", "no. What I mean is this.")]


def test_overlapped_word_glued_to_the_neighbour_goes_back_to_it():
    """Caso real: "…¿vale? ‖ Es ‖ decir, …" todo de A; B dice "hm" justo en "Es" y la
    diarización oye a los dos. Sin solape (respuesta real tras la pausa) no cambia."""
    seg = _seg(*_timeline(0.0, "Lo", "miramos", "el", "lunes,", "¿vale?"), ("Es", 2.2, 2.3),
               *_timeline(2.3, "decir,", "con", "más", "calma."))
    turns = [(0.0, 1.5, "A"), (2.1, 2.3, "B"), (2.3, 3.5, "A")]

    def overlap(label, start, end):
        return 1.0 if label == "A" else 0.0

    out = attribute_speakers([seg], turns, overlap)
    assert _speakers(out) == [("A", "Lo miramos el lunes, ¿vale? Es decir, con más calma.")]
    words = [(w["word"], w["start"], w["end"]) for w in seg["words"]]
    out = attribute_speakers([_seg(*words)], turns, lambda label, start, end: 0.0)
    assert [s["speaker"] for s in out] == ["A", "B", "A"]


def test_untimed_words_inherit_and_failed_segments_survive():
    """Palabras sin timestamps heredan hablante; un segmento sin palabras se conserva."""
    seg = _seg(("Son", 0.0, 0.3), ("50.000", 0.4, 0.9))
    del seg["words"][1]["start"], seg["words"][1]["end"]
    failed = {"start": 2.0, "end": 2.5, "text": "texto sin alinear", "words": []}
    out = attribute_speakers([seg, failed], [(0.0, 1.0, "A"), (2.0, 3.0, "B")])
    assert _speakers(out) == [("A", "Son 50.000"), ("B", "texto sin alinear")]


def test_relabel_by_order_of_appearance():
    segs = [{"speaker": "SPEAKER_03", "words": [{"word": "a", "speaker": "SPEAKER_03"}]},
            {"speaker": "SPEAKER_00", "words": []}, {"speaker": "SPEAKER_03", "words": []}]
    mapping = relabel_speakers(segs)
    assert mapping == {"SPEAKER_03": "Speaker_0", "SPEAKER_00": "Speaker_1"}
    assert [s["speaker"] for s in segs] == ["Speaker_0", "Speaker_1", "Speaker_0"]
    assert segs[0]["words"][0]["speaker"] == "Speaker_0"

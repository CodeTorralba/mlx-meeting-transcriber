"""Hablante por palabra a partir de los turnos de la diarización, con correcciones de frontera.

1. Cada palabra recibe el hablante del turno con el que más solapa (o del más cercano).
2. Islas: 1-2 palabras de otro hablante pegadas en mitad de un turno son un
   error de frontera y vuelven a quien habla alrededor. En mitad de una frase
   (la palabra anterior no la cierra y la isla empieza en minúscula) se admiten
   hasta 4 palabras: son los turnos fantasma que crea la diarización cuando el
   otro dice "sí"/"yeah" por encima ("Then we can ‖ like get back to ‖ ...").
   Fragmentos mayores se respetan: una regla anterior que unificaba el hablante
   por frases se comía turnos reales cuando el ASR dejaba de puntuar.
3. Bordes de frase: si el cambio de hablante cae a 1-3 palabras de un punto,
   esas palabras pasan a la frase a la que pertenecen ("…it's ‖ fine. Exactly.",
   "…from. We ‖ ordered…"). La diarización suele cambiar unas décimas tarde
   o pronto. Solo con puntuación a ambos lados y pausas cortas.
4. Solapes: 1-2 palabras de un hablante pasan al vecino si van pegadas a sus
   palabras (sin fin de frase entre ellas) y la diarización lo oye hablando
   también durante ellas. Es el "hm" o el ruido del otro justo cuando alguien
   retoma tras una pausa ("¿vale? ‖ Es ‖ decir, …"): en el solape gana por
   centésimas el que no habla, y las islas no actúan por la pausa de antes.
   Sin solape (una respuesta real tras una pausa) no cambia nada.
5. Cada segmento se divide donde cambia el hablante.
"""
import bisect
import re

SENTENCE_END = re.compile(r"[.?!…]['\"”»)]*$")

# Islas de otro hablante que se consideran error de frontera
MAX_ISLAND_WORDS = 2
MAX_ISLAND_SECONDS = 1.0
MAX_ISLAND_GAP = 0.3
# Islas en mitad de una frase ("turnos fantasma" de la diarización)
MAX_MIDSENTENCE_ISLAND_WORDS = 4
MAX_MIDSENTENCE_ISLAND_GAP = 0.5

# Palabras en el borde de una frase asignadas al hablante equivocado
MAX_EDGE_WORDS = 3
MAX_EDGE_SECONDS = 1.5
MAX_EDGE_GAP = 0.6

# Regla 4: el vecino tiene que estar activo en al menos esta fracción de las palabras
MIN_OVERLAP_SHARE = 0.5

FALLBACK_SPEAKER = "SPEAKER_00"


class _TurnIndex:
    """Turnos sin solapes entre sí, consultables por intervalo en O(log n)."""

    def __init__(self, turns: list[tuple[float, float, str]]):
        self._turns = sorted(turns)
        self._starts = [t[0] for t in self._turns]

    def speaker_for(self, start: float, end: float) -> str | None:
        """Hablante con más solape en [start, end] o, si no hay, el más cercano."""
        if not self._turns:
            return None
        hi = bisect.bisect_left(self._starts, end)  # turnos que empiezan antes de `end`
        best, best_overlap = None, 0.0
        for i in range(hi - 1, -1, -1):
            t_start, t_end, label = self._turns[i]
            if t_end <= start:
                break  # sin solapes entre turnos: los anteriores tampoco solapan
            overlap = min(t_end, end) - max(t_start, start)
            if overlap > best_overlap:
                best, best_overlap = label, overlap
        if best is not None:
            return best
        candidates = []
        if hi > 0:
            candidates.append((start - self._turns[hi - 1][1], self._turns[hi - 1][2]))
        if hi < len(self._turns):
            candidates.append((self._turns[hi][0] - end, self._turns[hi][2]))
        return min(candidates)[1]


def _assign(segments: list[dict], index: _TurnIndex) -> None:
    """Asigna "speaker" a cada palabra y segmento (in-place)."""
    for seg in segments:
        seg_speaker = index.speaker_for(seg["start"], seg["end"]) or FALLBACK_SPEAKER
        words = seg.get("words", [])
        for word in words:
            if "start" in word:
                end = word.get("end", word["start"])
                word["speaker"] = index.speaker_for(word["start"], end) or seg_speaker
        # Palabras sin timestamps: heredan de la palabra temporizada más cercana
        last = None
        for word in words:
            last = word.get("speaker", last)
            if last is not None:
                word.setdefault("speaker", last)
        for word in words:
            word.setdefault("speaker", seg_speaker)
        seg["speaker"] = seg_speaker


def _ends_sentence(word: dict) -> bool:
    return bool(SENTENCE_END.search(word["word"].strip()))


def _starts_upper(word: dict) -> bool:
    for ch in word["word"]:
        if ch.isalpha():
            return ch.isupper()
    return False


def _timed(*words: dict) -> bool:
    return all("start" in w and "end" in w for w in words)


def _runs(words: list[dict]) -> list[list[dict]]:
    """Palabras consecutivas del mismo hablante (las listas comparten los dicts)."""
    runs: list[list[dict]] = []
    for w in words:
        if runs and runs[-1][0]["speaker"] == w["speaker"]:
            runs[-1].append(w)
        else:
            runs.append([w])
    return runs


def _is_island(prev: list[dict], run: list[dict], nxt: list[dict]) -> bool:
    """Regla 2. Las pausas cuentan a ambos lados: con un silencio largo detrás puede ser
    un cambio de turno real con la primera palabra mal asignada (lo corrige la regla 3)."""
    if prev[0]["speaker"] != nxt[0]["speaker"] or len(run) > MAX_MIDSENTENCE_ISLAND_WORDS:
        return False
    if not _timed(prev[-1], *run, nxt[0]):
        return False
    if run[-1]["end"] - run[0]["start"] > MAX_ISLAND_SECONDS:
        return False
    gap = max(run[0]["start"] - prev[-1]["end"], nxt[0]["start"] - run[-1]["end"])
    if len(run) <= MAX_ISLAND_WORDS and gap <= MAX_ISLAND_GAP and not _ends_sentence(run[-1]):
        return True
    mid_sentence = not _ends_sentence(prev[-1]) and not _starts_upper(run[0])
    return mid_sentence and gap <= MAX_MIDSENTENCE_ISLAND_GAP


def _fix_islands(words: list[dict]) -> int:
    runs = _runs(words)
    changed = 0
    for i in range(1, len(runs) - 1):
        prev, run, nxt = runs[i - 1], runs[i], runs[i + 1]
        if _is_island(prev, run, nxt):
            for w in run:
                w["speaker"] = prev[0]["speaker"]
            changed += len(run)
    return changed


def _edge_words(a: list[dict], b: list[dict]) -> tuple[list[dict], str] | None:
    """Regla 3 entre el turno `a` y el siguiente `b`: (palabras a mover, nuevo hablante) o None.

    Exige que la frase empiece en `a` (o acabe en `b`): así un turno fantasma de una
    palabra no se lleva el final de la frase ("…files ‖ in ‖ the archive.").
    Si las dos direcciones son posibles, es ambiguo y no se mueve nada.
    """
    if _ends_sentence(a[-1]) or _starts_upper(b[0]):
        return None
    tail = next((k for k in range(1, min(MAX_EDGE_WORDS, len(b) - 1) + 1)
                 if _ends_sentence(b[k - 1])), None)
    sentence_starts_in_a = _starts_upper(a[0]) or any(_ends_sentence(w) for w in a[:-1])
    if tail is not None and not (_starts_upper(b[tail]) and sentence_starts_in_a):
        tail = None
    head = next((m for m in range(1, min(MAX_EDGE_WORDS, len(a) - 1) + 1)
                 if _ends_sentence(a[-m - 1])), None)
    sentence_ends_in_b = any(_ends_sentence(w) for w in b)
    if head is not None and not (_starts_upper(a[-head]) and sentence_ends_in_b):
        head = None
    if (tail is None) == (head is None):  # nada que mover, o ambiguo
        return None
    moved, speaker = (b[:tail], a[0]["speaker"]) if tail else (a[-head:], b[0]["speaker"])
    if not _timed(a[-1], b[0], *moved):
        return None
    if moved[-1]["end"] - moved[0]["start"] > MAX_EDGE_SECONDS:
        return None
    if b[0]["start"] - a[-1]["end"] > MAX_EDGE_GAP:
        return None
    return moved, speaker


def _fix_sentence_edges(words: list[dict]) -> int:
    runs = _runs(words)
    moved_ids: set[int] = set()
    changed = 0
    for a, b in zip(runs, runs[1:]):
        if id(a[-1]) in moved_ids or id(b[0]) in moved_ids:
            continue
        found = _edge_words(a, b)
        if found is None:
            continue
        moved, speaker = found
        for w in moved:
            w["speaker"] = speaker
            moved_ids.add(id(w))
        changed += len(moved)
    return changed


def _fix_overlapped_runs(words: list[dict], active_share) -> int:
    """Regla 4. Decide todos los cambios antes de aplicarlos (no se encadenan)."""
    runs = _runs(words)
    moves = []
    for r, run in enumerate(runs):
        if len(run) > MAX_ISLAND_WORDS or not _timed(*run) \
                or run[-1]["end"] - run[0]["start"] > MAX_ISLAND_SECONDS:
            continue
        neighbours = [(runs[r + 1], "next")] if r + 1 < len(runs) else []
        neighbours += [(runs[r - 1], "prev")] if r > 0 else []
        for nb, side in neighbours:
            if side == "next":
                glued = (_timed(nb[0]) and not _ends_sentence(run[-1])
                         and nb[0]["start"] - run[-1]["end"] <= MAX_ISLAND_GAP)
            else:
                glued = (_timed(nb[-1]) and not _ends_sentence(nb[-1])
                         and run[0]["start"] - nb[-1]["end"] <= MAX_ISLAND_GAP)
            speaker = nb[0]["speaker"]
            if glued and active_share(speaker, run[0]["start"], run[-1]["end"]) >= MIN_OVERLAP_SHARE:
                moves.append((run, speaker))
                break
    for run, speaker in moves:
        for w in run:
            w["speaker"] = speaker
    return sum(len(run) for run, _ in moves)


def _split_by_speaker(segments: list[dict]) -> list[dict]:
    result = []
    for seg in segments:
        words = seg.get("words", [])
        groups: list[list[dict]] = []
        for w in words:
            if groups and groups[-1][0]["speaker"] == w["speaker"]:
                groups[-1].append(w)
            else:
                groups.append([w])
        if len(groups) <= 1:
            if groups:
                seg["speaker"] = groups[0][0]["speaker"]
            result.append(seg)
            continue
        for group in groups:
            timed = [w for w in group if "start" in w]
            result.append({
                "start": timed[0]["start"] if timed else seg["start"],
                "end": timed[-1]["end"] if timed else seg["end"],
                "text": " ".join(w["word"].strip() for w in group),
                "speaker": group[0]["speaker"],
                "words": group,
            })
    return result


def attribute_speakers(segments: list[dict], turns: list[tuple[float, float, str]],
                       active_share=None) -> list[dict]:
    """Segmentos nuevos con un único hablante cada uno (y "speaker" en cada palabra).

    `active_share(etiqueta, inicio, fin)`: fracción del tramo en que la diarización
    oye a ese hablante (DiarizationResult.active_share). Sin ella no se aplica la regla 4.
    """
    _assign(segments, _TurnIndex(turns))
    words = [w for s in segments for w in s.get("words", []) if "speaker" in w]
    # Primero las islas: un turno fantasma en mitad de una frase parecería
    # un "inicio de frase cedido" en el borde y se corregiría al revés.
    _fix_islands(words)
    _fix_sentence_edges(words)
    if active_share is not None:
        _fix_overlapped_runs(words, active_share)
    return _split_by_speaker(segments)


def relabel_speakers(segments: list[dict]) -> dict[str, str]:
    """Renombra in-place las etiquetas a Speaker_N por orden de aparición; devuelve el mapa."""
    mapping: dict[str, str] = {}
    for seg in segments:
        mapping.setdefault(seg["speaker"], f"Speaker_{len(mapping)}")
    for seg in segments:
        seg["speaker"] = mapping[seg["speaker"]]
        for w in seg.get("words", []):
            if w.get("speaker") in mapping:
                w["speaker"] = mapping[w["speaker"]]
    return mapping

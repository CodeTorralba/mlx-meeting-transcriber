"""Glosario de correcciones fijas de términos, sin tocar los tiempos de las palabras.

Fichero UTF-8 con una corrección por línea, `incorrecto => correcto`; las líneas
que empiezan por `#` son comentarios. Cualquier lado puede tener varias palabras;
una frase solo se reconoce si no hay puntuación entre sus palabras ("micro, ondas"
no cambia). Ignora mayúsculas y conserva la puntuación de los extremos.
"""
import re
from pathlib import Path

_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$")


def _core(token: str) -> str:
    """Palabra sin puntuación en los extremos, en minúsculas."""
    return _EDGE.match(token).group(2).lower()


def load_glossary(path: str | Path) -> list[tuple[list[str], str]]:
    """[(palabras a buscar en minúsculas, sustitución)]. ValueError si una línea no es válida."""
    rules = []
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" not in line:
            raise ValueError(f"{path}:{n}: se esperaba 'incorrecto => correcto'")
        wrong, right = (part.strip() for part in line.split("=>", 1))
        pattern = [_core(t) for t in wrong.split()]
        if not pattern or not right or not all(pattern):
            raise ValueError(f"{path}:{n}: corrección vacía")
        rules.append((pattern, right))
    # las más largas primero: "micro ondas" antes que "micro"
    return sorted(rules, key=lambda r: -len(r[0]))


def _matches(span: list[dict], pattern: list[str]) -> bool:
    if len(span) != len(pattern) or [_core(w["word"]) for w in span] != pattern:
        return False
    inner = [_EDGE.match(w["word"]) for w in span]
    return all(not m.group(3) for m in inner[:-1]) and all(not m.group(1) for m in inner[1:])


def _replacement(span: list[dict], right: str) -> list[dict]:
    """Una palabra por palabra de `right`, repartiendo el tiempo del tramo sustituido."""
    lead = _EDGE.match(span[0]["word"]).group(1)
    trail = _EDGE.match(span[-1]["word"]).group(3)
    tokens = right.split()
    tokens[0] = lead + tokens[0]
    tokens[-1] = tokens[-1] + trail  # con una sola palabra, conserva ambos
    start, end = span[0].get("start"), span[-1].get("end")
    out = []
    for k, token in enumerate(tokens):
        word = dict(span[0], word=token)
        if start is not None and end is not None:
            step = (end - start) / len(tokens)
            word["start"], word["end"] = round(start + k * step, 3), round(start + (k + 1) * step, 3)
        out.append(word)
    return out


def _apply_to_words(words: list[dict], rules: list[tuple[list[str], str]]) -> tuple[list[dict], int]:
    out, i, changes = [], 0, 0
    while i < len(words):
        for pattern, right in rules:
            span = words[i:i + len(pattern)]
            if _matches(span, pattern):
                out += _replacement(span, right)
                i += len(pattern)
                changes += 1
                break
        else:
            out.append(words[i])
            i += 1
    return out, changes


def apply_glossary(segments: list[dict], rules: list[tuple[list[str], str]]) -> int:
    """Corrige in-place palabras y texto de cada segmento; devuelve el número de sustituciones."""
    total = 0
    for seg in segments:
        words, changes = _apply_to_words(seg.get("words", []), rules)
        if changes:
            seg["words"] = words
            seg["text"] = " ".join(w["word"] for w in words)
            total += changes
    return total

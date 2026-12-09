"""Atribución de hablante frente a fragmentos corregidos a mano (`output/reference/`).

Referencia: líneas `[mm:ss.s] Hablante: texto` y la cabecera `# window: inicio-fin`
(segundos del original); `?` marca palabras dudosas, que no se puntúan.
Las palabras se emparejan por texto, no por tiempo: por tiempo se cargaban a un
ASR los desfases y omisiones de otro. Las etiquetas se asignan de forma óptima
(algoritmo húngaro), como en las métricas de diarización.

Uso: python -m evaluation [--hyp-dir output] [--errors] [nombres...]
"""
import argparse
import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNSCORED = {"?", "??"}
_LINE = re.compile(r"^(?:\[[^\]]*\]\s*)?([^:]+):\s*(.*)$")


@dataclass
class Reference:
    start: float
    end: float
    words: list[tuple[str, str]]  # (palabra, hablante)


@dataclass
class Score:
    matched: int = 0
    correct: int = 0
    ref_unmatched: int = 0
    hyp_unmatched: int = 0
    mapping: dict[str, str] = field(default_factory=dict)
    errors: list[tuple[float, str, str, str]] = field(default_factory=list)  # (t, palabra, ref, hyp)

    @property
    def accuracy(self) -> float:
        return 100.0 * self.correct / self.matched if self.matched else 0.0


def normalize(token: str) -> str:
    return re.sub(r"[^\w'’]+", "", token.lower())


def parse_reference(path: str | Path) -> Reference:
    """ValueError si falta `# window:` o una línea no tiene `Hablante:`."""
    start = end = None
    words: list[tuple[str, str]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# window:"):
            a, b = line.split(":", 1)[1].split("-")
            start, end = float(a), float(b)
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"{path}: linea sin 'Hablante:': {line}")
        words += [(tok, m.group(1).strip()) for tok in m.group(2).split() if normalize(tok)]
    if start is None:
        raise ValueError(f"{path}: falta la cabecera '# window: inicio-fin'")
    return Reference(start, end, words)


def hypothesis_words(data: dict, start: float, end: float, margin: float = 1.0) -> list[dict]:
    """Palabras temporizadas del JSON del pipeline dentro del tramo (± margen)."""
    out = []
    for seg in data["segments"]:
        for w in seg.get("words", []):
            t = w.get("start", seg["start"])
            if start - margin <= t <= end + margin and normalize(w["word"]):
                out.append({"word": w["word"].strip(), "start": t,
                            "speaker": w.get("speaker", seg.get("speaker"))})
    return out


def _optimal_mapping(pairs: list[tuple[str, str]]) -> dict[str, str]:
    from scipy.optimize import linear_sum_assignment

    hyp = sorted({h for h, _ in pairs})
    ref = sorted({r for _, r in pairs})
    counts = np.zeros((len(hyp), len(ref)))
    for h, r in pairs:
        counts[hyp.index(h), ref.index(r)] += 1
    rows, cols = linear_sum_assignment(-counts)
    return {hyp[i]: ref[j] for i, j in zip(rows, cols)}


def score(reference: Reference, hyp: list[dict]) -> Score:
    """Empareja por texto y puntúa el hablante de cada palabra emparejada."""
    ref_norm = [normalize(t) for t, _ in reference.words]
    hyp_norm = [normalize(w["word"]) for w in hyp]
    matcher = difflib.SequenceMatcher(a=ref_norm, b=hyp_norm, autojunk=False)
    pairs: list[tuple[int, int]] = []
    result = Score()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            pairs += [(i1 + k, j1 + k) for k in range(i2 - i1)]
        else:
            result.ref_unmatched += i2 - i1
            result.hyp_unmatched += j2 - j1
    scored = [(i, j) for i, j in pairs if reference.words[i][1] not in UNSCORED]
    result.mapping = _optimal_mapping([(hyp[j]["speaker"], reference.words[i][1]) for i, j in scored])
    for i, j in scored:
        token, ref_spk = reference.words[i]
        hyp_spk = result.mapping.get(hyp[j]["speaker"], hyp[j]["speaker"])
        result.matched += 1
        if hyp_spk == ref_spk:
            result.correct += 1
        else:
            result.errors.append((hyp[j]["start"], token, ref_spk, hyp_spk))
    return result


def evaluate(hyp_json: str | Path, reference_txt: str | Path) -> Score:
    reference = parse_reference(reference_txt)
    data = json.loads(Path(hyp_json).read_text(encoding="utf-8"))
    return score(reference, hypothesis_words(data, reference.start, reference.end))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="Fragmentos (por defecto, todos los de --ref-dir)")
    parser.add_argument("--ref-dir", default="output/reference")
    parser.add_argument("--hyp-dir", default="output")
    parser.add_argument("--errors", action="store_true", help="Listar las palabras mal atribuidas")
    args = parser.parse_args()
    names = args.names or sorted(p.stem for p in Path(args.ref_dir).glob("*.txt"))
    print("| fragmento | palabras emparejadas | hablante correcto | sin pareja (ref / hip) |")
    print("|---|---|---|---|")
    total = Score()
    for name in names:
        s = evaluate(Path(args.hyp_dir) / f"{name}.json", Path(args.ref_dir) / f"{name}.txt")
        print(f"| {name} | {s.matched} | {s.accuracy:.2f} % ({s.matched - s.correct} mal) | "
              f"{s.ref_unmatched} / {s.hyp_unmatched} |")
        total.matched += s.matched
        total.correct += s.correct
        total.ref_unmatched += s.ref_unmatched
        total.hyp_unmatched += s.hyp_unmatched
        if args.errors:
            for t, token, ref_spk, hyp_spk in s.errors:
                minutes, seconds = divmod(round(t, 1), 60)  # redondear antes: 59,98 → 01:00.0
                print(f"    {int(minutes):02d}:{seconds:04.1f} {token!r}: {hyp_spk} (ref. {ref_spk})")
    print(f"| total | {total.matched} | {total.accuracy:.2f} % ({total.matched - total.correct} mal) | "
          f"{total.ref_unmatched} / {total.hyp_unmatched} |")


if __name__ == "__main__":
    main()

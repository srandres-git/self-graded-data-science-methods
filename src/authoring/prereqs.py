"""Hidden-prerequisite warnings (style.md, "No hidden prerequisites").

Hints and failure messages may *apply* what the text taught, never *introduce* it. This module lists, for
each exercise, the functions and keyword arguments that its hints or failure messages name but that appear
nowhere the learner has seen before the exercise: the notebook's cells above it (and its own stub), or any
earlier notebook. Heuristic: it warns, it never fails. Some warnings are intended (a ★ that asks the
learner to look something up); judge each one.

    python src/authoring/prereqs.py              # every notebook
    python src/authoring/prereqs.py m02/01       # some
"""
from __future__ import annotations

import ast
import builtins
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ROOT / "notebooks"
GRADERS = ROOT / "src" / "selfgrade"

# A call is written with no space before "(": `pchisq(`. Prose has one: "characters (".
CALL_RE = re.compile(r"(?<![\w.$])((?:[A-Za-z_][\w]*(?:::|\.))*[A-Za-z_][\w]*)\(")
# A keyword argument, with its value when that's a literal string: `kind='stable'` is new even if `kind=` isn't.
KWARG_RE = re.compile(r"""[(,]\s*([A-Za-z_][\w.]*)\s*=(?!=)\s*(?:(['"])([\w.-]+)\2)?""")
ID_RE = re.compile(r"""\b(?:check|predict)\(\s*["']([^"']+)["']""")
R_STRING_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')

# Plain-language words that look like calls in prose ("the share (a number...)") or that every learner knows.
IGNORE = set(dir(builtins)) | {
    "c", "list", "length", "sum", "mean", "function", "if", "for", "return", "names", "nrow", "ncol",
    "is.na", "rep", "seq", "seq_along", "print", "paste", "sprintf", "exp", "log", "sqrt", "max", "min",
    "abs", "round", "library", "todo", "check", "hint", "predict", "progress", "the", "a", "an", "and",
    "or", "is", "it", "its", "so", "with", "per", "e.g", "i.e", "not", "one", "each",
}


def _cells(nb: dict) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def _visible_before(nb: dict, ex_id: str) -> str:
    """Every cell up to and including the one that checks `ex_id` (its stub)."""
    out = []
    for _, src in _cells(nb):
        out.append(src)
        if ex_id in {m.group(1) for m in ID_RE.finditer(src)}:
            break
    return "\n".join(out)


def _exercise_texts_py(source: str) -> dict[str, list[str]]:
    """id -> hints + every string literal in the check's body (its failure and success messages)."""
    texts: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "exercise"
                    and dec.args and isinstance(dec.args[0], ast.Constant)):
                strings = [s.value for kw in dec.keywords if kw.arg == "hints"
                           for s in ast.walk(kw.value) if isinstance(s, ast.Constant) and isinstance(s.value, str)]
                strings += [s.value for s in ast.walk(node) if isinstance(s, ast.Constant) and isinstance(s.value, str)]
                texts[dec.args[0].value] = strings
    return texts


def _exercise_texts_r(source: str) -> dict[str, list[str]]:
    """Same for an R grader: each top-level exercise("id", ...) block runs to the next exercise/prediction."""
    starts = [(m.start(), m.group(1)) for m in re.finditer(r'(?m)^exercise\(\s*"([^"]+)"', source)]
    ends = sorted(m.start() for m in re.finditer(r"(?m)^(?:exercise|prediction)\(", source)) + [len(source)]
    texts = {}
    for start, ex_id in starts:
        end = next(e for e in ends if e > start)
        block = source[start:end]
        texts[ex_id] = [s.replace('\\"', '"') for s in R_STRING_RE.findall(block)][1:]  # [0] is the id
    return texts


def _tokens(text: str) -> set[tuple[str, str]]:
    toks = {("call", m.group(1)) for m in CALL_RE.finditer(text)}
    toks |= {("kwarg", m.group(1)) for m in KWARG_RE.finditer(text)}
    toks |= {("value", f"{m.group(1)}={m.group(3)}") for m in KWARG_RE.finditer(text) if m.group(3)}
    return toks


def _names(tok: str, lang: str) -> set[str]:
    """`pd.Series` also counts as seen if `Series` was; in R a dot is part of the name (`lower.tail`)."""
    tail = tok.split("::")[-1]
    return {tok, tail} | ({tail.split(".")[-1]} if lang != "R" else set())


def _seen(kind: str, tok: str, corpus: str, lang: str) -> bool:
    if kind == "value":
        name, value = tok.split("=", 1)
        return bool(re.search(rf"""{re.escape(name)}\s*=\s*['"]{re.escape(value)}['"]""", corpus))
    # In Python a method may follow a dot (`.sort_values(`); in R a dot is part of the name.
    before = r"(?<![\w.])" if lang == "R" else r"(?<![\w])"
    for n in map(re.escape, _names(tok, lang)):
        in_code_span = re.search(rf"`[^`\n]*{before}{n}\b[^`\n]*`", corpus)
        if in_code_span or re.search(rf"{before}{n}\s*{'=' if kind == 'kwarg' else '[(]'}", corpus):
            return True
    return False


def hidden_prereqs(nb: dict, grader_source: str, earlier: list[dict]) -> dict[str, list[str]]:
    """id -> names its hints/messages use that nothing before the exercise shows."""
    lang = nb["metadata"]["selfgrade"].get("language", "python")
    texts = (_exercise_texts_r if lang == "R" else _exercise_texts_py)(grader_source)
    before_nb = "\n".join(src for e in earlier for _, src in _cells(e))
    found = {}
    for ex_id, strings in texts.items():
        corpus = before_nb + "\n" + _visible_before(nb, ex_id)
        missing = sorted({{"kwarg": f"{t}=", "value": t}.get(k, f"{t}()")
                          for s in strings for k, t in _tokens(s)
                          if t not in IGNORE and t.split(".")[-1] not in IGNORE and not t.isupper()
                          and not _seen(k, t, corpus, lang)})
        if missing:
            found[ex_id] = missing
    return found


def notebook_paths() -> list[Path]:
    return sorted(NOTEBOOKS.glob("m*/[0-9][0-9]_*.ipynb"))


def grader_path(nb: dict) -> Path:
    g = nb["metadata"]["selfgrade"]["grader"]
    if nb["metadata"]["selfgrade"].get("language") == "R":
        return GRADERS / f"{g}.R"
    return ROOT / "src" / (g.replace(".", "/") + ".py")


def warnings_for(nb_path: Path) -> dict[str, list[str]]:
    paths = notebook_paths()
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    nb = load(nb_path)
    earlier = [load(p) for p in paths[:paths.index(nb_path.resolve())]] if nb_path.resolve() in paths else []
    return hidden_prereqs(nb, grader_path(nb).read_text(encoding="utf-8"), earlier)


def format_warnings(found: dict[str, list[str]]) -> list[str]:
    return [f"   ⚠️ hidden prerequisite? {ex_id}: {', '.join(names)}" for ex_id, names in found.items()]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sel = sys.argv[1:]
    for p in notebook_paths():
        nb_id = json.loads(p.read_text(encoding="utf-8"))["metadata"]["selfgrade"]["nb"]
        if sel and nb_id not in sel:
            continue
        print(f"== {nb_id}")
        print("\n".join(format_warnings(warnings_for(p.resolve()))) or "   no warnings")

"""Helpers the build and verify scripts use for R notebooks (they run R through Rscript)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

from selfgrade import rsetup  # noqa: E402  (the caller has put src/ on sys.path)

R_ENV = {"SELFGRADE_ROOT": str(ROOT).replace("\\", "/"), "SELFGRADE_NO_LOG": "1", "SELFGRADE_NO_GUARD": "1"}


def rscript() -> Path:
    r = rsetup.find_rscript()
    if r is None:
        raise SystemExit("R notebooks need R: install it, then run `python -m selfgrade setup-r`.")
    return r


@lru_cache(maxsize=None)
def registry(grader: str) -> dict:
    """{nb, title, packages, exercises: [{id, challenge}], predictions: [ids]} of an R grading file."""
    root = str(ROOT).replace("\\", "/")
    code = f"""
core <- new.env(parent = globalenv())
sys.source("{root}/src/selfgrade/R/core.R", envir = core, keep.source = FALSE, toplevel.env = core)
core$sg_init("{root}")
cat("REGISTRY=", core$sg_registry_json("{grader}"), "\\n", sep = "")
"""
    r = rsetup.run_r(code, rscript(), env=R_ENV, timeout=600)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("REGISTRY=")), None)
    if line is None:
        raise RuntimeError(f"could not load R grader {grader!r}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return json.loads(line.split("=", 1)[1])


def run_script(path: Path, *args: str, timeout: int = 1800):
    import subprocess
    return subprocess.run([str(rscript()), str(path), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout,
                          env={**os.environ, **R_ENV})

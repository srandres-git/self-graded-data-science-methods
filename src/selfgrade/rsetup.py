"""R support: find R, install what the R notebooks need, register the R kernel, report problems.

    python -m selfgrade setup-r     # one-time setup (run it again when the changelog says so)
    python -m selfgrade doctor      # what's installed, what's missing, and how to fix it

The R notebooks need four things:
  1. R itself (https://cran.r-project.org), found on PATH or in its usual install folders;
  2. the R packages listed in src/selfgrade/R/packages.txt;
  3. the small R package `selfgrade` (src/selfgrade/R/pkg), which finds this repository and loads the
     grading engine src/selfgrade/R/core.R. The engine stays in the repository, so updates need no reinstall;
  4. a Jupyter kernel named "ir" that VS Code and Jupyter use to run R notebooks.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import repo_root

KERNEL_NAME = "ir"
CRAN = "https://cloud.r-project.org"


def _r_dir() -> Path:
    return Path(__file__).resolve().parent / "R"


def required_packages() -> list[str]:
    out = []
    for line in (_r_dir() / "packages.txt").read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            out.append(name)
    return out


def loader_version() -> str:
    for line in (_r_dir() / "pkg" / "DESCRIPTION").read_text(encoding="utf-8").splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return "?"


# ---------------------------------------------------------------------------
# Finding and running R
# ---------------------------------------------------------------------------


def find_rscript() -> Path | None:
    """SELFGRADE_RSCRIPT, then PATH, then the usual install folders (newest version first)."""
    env = os.environ.get("SELFGRADE_RSCRIPT")
    if env and Path(env).is_file():
        return Path(env)
    found = shutil.which("Rscript")
    if found:
        return Path(found)
    if platform.system() == "Windows":
        patterns = [os.path.expandvars(r"%LOCALAPPDATA%\Programs\R\R-*\bin\Rscript.exe"),
                    os.path.expandvars(r"%ProgramFiles%\R\R-*\bin\Rscript.exe"),
                    os.path.expanduser(r"~\Documents\R\R-*\bin\Rscript.exe")]
    else:
        patterns = ["/usr/local/bin/Rscript", "/opt/homebrew/bin/Rscript",
                    "/Library/Frameworks/R.framework/Resources/bin/Rscript"]
    hits = [Path(h) for p in patterns for h in glob.glob(p)]
    if not hits:
        return None

    def version_key(p: Path):
        name = next((part for part in p.parts if part.startswith("R-")), "R-0")
        return tuple(int(x) if x.isdigit() else 0 for x in name[2:].split("."))
    return max(hits, key=version_key)


def run_r(code: str, rscript: Path | None = None, env: dict | None = None,
          timeout: int = 3600) -> subprocess.CompletedProcess:
    rscript = rscript or find_rscript()
    if rscript is None:
        raise RuntimeError("R not found")
    # The code goes through a file: on Windows, `Rscript -e` mangles quotes when it re-launches R.
    # No --vanilla: the user's .Renviron (e.g. a custom R_LIBS_USER) must apply, as it does in the kernel.
    fd, path = tempfile.mkstemp(suffix=".R")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        return subprocess.run([str(rscript), path], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout,
                              env={**os.environ, **(env or {})})
    finally:
        os.unlink(path)


def _r_str(s: str | Path) -> str:
    """A path or string as an R string literal (forward slashes, escaped quotes)."""
    return '"' + str(s).replace("\\", "/").replace('"', '\\"') + '"'


# A writable library: the first one on .libPaths(), or the personal library (created if needed).
_WRITABLE_LIB = """
lib <- .libPaths()[1]
if (file.access(lib, 2) != 0) {
  lib <- Sys.getenv("R_LIBS_USER"); dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths()))
}
"""


def r_status(rscript: Path) -> dict:
    """R version, R binary, missing packages, installed loader version: one Rscript call."""
    pkgs = "c(" + ", ".join(_r_str(p) for p in required_packages()) + ")"
    code = f"""
pk <- {pkgs}
ok <- vapply(pk, function(p) nzchar(system.file(package = p)), logical(1))
bin <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
v <- if (nzchar(system.file(package = "selfgrade"))) as.character(utils::packageVersion("selfgrade")) else ""
cat("VERSION=", R.version$major, ".", R.version$minor, "\\n", sep = "")
cat("RBIN=", normalizePath(bin, winslash = "/"), "\\n", sep = "")
cat("MISSING=", paste(pk[!ok], collapse = ","), "\\n", sep = "")
cat("LOADER=", v, "\\n", sep = "")
"""
    r = run_r(code, rscript, timeout=120)
    out = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return {"version": out.get("VERSION", "?"), "rbin": out.get("RBIN", ""),
            "missing": [p for p in out.get("MISSING", "").split(",") if p],
            "loader": out.get("LOADER", "")}


def kernel_installed() -> bool:
    try:
        from jupyter_client.kernelspec import KernelSpecManager
        return KERNEL_NAME in KernelSpecManager().find_kernel_specs()
    except Exception:  # noqa: BLE001
        return False


def has_r_notebooks() -> bool:
    root = repo_root()
    if root is None:
        return False
    for nb in (root / "notebooks").glob("m*/*.ipynb"):
        try:
            meta = json.loads(nb.read_text(encoding="utf-8"))["metadata"]
        except (OSError, ValueError, KeyError):
            continue
        if meta.get("kernelspec", {}).get("language", "").lower() == "r":
            return True
    return False


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _problems(rscript: Path | None) -> tuple[list[str], dict | None]:
    if rscript is None:
        return (["R isn't installed (or wasn't found). Install it from https://cran.r-project.org, "
                 "or set SELFGRADE_RSCRIPT to the full path of Rscript."], None)
    st = r_status(rscript)
    probs = []
    if st["missing"]:
        probs.append("missing R packages: " + ", ".join(st["missing"]))
    if st["loader"] != loader_version():
        probs.append("the R package `selfgrade` is " + (f"outdated ({st['loader']})" if st["loader"] else "not installed"))
    if not kernel_installed():
        probs.append(f"no Jupyter kernel named '{KERNEL_NAME}' (R notebooks can't run)")
    return probs, st


def doctor() -> int:
    rscript = find_rscript()
    probs, st = _problems(rscript)
    if st:
        print(f"R {st['version']}: {rscript}")
        print(f"R packages needed: {', '.join(required_packages())}")
    if probs:
        print("Problems:")
        for p in probs:
            print("  ✗", p)
        if rscript:
            print("Fix: python -m selfgrade setup-r")
        return 1
    print("✓ Everything the R notebooks need is installed. In VS Code, pick the kernel named \"R\".")
    return 0


def notice_if_needed() -> None:
    """Called by `update`: a short note when R notebooks exist but R isn't ready."""
    if not has_r_notebooks():
        return
    try:
        probs, _ = _problems(find_rscript())
    except Exception:  # noqa: BLE001  (never let this break `update`)
        return
    if probs:
        print("\nℹ️  Some notebooks use R, and your R setup needs attention:")
        for p in probs:
            print("   -", p)
        print("   Fix it with: python -m selfgrade setup-r   (details: python -m selfgrade doctor)")


def install_kernel(rbin: str, root: Path) -> None:
    from jupyter_client.kernelspec import KernelSpecManager
    spec = {
        "argv": [rbin, "--slave", "-e", "IRkernel::main()", "--args", "{connection_file}"],
        "display_name": "R",
        "language": "R",
        "env": {"SELFGRADE_ROOT": str(root).replace("\\", "/")},
        "metadata": {"installed_by": "python -m selfgrade setup-r"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "kernel.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        KernelSpecManager().install_kernel_spec(tmp, kernel_name=KERNEL_NAME, user=True, replace=True)


def setup_r() -> int:
    root = repo_root()
    if root is None:
        raise SystemExit("Run this from a clone of the repository (pip install -e . inside it).")
    rscript = find_rscript()
    if rscript is None:
        print("✗ R not found. Install it from https://cran.r-project.org (any recent version), then run this again.\n"
              "  If R is installed somewhere unusual, set SELFGRADE_RSCRIPT to the full path of Rscript.")
        return 1
    st = r_status(rscript)
    print(f"R {st['version']}: {rscript}")

    if st["missing"]:
        print(f"Installing R packages from CRAN: {', '.join(st['missing'])} (this can take a few minutes)…")
        pkgs = "c(" + ", ".join(_r_str(p) for p in st["missing"]) + ")"
        r = run_r(_WRITABLE_LIB + f"install.packages({pkgs}, lib = lib, repos = {_r_str(CRAN)}, quiet = TRUE)\n"
                  f"cat('STILL_MISSING=', paste({pkgs}[!vapply({pkgs}, requireNamespace, logical(1), quietly = TRUE)], "
                  f"collapse = ','), '\\n', sep = '')", rscript)
        still = next((ln.split("=", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("STILL_MISSING=")), "?")
        if still.strip():
            print(r.stdout[-2000:], r.stderr[-3000:])
            print(f"✗ Could not install: {still}. See the messages above.")
            return 1
        print("✓ R packages installed")
    else:
        print("✓ R packages: all present")

    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "selfgrade"
        shutil.copytree(_r_dir() / "pkg", pkg)
        (pkg / "inst").mkdir(exist_ok=True)
        (pkg / "inst" / "root.txt").write_text(str(root).replace("\\", "/") + "\n", encoding="utf-8")
        r = run_r(_WRITABLE_LIB + f"install.packages({_r_str(pkg)}, lib = lib, repos = NULL, type = 'source', quiet = TRUE)\n"
                  "cat('LOADER=', as.character(utils::packageVersion('selfgrade')), '\\n', sep = '')", rscript)
        if f"LOADER={loader_version()}" not in r.stdout:
            print(r.stdout[-2000:], r.stderr[-3000:])
            print("✗ Could not install the R package `selfgrade`. See the messages above.")
            return 1
    print(f"✓ R package `selfgrade` {loader_version()} installed")

    install_kernel(st["rbin"], root)
    print(f"✓ Jupyter kernel '{KERNEL_NAME}' registered (it shows up as \"R\" in VS Code's kernel picker)")
    print("Done. Open an R notebook under workspace/ and pick the \"R\" kernel if VS Code doesn't select it.")
    return 0

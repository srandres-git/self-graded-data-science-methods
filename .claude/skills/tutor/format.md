# Technical format

Canonical example: notebook m01/01. Read its four pieces before writing a new notebook:
`src/authoring/m01/01_tables/build.py`, `src/authoring/m01/01_tables/reference.py`,
`src/selfgrade/m01/tables.py`, and the generated `notebooks/m01-preprocessing-visualization/01_tables-you-can-trust.ipynb`.

## Files per notebook

| File | Purpose |
|---|---|
| `src/authoring/<mXX>/<NN_name>/build.py` | Builder: declares the cells with `nbbuild.Notebook`. The only place notebook text is edited. |
| `src/authoring/<mXX>/<NN_name>/reference.py` | Reference solutions (⚠️ spoilers). Ends with `G.S.verify_reference({...})`, which needs every exercise checked and accepted. |
| `src/selfgrade/<mXX>/<name>.py` | Grading module (⚠️ spoilers): `S = Session("mXX/NN", title)`, toy data, `_ref_*` reference computations, a cached `_real()`, predictions and exercises. |
| `notebooks/<module-dir>/<NN>_<slug>.ipynb` | Generated blank notebook. Never edit it by hand. |

Module folders are listed in `MODULE_DIRS` in `src/authoring/nbbuild.py`. Add new modules there and to `curriculum.yaml`.

## Builder API (`src/authoring/nbbuild.py`)

- `Notebook(nb_id, filename, title, subtitle, grader, can_do, builds_on, effort, sources, concept_map)` generates the header cell.
- `nb.md(text)` and `nb.code(text)` add **content** cells, which are replaced on every learner update.
- `nb.learner(key, code)` adds a code cell the learner edits; `nb.answer(key)` adds a 💬 markdown answer cell. These are **learner** cells, kept on update and matched by `key`. Use the exercise or prediction id as the key. A cell with two predictions gets its own key.
- Inside `r"""..."""` strings, write docstrings as `\"\"\"`.
- **Keys are permanent.** Renaming a key orphans the learner's answer: it moves to an "earlier version" section at the end. If you must rename one, keep the old key or write a migration.

## IDs, stubs, checks

- Ids are kebab-case slugs, unique within a notebook: `is-key`, `two-medians`. The visible numbering (**2.3**) is cosmetic and can change.
- A function exercise is a stub with a docstring, `# your code here` and `raise NotImplementedError`, followed by `check("id", fn)` in the same cell. A value exercise is `name = ...` followed by `check("id", name)`. A prediction is `predict("id", ...)` in its own learner cell, *before* the cell that reveals the answer.
- The blank notebook must run top to bottom with every stub untouched: blank items print ⏳, and only cells that call learner functions raise `NotImplementedError`. Demo cells may use learner **functions** (the smoke test injects the reference's), but never learner **values**.
- Register checks with `@S.exercise(id, title, hints=[...], challenge=bool)`, with 2 to 4 hints going from conceptual to nearly the answer. Use the helpers in `selfgrade.core`: `expect`, `expect_close`, `as_int`, `is_df`, `is_series`, `raises`, `unchanged`.
- Test functions on **toy data with edge cases** first (missing values, duplicates, boundaries, a non-default index), then on the real data. Real-data references come from `_real()` (`lru_cache`) via `selfgrade.data.load_olist`.
- `S.prediction(id, answer, explanation, compare=None)`: the explanation says *why*, in 2 or 3 sentences. Use `compare` for tuples, sets, strings or tolerances.
- **Plots:** have the learner write a function that returns a matplotlib `Axes` (or `Figure`). The check inspects it: `ax.patches` / `ax.containers` (bars), `ax.get_ylim()`, `ax.get_xlabel()`, `ax.get_title()`, the order of `ax.get_xticklabels()`, `ax.collections` (scatter or hexbin), `ax.get_xscale()`. Close figures after checking.

## Verify (not optional)

```
python src/authoring/verify.py mXX/NN     # must end with ALL OK
```

It builds the notebook, cross-checks that every id is used and registered, runs `reference.py`, and smoke-runs the blank notebook. Before writing any claim about the real data into a markdown cell, compute it.

## R notebooks

Canonical example: m01/08 (`src/authoring/m01/08_r_intro/`, `src/selfgrade/m01/r_intro.R`). The R machinery mirrors the Python one: same learner API, same keys, same progress log, same `update`.

| File | Purpose |
|---|---|
| `src/authoring/<mXX>/<NN_name>/build.py` | Builder, still Python: `Notebook(..., language="R", grader="<mXX>/<file>")`. Code cells contain R. |
| `src/authoring/<mXX>/<NN_name>/reference.R` | Reference solutions. Starts with `selfgrade::start("<mXX>/<file>")` and ends with `verify_reference(list("id" = check("id", ...), ...))`. |
| `src/selfgrade/<mXX>/<file>.R` | Grading file: `session("mXX/NN", title, packages = c(...))`, toy data (public names), `.ref_*` references and a cached `.real()` (names starting with `.` stay private), then `prediction(...)` and `exercise(id, title, fn, hints, challenge)`. |
| `src/selfgrade/R/core.R` | The R grading engine: `check`, `hint`, `predict`, `progress`, `todo`, and the check helpers. |
| `src/selfgrade/R/packages.txt` | Every R package an R notebook needs. A session's `packages` must be listed here (verify checks it). `setup-r` installs from this list. |
| `src/selfgrade/R/pkg/` | The tiny R package `selfgrade`, whose `start()` finds the repo and loads `core.R` plus the grading file. Bump its version in `DESCRIPTION` when you change it: `doctor` and `update` then ask the learner to rerun `setup-r`. |

- **First code cell:** `library()` calls, then `selfgrade::start("<mXX>/<file>")`.
- **Stubs:** a value exercise is `x <- todo`, then `check("id", x)`. A function exercise has `todo()` as its body, followed by `check("id", fn)` in the same cell. A prediction is `predict("id", todo)`. `predict()` passes anything that isn't a prediction id on to `stats::predict()`.
- **Checks** are functions that `expect(cond, message)` and return a takeaway string. The helpers are `expect`, `expect_close`, `expect_df`, `expect_cols`, `raises`, `plot_geoms(p)` and `plot_built(p, i)`.
- **Plots:** the learner returns the ggplot object. Inspect it through `plot_geoms`, `plot_built` (the data computed after stats and positions), `p$coordinates`, `p$mapping`, the layers' `aes_params`, and `ggplot_build(p)$layout`. In ggplot2 ≥ 4, `p$labels` only holds labels the learner set explicitly with `labs()`.
- **Data:** `src/selfgrade/R/data.R` holds the R data loaders (`load_wdbc()`), sourced by `core.R`: download on first use, verify a checksum, cache in `data/`. Public helpers are listed in `sg_public()` in `core.R`; adding one there needs no reinstall of the loader package.
- In ggplot2 ≥ 4, `coord_equal()` is a `CoordCartesian` with `ratio = 1`: check `p$coordinates$ratio`, not the class. A prepped recipe is checked with `recipes::fully_trained()`.
- **Verify** runs `reference.R` and `src/authoring/smoke_r.R` through `Rscript`, and reads the registered ids from the grading file. It needs R and `python -m selfgrade setup-r`.
- Each R notebook can end with an ungraded "In Python" note when there's a useful counterpart, so the learner keeps the two connected.

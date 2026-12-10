# Writing style for the notebooks

The notebooks are a course in their own right: a reader who never saw the diploma's material must be able to learn from them. Canonical example: `src/authoring/m01/01_tables/build.py`.

## Audience

- **Assume:** basic-to-intermediate programming (Python syntax, functions, loops, data structures), calculus, linear algebra.
- **Don't assume:** probability and statistics beyond the very basics, or any pandas/NumPy/matplotlib detail beyond a first contact.
- Explain each statistics concept at the depth its difficulty calls for. Don't dwell on an average unless there's a real insight to give (e.g. "the mean minimizes squared distance"). Do define and motivate a variance with $n-1$, a quantile rule, a correlation coefficient, or a missingness mechanism.

## Self-contained

- **Define every term and acronym the first time it appears in a notebook:** full name first, then the abbreviation. For example, "the *interquartile range* (IQR)" or "*median absolute deviation* (MAD)". Do this even if an earlier notebook defined it, but keep the reminder to a clause.
- Every formula defines all its symbols, and comes with one or two sentences of **intuition**: why it has this form, and what it rewards or punishes. Use a short derivation when it's the clearest explanation (e.g. setting a derivative to zero).
- Describe the data you use: what a row is, units (BRL, days), codes (state abbreviations).
- Name the source material in the header's "Based on" row (diploma, module, course notebook names, and a link to the source repository's root, never to a branch or a folder inside it). Never copy the course's code. Use different variable names and different questions; the ideas are the same.

## No hidden prerequisites

An exercise must be solvable from the text above it plus earlier notebooks. Hints and failure messages help the learner *apply* what was taught; they never *introduce* it.

- **Hints combine, they don't introduce.** Every function, argument, convention or fact that a hint, a failure message or the reference solution relies on appears first in the markdown or a demo cell before the exercise, or in an earlier notebook (then add a pointer). If a hint would be the first place something appears, put it in a 🧰 line instead.
- **The spec states everything the check enforces:** return type and element names, order and tie-breaking, which tail, seeds, what a plot must show (every tick, a colorbar), `ddof`.
- **One name, one object.** If a term has two meanings in the notebook (loadings as eigenvector weights or as correlations), the exercise says which one, and the failure message uses the same words.
- **Statistics terms are defined at first use in the course.** Before using one (p-value, null hypothesis, degrees of freedom, standard error), grep the earlier builders. If it was never defined, define it here.
- **In R notebooks**, show an R idiom a Python user wouldn't guess before the exercise that needs it: replacement functions (`colnames(x) <-`), `NA` in conditions, factor-level order, recycling.
- 🔮 predictions are the exception: they may probe a fact not yet given, as long as the reveal explains it.

## Section anatomy

Each concept section has, in this order, using only the parts that help:

1. **Explanation:** the *why* first, then definitions, formulas and intuition. Keep it short. Bullets and small tables beat long paragraphs.
2. `> 🧰 **How the code works**`: the API details that matter. Defaults that surprise people (`ddof`, `dropna`, index alignment) and what a call returns.
3. `> ✅ **Good practice**` and `> ⚠️` pitfalls: one line each.
4. **Toy data**, displayed, small enough to check by hand.
5. 🔮 **Predictions** before the reveal, followed by a "verify" demo cell.
6. ✍️ **Core exercises**: toy data first, then the real data.
7. ★ **Challenges** that go beyond the course: edge cases, performance, audits, confounding, less common APIs.
8. 💬 **Explain** prompts where understanding matters more than code. The prompt is a content cell, and the answer is a separate learner cell (`nb.answer(key)`).

Each notebook also has at least one 🐞 debug exercise (code that runs but is wrong), a **mini-project** combining the notebook's concepts on one real question (with a 💬 interpretation and, ideally, an open ★), and a **wrap-up** with 4 or 5 💬 questions, `progress()`, and a pointer to the next notebook.

## Scope and size

- Organize by **topic**, not by course upload. When new course material arrives, extend the notebook whose topic it belongs to, or add a notebook.
- Each notebook: about 12–16 exercises plus a few predictions, roughly 60 % core and 40 % ★, at most about 2 hours.
- Once a skill has been taught, later notebooks **use it as a tool** without re-teaching it or re-drilling it. A one-line pointer such as "(Notebook 01)" is enough. It can come back as one step inside a bigger exercise.

## Accuracy

- **Every claim about the real data is computed before it's written**: counts, shares, "most X are Y". Print the numbers, then write the sentence.
- **Every other claim is tested too**, with a short check in a scratch script:
  - formulas and identities, numerically on a random example (e.g. $\operatorname{trace}\Sigma = \sum_j \sigma_{jj} = \sum_j \lambda_j$)
  - illustrative numbers ("a $\chi^2$ of 50 is extreme with 3 df")
  - library behaviour, on the installed versions: defaults, return types, missing-value handling, sort stability, which category ends up at the bottom of an axis
- **Try the plausible wrong answers.** For each exercise, run the one or two most natural mistakes against the check (default sort, Pearson for Spearman, `astype(str)`). Each must fail, with a message that names the mistake.
- **Toy data is no easier than real data.** If the real data has a trap (ties, missing keys, a non-default index), put it in the toy data too, or make the real-data failure message diagnose it.
- Every check's failure message diagnoses the likely mistake. Every success message has a one-line 💡 takeaway that generalizes the lesson.
- English throughout. Plain, direct sentences.

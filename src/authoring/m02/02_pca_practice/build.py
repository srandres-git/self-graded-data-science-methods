"""Builder: Module II · 02 — PCA in practice (an R notebook)."""
from nbbuild import Notebook

UCI = "https://doi.org/10.24432/C5DW2B"

nb = Notebook(
    nb_id="m02/02",
    filename="02_pca-in-practice.ipynb",
    title="PCA in practice",
    subtitle="How many components, three R tools that agree, biplots, and what PCA sees in the diagnoses",
    grader="m02/pca_practice",
    language="R",
    can_do=["choose how many components to keep, and defend the choice",
            "run PCA with prcomp(), a tidymodels recipe and FactoMineR, and reconcile their outputs",
            "read loadings and draw an honest biplot",
            "use component scores to describe groups and flag unusual observations",
            "judge how stable a PCA result is"],
    builds_on="Notebook 01 (eigenvalues, scores, loadings), m01/07 (fit vs transform, leakage), "
              "m01/08 (ggplot2).",
    effort="≈ 2 h",
    sources=["Diplomado *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026), Module II: "
             "the slides *Componentes principales* and *Introducción a Tidymodels*, and the script `WDBC2026_1_1.R` "
             "(course materials on the module's Google Classroom)",
             f"Data: Wolberg, Mangasarian, Street & Street, *Breast Cancer Wisconsin (Diagnostic)*, "
             f"UCI Machine Learning Repository, CC BY 4.0, [{UCI}]({UCI})"],
    concept_map=["setup", "how many components?", "three tools, one PCA", "reading the components",
                 "mini-project: what PCA sees in the diagnoses"],
)

# ---------------------------------------------------------------------------
nb.md(r"""
## 0 · Setup

The same 569 patients and 10 nucleus features as in Notebook 01, and the same correlation-matrix PCA, now with R's own tools. A reminder of the vocabulary:
- **eigenvalue** $\lambda_j$: the variance of component $j$. Its share of the total, $\lambda_j/\sum_k \lambda_k$, is the share of variance it "explains".
- **loadings**: how each original variable enters a component. They come as eigenvector weights $a_{kj}$, or as correlations $\sqrt{\lambda_j}\,a_{kj}$.
- **scores**: each observation's coordinates on the components.

`prcomp(X, scale. = TRUE)` is base R's PCA. It returns:
- `sdev`: the components' standard deviations, so `sdev^2` are the eigenvalues
- `rotation`: the eigenvectors, as columns
- `x`: the scores
""")
nb.code(r"""
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)   # tidymodels' preprocessing package
})
selfgrade::start("m02/pca_practice")

wdbc <- load_wdbc()
X <- wdbc |> select(-id, -diagnosis) |> as.matrix()
pca <- prcomp(X, scale. = TRUE)
summary(pca)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 1 · How many components?

There's no single right answer. The usual criteria:

| Criterion | Keep components until… | Logic |
|---|---|---|
| share of variance | the cumulative share reaches a target $\gamma$ (often 70–90 %) | you decide how much loss is acceptable |
| Kaiser's rule (correlation PCA only) | $\lambda_j > 1$ | with $R$ the eigenvalues average 1: a component weaker than one original variable isn't worth keeping |
| scree plot | the "elbow": where the eigenvalues stop dropping fast and level off | the flat tail is noise-sized variation |
| purpose | the components you need for the next step | for a 2-D map you need 2; for a model, check its performance |

> ⚠️ The more components a description needs, the less useful each one is. If you need 8 of 10, PCA isn't compressing much.

✍️ **1.1** Write `choose_q(values, target = 0.8)`, returning `list(kaiser, by_share)`:
- `kaiser`: how many eigenvalues are above 1
- `by_share`: the smallest $q$ whose cumulative share reaches `target`
""")
nb.learner("kaiser-count", r"""
choose_q <- function(values, target = 0.8) {
  # your code here
  todo()
}

check("kaiser-count", choose_q)
""")
nb.md(r"""
✍️ **1.2** Write `plot_scree(values)`, a scree plot:
- each component's **share** of the total variance, as points joined by a line
- every component numbered on the x axis
- a title

> 🧰 **How the code works.** ggplot2 chooses its own axis ticks: for 10 components it labels only 2.5, 5, 7.5 and 10. `scale_x_continuous(breaks = ...)` sets the ticks yourself. `geom_line()` joins the points in x order.
""")
nb.learner("scree-plot", r"""
plot_scree <- function(values) {
  # your code here
  todo()
}

check("scree-plot", plot_scree)
""")
nb.code(r"""
plot_scree(pca$sdev^2)
""")
nb.md(r"""
🔮 **1.3** `load_wdbc("all")` adds two versions of each feature:
- `_se`: the standard error of the measurement across the nuclei in the image
- `_worst`: the mean of the three largest values

With all 30 features, will Kaiser's rule keep `"more"`, `"fewer"` or the `"same"` number of components as with 10 (which was 2)?
""")
nb.learner("pc-count-30", r"""
predict("pc-count-30", todo)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 2 · Three tools, one PCA

The course uses three ways to run a PCA in R. They compute the same thing, with different conventions:

| Tool | Eigenvalues | Loadings | Scores | Conventions |
|---|---|---|---|---|
| `prcomp(X, scale. = TRUE)` | `sdev^2` | `rotation` (eigenvectors) | `x` | sd with $n-1$; **doesn't scale unless asked** |
| recipes: `step_normalize()` + `step_pca()` | `tidy(rec, number, type = "variance")` | `tidy(rec, number)` | `bake(rec, new_data)` | a *recipe* you fit once and apply to any data |
| `FactoMineR::PCA(X, graph = FALSE)` | `$eig` | `$var$coord`, as **correlations** | `$ind$coord` | standardizes with $n$, not $n-1$: scores larger by $\sqrt{n/(n-1)}$ |

🐞 **2.1** A colleague ran `prcomp()` on WDBC and reports "PC1 explains 99.97 % of the variation of the cell nuclei".
""")
nb.code(r"""
colleague <- prcomp(X)
round(summary(colleague)$importance[2, 1:3], 4)
""")
nb.md(r"""
Fix it: store the right PCA in `pca_fixed`.
""")
nb.learner("prcomp-unscaled", r"""
pca_fixed <- todo

check("prcomp-unscaled", pca_fixed)
""")
nb.md(r"""
🔮 **2.2** Another program returns WDBC's PC1 with every loading's sign flipped, and with flipped scores. Does the share of variance PC1 explains change, `"yes"` or `"no"`?
""")
nb.learner("sign-flip", r"""
predict("sign-flip", todo)
""")
nb.md(r"""
**tidymodels** is a family of packages for modeling with a shared grammar. Its preprocessing package, **recipes**, describes the steps first and runs them later:
1. `recipe(formula, data)` declares the variables and their **roles**. In `~ .`, every column is a predictor; `update_role(col, new_role = "id")` takes a column out of the computations but keeps it in the output.
2. `step_*()` functions add steps, which run in order. A step's first arguments say which columns it works on: `all_predictors()` selects every predictor, and so leaves out id columns. `step_pca()`'s `num_comp` sets how many components it keeps.
3. `prep()` **fits** the steps on the training data: the means and sds, the eigenvectors.
4. `bake(prepped, new_data)` **applies** them: `new_data = NULL` returns the transformed training data.

It's m01/07's fit/transform split, in R. `tidy(prepped, number = 2)` returns the loadings of step 2, and `tidy(prepped, number = 2, type = "variance")` its eigenvalues and shares.

✍️ **2.3** Build `wdbc_prep`: a **prepped** recipe on `wdbc` that leaves `id` out entirely, keeps `diagnosis` as an id, normalizes the 10 features and keeps 3 principal components.
""")
nb.learner("recipe-pca", r"""
wdbc_prep <- todo

check("recipe-pca", wdbc_prep)
""")
nb.md(r"""
💬 **2.4** Later modules split the data into a training set and a test set. On which of the two would you `prep()` this recipe, and on which `bake()` it? What goes wrong if you `prep()` on all the data first?
""")
nb.answer("prep-bake")
nb.md(r"""
**FactoMineR** comes from the French school of multivariate analysis. Same eigenvalues; its variable coordinates are Notebook 01's loading correlations; its individual coordinates differ from `prcomp`'s by the factor $\sqrt{n/(n-1)}$:
""")
nb.code(r"""
fm <- FactoMineR::PCA(as.data.frame(X), graph = FALSE, ncp = 10)
round(fm$eig[1:3, ], 3)
cbind(FactoMineR = fm$var$coord[1:4, 1], prcomp_cor = cor(X, pca$x)[1:4, 1])   # same, up to sign
c(ratio_of_score_sds = sd(fm$ind$coord[, 1]) / sd(pca$x[, 1]), sqrt_n_over_n_1 = sqrt(569 / 568))
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 3 · Reading the components

A component means what its loadings say. Read the **correlations** between variables and components:
- **Same sign everywhere:** a "general" factor. A high score means high values on everything.
- **Opposite signs:** a contrast between two groups of variables.
- **Near 0:** the variable doesn't take part.
""")
nb.code(r"""
loadings <- cor(X, pca$x[, 1:3])
round(loadings, 2)
""")
nb.md(r"""
A **biplot** overlays two things on the same PC1–PC2 plane:
- the observations, as points at their scores
- the variables, as arrows along their loadings

Read it like this:
- Arrows pointing the same way are positively correlated variables, as far as the plane represents them.
- Arrows at right angles are roughly uncorrelated.
- Points far along an arrow have high values of that variable.

The arrows' length is rescaled to fit, so only their directions and relative lengths matter. Both axes must use the same scale, or the angles lie.

★ **3.1** Write `plot_biplot(pca, groups, arrow_scale = 4)`:
- the PC1–PC2 scores, coloured by `groups`
- one labelled arrow per variable, from the origin to its eigenvector weights (`pca$rotation`, not the correlations) times `arrow_scale`
- `coord_equal()`

> 🧰 **How the code works.** `geom_segment(aes(x = 0, y = 0, xend = ..., yend = ...), arrow = arrow())` draws arrows. Each `geom_*()` can take its own `data =`, so points and arrows can come from two data frames.
""")
nb.learner("biplot", r"""
plot_biplot <- function(pca, groups, arrow_scale = 4) {
  # your code here
  todo()
}

check("biplot", plot_biplot)
""")
nb.code(r"""
plot_biplot(pca, wdbc$diagnosis)
""")
nb.md(r"""
💬 **3.2** Name PC1 and PC2 in a few words each, and justify the names with the loadings. Which variables does PC2 set against each other?
""")
nb.answer("pc1-meaning")

# ---------------------------------------------------------------------------
nb.md(r"""
## 4 · Mini-project: what PCA sees in the diagnoses

PCA never used `diagnosis`. If benign and malignant nuclei still separate along a component, that component captures something that differs between them.

✍️ **4.1** **Orient** PC1 first: multiply its scores by −1 if `radius_mean` loads negatively, so that larger PC1 means larger nuclei. Then store:
- `pc1_by_diagnosis`: the mean oriented PC1 score for B and for M, as a named vector
- `rule_accuracy`: the share of patients for whom "PC1 > 0" agrees with "diagnosis is M"
""")
nb.learner("separation", r"""
pc1_by_diagnosis <- todo
rule_accuracy <- todo

check("separation", pc1_by_diagnosis, rule_accuracy)
""")
nb.code(r"""
oriented <- pca$x[, 1] * sign(pca$rotation["radius_mean", 1])
ggplot(data.frame(pc1 = oriented, diagnosis = wdbc$diagnosis), aes(pc1, fill = diagnosis)) +
  geom_density(alpha = 0.5) +
  labs(title = "PC1 separates most benign from malignant nuclei, though it never saw the labels",
       x = "PC1 score (larger = bigger, more irregular nuclei)", y = "density")
""")
nb.md(r"""
★ **4.2** **Unusual patients.** Dividing each squared score by its eigenvalue and summing over **all** components gives the squared *Mahalanobis distance* $d_i^2 = \sum_j z_{ij}^2/\lambda_j$. It's the distance from the center that accounts for the correlations: an unusual *combination* of values counts even when no single value is extreme. If the data were multivariate normal, $d_i^2$ would follow a $\chi^2$ distribution with $p$ degrees of freedom.

Write `pc_mahalanobis(pca)`, and count in `n_unusual` the patients above the 99.9 % quantile `qchisq(0.999, df = 10)`.
""")
nb.learner("unusual-patients", r"""
pc_mahalanobis <- function(pca) {
  # your code here
  todo()
}
n_unusual <- todo

check("unusual-patients", pc_mahalanobis, n_unusual)
""")
nb.md(r"""
★ **4.3** Repeat the analysis with all 30 features (`load_wdbc("all")`). Store:
- `share_2_all`: the share of the first two components
- `kaiser_all`: Kaiser's count
- `q80_all`: how many components reach 80 %
""")
nb.learner("all-30", r"""
share_2_all <- todo
kaiser_all <- todo
q80_all <- todo

check("all-30", share_2_all, kaiser_all, q80_all)
""")
nb.md(r"""
★ **4.4** **How stable is "PC1 explains 54.8 %"?** The *bootstrap* answers by resampling: draw $n$ rows **with replacement**, redo the PCA, and repeat. The spread of the results estimates the uncertainty.

Write `boot_pc1_share(X, B = 200, seed = 1)`, returning the PC1 share of each of `B` bootstrap samples. Call `set.seed(seed)` once at the start, so the same seed gives the same samples. `sample(n, replace = TRUE)` draws $n$ row indices with replacement.
""")
nb.learner("bootstrap-pc1", r"""
boot_pc1_share <- function(X, B = 200, seed = 1) {
  # your code here
  todo()
}

check("bootstrap-pc1", boot_pc1_share)
""")
nb.md(r"""
💬 **4.5** Write the summary you'd give a physician, in four or five sentences:
- how many dimensions these 10 measurements really have
- what the main two mean
- how they relate to the diagnosis
- one caution
""")
nb.answer("wdbc-report")

# ---------------------------------------------------------------------------
nb.md(r"""
## Wrap-up

💬 Answer briefly, in your own words.

1. Kaiser says 2 and the 80 % rule says 3. How do you decide?
2. `prcomp`, recipes and FactoMineR give "different" numbers. Name the two differences you saw, and why neither is an error.
3. What can a biplot show, and what can it mislead about?
4. PC1 agrees with the diagnosis for 91 % of patients. Why is that not yet evidence of a good diagnostic test?

> 🐍 **In Python:** `Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=3))])` in scikit-learn is the same idea as the recipe: `fit` on training data, `transform` anywhere. `pca.components_` holds the eigenvectors as **rows**, and the signs may differ from R's.
""")
nb.answer("wrap-up", "> Your answers:")
nb.code(r"""
progress()
""")
nb.md(r"""
**Next:** PCA is a linear map. Notebook 03 builds the nonlinear *neighbor embeddings*, t-SNE and UMAP, from scratch. If you use Claude Code with this repository, `/tutor review m02/02` gives you feedback.
""")

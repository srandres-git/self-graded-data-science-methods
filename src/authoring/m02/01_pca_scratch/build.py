"""Builder: Module II · 01 — Principal components from scratch (an R notebook)."""
from nbbuild import Notebook

UCI = "https://doi.org/10.24432/C5DW2B"

nb = Notebook(
    nb_id="m02/01",
    filename="01_principal-components-from-scratch.ipynb",
    title="Principal components from scratch",
    subtitle="Why PCA is an eigenvalue problem, built by hand on the breast cancer data",
    grader="m02/pca_scratch",
    language="R",
    can_do=["judge whether a correlation matrix has structure worth compressing (Bartlett, KMO)",
            "derive principal components as the directions of maximum variance",
            "compute eigenvalues, scores and loadings with plain matrix algebra",
            "choose between the covariance and the correlation matrix",
            "measure what a few components keep, and what they lose"],
    builds_on="m01/08 (R, dplyr, ggplot2), m01/04 (correlation), m01/07 (scaling; fit vs transform), "
              "and linear algebra: matrix products, eigenvalues and eigenvectors.",
    effort="≈ 2 h",
    sources=["Diplomado *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026), Module II: "
             "the slides *Componentes principales* and *Aprendizaje no supervisado*, and the script `WDBC2026_1_1.R` "
             "(course materials on the module's Google Classroom)",
             f"Data: Wolberg, Mangasarian, Street & Street, *Breast Cancer Wisconsin (Diagnostic)*, "
             f"UCI Machine Learning Repository, CC BY 4.0, [{UCI}]({UCI})"],
    concept_map=["the data and R's matrix tools", "is there structure to compress?", "variance maximization",
                 "covariance or correlation?", "scores and loadings", "mini-project: compressing WDBC"],
)

# ---------------------------------------------------------------------------
nb.md(r"""
## 0 · The data and R's matrix tools

**Unsupervised learning** looks for structure in data *without* a response variable to predict: groups of similar observations, or a few directions that summarize many variables. **Principal component analysis** (PCA) does the second. It replaces $p$ correlated variables with new, uncorrelated ones, the *principal components*, ordered by how much of the data's variation each one carries. If the first two or three carry most of it, you can plot, describe and model the data in two or three dimensions instead of $p$.

**The data: breast cancer in Wisconsin (WDBC).** 569 patients had a *fine-needle aspiration* (FNA) of a breast mass: a thin needle draws a few cells, which are photographed under a microscope. Software then measured 10 features of the cell nuclei in each image:

| Feature | What it measures |
|---|---|
| `radius`, `perimeter`, `area` | size of the nucleus (in image units) |
| `texture` | variation of the gray levels inside it |
| `smoothness` | local variation of the radius along the contour |
| `compactness` | perimeter² / area − 1 (0 for a perfect circle) |
| `concavity`, `concave_points` | how deep, and how many, the inward dents of the contour are |
| `symmetry` | how symmetric the nucleus is |
| `fractal_dimension` | how jagged the contour is ("coastline approximation" − 1) |

Each image has many nuclei; the `_mean` columns average them. `diagnosis` is B (benign) or M (malignant), confirmed afterwards. **PCA never uses it**: we'll only look at it after the fact, in Notebook 02. `load_wdbc()` downloads the data from the UCI repository the first time (checksum-verified, cached in `data/`). Its 10 `_mean` columns are exactly the course's `BreastCancerDiagnosisWisconsin.csv`.
""")
nb.code(r"""
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
selfgrade::start("m02/pca_scratch")  # check(), hint(), predict(), progress(), load_wdbc(), toy data

wdbc <- load_wdbc()
count(wdbc, diagnosis)
X <- wdbc |> select(-id, -diagnosis) |> as.matrix()   # 569 x 10 numeric matrix
round(apply(X, 2, var), 5)                              # variances: very different scales
""")
nb.md(r"""
**R's linear algebra**, for NumPy users. PCA is matrix algebra, and R has it built in:

| NumPy | R | Note |
|---|---|---|
| `A @ B` | `A %*% B` | `*` multiplies element by element, as in NumPy |
| `A.T` | `t(A)` | |
| `A.T @ A` | `crossprod(A)` | faster and more precise |
| `np.linalg.inv(A)`, `np.linalg.det(A)` | `solve(A)`, `det(A)` | `solve(A, b)` solves $Ax = b$ |
| `np.linalg.eigh(S)` | `eigen(S, symmetric = TRUE)` | returns a list: `$values`, sorted in **decreasing** order (NumPy's `eigh`: increasing), and `$vectors`, the unit-length eigenvectors as **columns** |
| `np.diag(A)` | `diag(A)` | `diag(3)` is the 3 × 3 identity |
| `(X - X.mean(0)) / X.std(0, ddof=1)` | `scale(X)` | standardizes each column |
| `X / v` (by column) | `sweep(X, 2, v, "/")` | `2` means "columns"; `1` would be rows |
| `np.apply_along_axis(f, 0, X)` | `apply(X, 2, f)` | |
| `np.outer(a, b)` | `outer(a, b)` | |

Our toy data: 8 cells where `area` is about $\pi \cdot$ `radius`², and `texture` has nothing to do with either.
""")
nb.code(r"""
toy_cells()
round(cor(toy_cells()), 3)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 1 · Is there structure to compress?

PCA turns correlated variables into uncorrelated ones. If the variables are already uncorrelated, there is nothing to gain: every component is just one of the original variables, and you need all $p$ of them. So first, look at the **correlation matrix** $R$ (the $p \times p$ matrix of all pairwise Pearson correlations, m01/04).

Its **determinant** summarizes it in one number. $\det R$ is the product of $R$'s eigenvalues, and it lies between 0 and 1. Near 0, some combination of variables is almost constant: the variables are nearly *linearly dependent*, and a few directions can carry the rest.

🔮 **1.1** If the 10 variables were perfectly uncorrelated, what would $\det R$ be?
""")
nb.learner("det-identity", r"""
predict("det-identity", todo)
""")
nb.md(r"""
✍️ **1.2** For WDBC, compute:
- `det_r`: the determinant of the correlation matrix of the 10 features
- `n_strong`: how many **pairs** of features have $|r| > 0.8$
""")
nb.learner("det-r", r"""
det_r <- todo
n_strong <- todo

check("det-r", det_r, n_strong)
""")
nb.md(r"""
Two classic tests make "structure" a number.

**Bartlett's test of sphericity** asks whether $R = I$, "the variables are uncorrelated", with the statistic

$$\chi^2 = -\left(n - 1 - \frac{2p + 5}{6}\right)\ln \det R,$$

where $n$ is the number of rows and $p$ the number of variables. Intuition: $\ln \det R$ is 0 when $R = I$, and very negative when the variables are dependent, so the statistic grows with the strength of the correlations, and with $n$.

A *hypothesis test* reduces the data to one number, the **test statistic**, whose distribution is known if the *null hypothesis* $H_0$ is true. Here $H_0$ is $R = I$, and that distribution is a *chi-squared* ($\chi^2$) with $p(p-1)/2$ *degrees of freedom* (df), one per distinct correlation; df is its only parameter. Under $H_0$ the statistic averages df, so a $\chi^2$ of 50 is extreme with 3 df, but with 105 df it's below average and no evidence at all. The **p-value** is the probability, under $H_0$, of a statistic at least as large as the one observed: the area to its *right*, because large values are evidence against $R = I$. A small p-value (say below 0.05) means "correlations this strong would be very unlikely if the variables were uncorrelated", so we reject $H_0$.

> 🧰 `pchisq(q, df)` gives the area to the **left** of `q`; `pchisq(q, df, lower.tail = FALSE)` gives the area to the right, and stays accurate even when it's tiny.

**The Kaiser–Meyer–Olkin measure** (KMO) asks whether the correlations come from *shared* structure. It compares each correlation $r_{ij}$ with the **partial correlation** $q_{ij}$: the correlation between variables $i$ and $j$ after removing what the other variables explain. With $P = R^{-1}$, $q_{ij} = -p_{ij}/\sqrt{p_{ii}\,p_{jj}}$, and

$$\text{KMO} = \frac{\sum_{i \ne j} r_{ij}^2}{\sum_{i \ne j} r_{ij}^2 + \sum_{i \ne j} q_{ij}^2}.$$

If two variables are correlated only *through* the others, their partial correlation is small and KMO is close to 1: a few common components can explain them. Kaiser's labels: below 0.5 unacceptable, 0.5s miserable, 0.6s mediocre, 0.7s middling, 0.8s meritorious, 0.9s marvelous.

★ **1.3** Write `bartlett_sphericity(X)`, returning `list(statistic, df, p_value)`.
""")
nb.learner("bartlett", r"""
bartlett_sphericity <- function(X) {
  # your code here
  todo()
}

check("bartlett", bartlett_sphericity)
""")
nb.md(r"""
★ **1.4** Write `kmo(X)`, returning the overall KMO. The cell after it compares both of your functions with the `psych` package.
""")
nb.learner("kmo", r"""
kmo <- function(X) {
  # your code here
  todo()
}

check("kmo", kmo)
""")
nb.code(r"""
bartlett_sphericity(X)$statistic; psych::cortest.bartlett(cor(X), n = nrow(X))$chisq
kmo(X); psych::KMO(cor(X))$MSA
""")
nb.md(r"""
> ⚠️ With hundreds of rows, Bartlett's test rejects even weak correlation structures. Read it as a minimum requirement, and use KMO and the eigenvalues to judge *how much* structure there is.

## 2 · Variance maximization

We look for a direction, a unit vector $a$ (with $a^\top a = 1$), such that the data projected onto it varies as much as possible. If $X$ has covariance matrix $\Sigma$, the projection $Z = a^\top X$ has variance $V(a^\top X) = a^\top \Sigma a$. Maximize it subject to $a^\top a = 1$ with a Lagrange multiplier $\lambda$:

$$F(a) = a^\top \Sigma a - \lambda\,(a^\top a - 1), \qquad \frac{\partial F}{\partial a} = 2\Sigma a - 2\lambda a = 0 \;\Longrightarrow\; \Sigma a = \lambda a.$$

So $a$ must be an **eigenvector** of $\Sigma$, with eigenvalue $\lambda$. Multiplying by $a^\top$ on the left gives $a^\top \Sigma a = \lambda$: the variance along $a$ *is* the eigenvalue. The best direction is the eigenvector of the **largest** eigenvalue. That's the first principal component, PC1.

The second component maximizes the remaining variance among directions uncorrelated with PC1. The same argument gives the eigenvector of the second-largest eigenvalue, orthogonal to the first, and so on. Collect the eigenvectors as the columns of $A$, and the eigenvalues in the diagonal matrix $\Lambda$:
- $A^\top A = I$: $A$ is orthogonal, so the components are a **rotation** of the original axes
- $V(Z) = A^\top \Sigma A = \Lambda$: the components are uncorrelated, with variances $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p$
- $\operatorname{trace}\Sigma = \sum_j \sigma_{jj} = \sum_j \lambda_j$: the total variance is **redistributed**, not changed. Component $j$ explains the share $\lambda_j / \sum_k \lambda_k$ of it.

With data, $\Sigma$ is unknown: we use the sample covariance matrix $S$, or the correlation matrix $R$ (section 3).

🔮 **2.1** Two standardized variables have correlation $r = 0.6$. Along which unit direction $(\cos t, \sin t)$ is the variance largest? Answer with the angle $t$ in degrees.
""")
nb.learner("max-variance", r"""
predict("max-variance", todo)
""")
nb.md(r"""
✍️ **2.2** Write `pca_eigen(X, scale = TRUE)`. It returns `list(values, vectors, center, scale)`:
- `values`: the eigenvalues, in decreasing order
- `vectors`: the eigenvectors, as the columns of a matrix
- `center`: the column means
- `scale`: the column standard deviations, or `FALSE` when `scale = FALSE`

With `scale = TRUE` it decomposes the correlation matrix; otherwise, the covariance matrix.
""")
nb.learner("pca-eigen", r"""
pca_eigen <- function(X, scale = TRUE) {
  # your code here
  todo()
}

check("pca-eigen", pca_eigen)
""")
nb.code(r"""
toy_pca <- pca_eigen(toy_cells())
toy_pca$values                       # variance along each component
round(toy_pca$vectors, 3)            # columns = directions
prcomp(toy_cells(), scale. = TRUE)   # R's own: same values (sdev^2), same vectors up to sign
""")
nb.md(r"""
> 🧰 An eigenvector is only defined up to its sign: if $\Sigma a = \lambda a$, then $\Sigma(-a) = \lambda(-a)$ too. Different programs may flip any component; the analysis is the same.

✍️ **2.3** Check the trace identity on WDBC:
- `total_var`: the sum of the variances of the **standardized** features
- `sum_eigen`: the sum of the eigenvalues from your `pca_eigen()`
""")
nb.learner("trace-check", r"""
total_var <- todo
sum_eigen <- todo

check("trace-check", total_var, sum_eigen)
""")
nb.md(r"""
★ **2.4** **Power iteration**: computing the top eigenvector without `eigen()`. Start from any vector $v$, and repeat $v \leftarrow Sv / \lVert Sv \rVert$. Each multiplication stretches $v$ most along the top eigenvector, so the other directions shrink by a factor $\lambda_k/\lambda_1$ per step.

Write `power_iteration(S, iters = 1000, tol = 1e-12)`, returning `list(value, vector)`. The value is the Rayleigh quotient $v^\top S v$.
""")
nb.learner("power-iteration", r"""
power_iteration <- function(S, iters = 1000, tol = 1e-12) {
  # your code here
  todo()
}

check("power-iteration", power_iteration)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 3 · Covariance or correlation?

PCA on the **covariance** matrix maximizes raw variance, so it depends on the units. Measure one variable in inches instead of feet, and its variance is multiplied by $12^2 = 144$: that variable will pull PC1 toward itself regardless of how it relates to the others.

PCA on the **correlation** matrix is PCA on standardized data ($z$-scores: each variable minus its mean, divided by its standard deviation). Every variable then has variance 1, and counts equally.

| Use | When |
|---|---|
| covariance $S$ | the variables share a unit and their variances are comparable, and differences in variance are meaningful (e.g. the same test score at several ages) |
| correlation $R$ | different units, or very different variances: the usual case |

With $R$, the total variance is $p$, and the eigenvalues average 1.

🔮 **3.1** Run PCA on the **raw** (unscaled) WDBC features. Which variable dominates PC1? Answer with its column name.
""")
nb.learner("inches-dominate", r"""
predict("inches-dominate", todo)
""")
nb.code(r"""
raw <- prcomp(X)                         # covariance PCA (no scaling)
round(raw$rotation[, 1], 4)              # PC1's direction
round(raw$sdev^2 / sum(raw$sdev^2), 4)   # share of variance per component
""")
nb.md(r"""
💬 **3.2** WDBC's PC1 from the covariance matrix "explains 99.97% of the variance". Why is that sentence true, and why is it useless? When *would* you choose the covariance matrix?
""")
nb.answer("scale-or-not")

# ---------------------------------------------------------------------------
nb.md(r"""
## 4 · Scores and loadings

**Scores** are the coordinates of each observation in the new axes. With $X_s$ the standardized data matrix ($n \times p$),

$$Z = X_s A, \qquad z_{ij} = \sum_k x^{s}_{ik}\, a_{kj}.$$

Row $i$ of $Z$ places observation $i$ in the component space. A plot of the first two columns is the classic "PCA plot".

**Loadings** say what each component *means*. The weights $a_{kj}$ are one version. More readable: the **correlation** between variable $k$ and component $j$, which for a correlation-matrix PCA is

$$\operatorname{cor}(X_k, Z_j) = \sqrt{\lambda_j}\; a_{kj}.$$

A component with large correlations of the same sign on every variable is a "general size" factor. One with opposite signs on two groups of variables contrasts them.

🐞 **4.1** A colleague computes WDBC's scores like this. The scores' variances should be the eigenvalues (5.48, 2.52, 0.88, …), and the scores should be uncorrelated:
""")
nb.code(r"""
e <- eigen(cor(X), symmetric = TRUE)
bad_scores <- X %*% e$vectors
round(apply(bad_scores, 2, var)[1:3], 2)
round(cor(bad_scores)[1:3, 1:3], 2)
""")
nb.md(r"""
Fix it: store the correct 569 × 10 matrix of scores in `scores_fixed`.
""")
nb.learner("debug-scores", r"""
scores_fixed <- todo

check("debug-scores", scores_fixed)
""")
nb.md(r"""
✍️ **4.2** Write `pc_scores(X, pca, q = ncol(X))`. It returns the first `q` scores, with columns named `PC1`, `PC2`, …
- Standardize `X` with the **stored** `pca$center` and `pca$scale`, so the function also scores *new* observations correctly.
- If `pca$scale` is `FALSE`, only center.

> 🧰 `paste0("PC", 1:3)` pastes element-wise (recycling `"PC"`): `"PC1" "PC2" "PC3"`. `colnames(Z) <- names` sets a matrix's column names; R's `f(x) <- value` form assigns a new value to that part of `x`. `isFALSE(x)` is `TRUE` only for a single `FALSE`, so `if (isFALSE(pca$scale))` is safe even when `scale` holds 10 numbers.
""")
nb.learner("scores", r"""
pc_scores <- function(X, pca, q = ncol(as.matrix(X))) {
  # your code here
  todo()
}

check("scores", pc_scores)
""")
nb.md(r"""
✍️ **4.3** Write `loading_correlations(pca)`: the $p \times p$ matrix of correlations between variables (rows) and components (columns).
""")
nb.learner("loading-corr", r"""
loading_correlations <- function(pca) {
  # your code here
  todo()
}

check("loading-corr", loading_correlations)
""")
nb.code(r"""
wdbc_pca <- pca_eigen(X)
L <- loading_correlations(wdbc_pca)
dimnames(L) <- list(colnames(X), paste0("PC", 1:10))
round(L[, 1:2], 2)
""")
nb.md(r"""
Because $A$ is orthogonal, the scores keep the **distances** between observations: $\lVert Z_i - Z_j \rVert^2 = (X_i - X_j)^\top A A^\top (X_i - X_j) = \lVert X_i - X_j \rVert^2$. That's what makes a PCA plot a faithful *map* of the observations, when the plotted components carry most of the variance.

🔮 **4.4** Patients 1 and 2 are 7.08 apart in the standardized 10-dimensional space. Using only their PC1 and PC2 scores, is their distance `"smaller"`, `"same"` or `"larger"`?
""")
nb.learner("distance-kept", r"""
predict("distance-kept", todo)
""")
nb.code(r"""
Z <- prcomp(X, scale. = TRUE)$x
c(standardized = dist(scale(X)[1:2, ]), all_10_pcs = dist(Z[1:2, ]), first_2_pcs = dist(Z[1:2, 1:2]))
""")
nb.md(r"""
★ **4.5** Keeping $q$ components means approximating the standardized data by $X_s A_q A_q^\top$, where $A_q$ is the first $q$ columns of $A$.

Write `reconstruct(X, pca, q)`, returning that approximation **in the original units**: undo the scaling, then the centering. With $q = p$ you must get `X` back exactly.
""")
nb.learner("reconstruction", r"""
reconstruct <- function(X, pca, q) {
  # your code here
  todo()
}

check("reconstruction", reconstruct)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 5 · Mini-project: compressing WDBC

✍️ **5.1** With your `pca_eigen()` on the 10 standardized features, store:
- `wdbc_values`: the 10 eigenvalues
- `share_2`: the share of the total variance that the first two components carry
""")
nb.learner("wdbc-eigen", r"""
wdbc_values <- todo
share_2 <- todo

check("wdbc-eigen", wdbc_values, share_2)
""")
nb.code(r"""
ev <- eigen(cor(X), symmetric = TRUE)$values
data.frame(component = paste0("PC", 1:10), eigenvalue = round(ev, 3),
           share = round(ev / 10, 3), cumulative = round(cumsum(ev) / 10, 3))
""")
nb.md(r"""
💬 **5.2** Look at the eigenvalues and at the loadings table from 4.3.
- What do the 10 measurements have in common that PC1 captures?
- What does PC2 contrast?
- The last eigenvalue is almost 0. Which near-exact relationship between the features could cause that? (Look at the formulas in section 0.)
""")
nb.answer("what-compressed")

# ---------------------------------------------------------------------------
nb.md(r"""
## Wrap-up

💬 Answer briefly, in your own words.

1. Why are the principal components eigenvectors? Give the argument in two sentences.
2. What do $\det R \approx 0$ and a KMO of 0.8 each tell you, and what don't they tell you?
3. Why must new observations be standardized with the *training* data's means and standard deviations?
4. What does PCA keep exactly, and what does it lose, when you keep only $q < p$ components?

> 🐍 **In Python:** `np.linalg.eigh(np.corrcoef(X.T))` gives the same eigenvalues, in increasing order. `sklearn.decomposition.PCA` after `StandardScaler` reports `explained_variance_` equal to these eigenvalues times $n/(n-1)$, because `StandardScaler` divides by $n$, not $n - 1$. The shares (`explained_variance_ratio_`) are identical.
""")
nb.answer("wrap-up", "> Your answers:")
nb.code(r"""
progress()
""")
nb.md(r"""
**Next:** `02 · PCA in practice`: how many components to keep, `prcomp()`, tidymodels and FactoMineR side by side, biplots, and what PCA sees in the diagnoses it never used. If you use Claude Code with this repository, `/tutor review m02/01` gives you feedback.
""")

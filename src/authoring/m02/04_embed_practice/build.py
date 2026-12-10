"""Builder: Module II · 04 — Neighbor embeddings in practice (an R notebook)."""
from nbbuild import Notebook

UCI = "https://doi.org/10.24432/C5DW2B"
DIGITS = "https://doi.org/10.24432/C50P49"

nb = Notebook(
    nb_id="m02/04",
    filename="04_neighbor-embeddings-in-practice.ipynb",
    title="Neighbor embeddings in practice",
    subtitle="Rtsne, uwot and step_umap behind one interface; maps judged by numbers, not by eye",
    grader="m02/embed_practice",
    language="R",
    can_do=["run PCA, t-SNE and UMAP through one function, and explore their parameters in one grid",
            "score any 2-D map: neighbors kept, distance ranks kept, labels readable",
            "spot the input mistakes and convergence problems that a pretty map hides",
            "say what a t-SNE or UMAP map can and cannot show (sizes, gaps, noise, seeds)",
            "place new observations on a UMAP map with a recipe, and see why supervised maps mislead",
            "choose between PCA and a neighbor embedding for a given dataset"],
    builds_on="Notebook 03 (how t-SNE and UMAP work), Notebook 02 (prcomp, recipes: prep/bake), "
              "m01/07 (scaling; fit on training data only).",
    effort="≈ 2 h",
    sources=["Diplomado *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026), Module II: "
             "the slides *Algoritmo t-SNE* and *UMAP*, and the scripts `WDBC2026_2.R` and `WDBC2026_3.R` "
             "(course materials on the module's Google Classroom)",
             "Wattenberg, Viégas & Johnson (2016), *How to Use t-SNE Effectively*, Distill; "
             "Kobak & Linderman (2021), *Initialization is critical for preserving global data structure in both "
             "t-SNE and UMAP*, Nature Biotechnology 39",
             f"Data: Wolberg, Mangasarian, Street & Street, *Breast Cancer Wisconsin (Diagnostic)*, [{UCI}]({UCI}); "
             f"Alpaydin & Kaynak, *Optical Recognition of Handwritten Digits*, [{DIGITS}]({DIGITS}). "
             "Both from the UCI Machine Learning Repository, CC BY 4.0"],
    concept_map=["setup: the tools", "one interface, many tools", "judging a map with numbers", "the unscaled grid",
                 "parameters and convergence", "reading maps without fooling yourself", "new observations",
                 "mini-project: when does a nonlinear map pay off?"],
)

# ---------------------------------------------------------------------------
nb.md(r"""
## 0 · Setup: two datasets, four tools

- **WDBC**: the 569 patients and 10 nucleus features of Notebooks 01–03, in different units, so they get **standardized**.
- **Handwritten digits**: 1797 scanned digits (0–9) written by 13 people. Each scan was cut into an 8 × 8 grid, and each cell counts the inked pixels in its 4 × 4 block (0–16). So each row has **64 features in the same unit**, columns `r1c1` (top left) to `r8c8`. `load_digits()` downloads it from the UCI repository the first time. It's the same set as scikit-learn's `load_digits()`.
""")
nb.code(r"""
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)
  library(embed)     # step_umap() for recipes
})
selfgrade::start("m02/embed_practice")   # check(), hint(), predict(), progress(), loaders, map_accuracy(), toy data

wdbc <- load_wdbc()
wdbc_raw <- wdbc |> select(-id, -diagnosis) |> as.matrix()   # 569 x 10, raw units
X <- scale(wdbc_raw)                                          # standardized

digits <- load_digits()
D <- digits |> select(starts_with("r")) |> as.matrix()        # 1797 x 64 ink counts
count(digits, digit) |> t()
""")
nb.code(r"""
image(t(matrix(D[1, ], 8, byrow = TRUE))[, 8:1], col = grey.colors(17, rev = TRUE), axes = FALSE,
      main = paste("The first digit, a", digits$digit[1]))
""")
nb.md(r"""
**The tools.** Several R packages do the same job. This notebook uses three and wraps them behind one function:

| Package | Call | Returns | Defaults that surprise |
|---|---|---|---|
| `Rtsne` | `Rtsne(X, perplexity = 30, eta = 200, max_iter = 1000)` | a list: the map in `$Y`, the cost every 50 iterations in `$itercosts` | runs a PCA to 50 dimensions first (`pca = TRUE`); `normalize = TRUE` divides the whole matrix by its largest absolute value, which does **not** standardize the columns; stops on duplicate rows unless `check_duplicates = FALSE`; needs $n - 1 \ge 3 \times$ perplexity |
| `uwot` | `umap(X, n_neighbors = 15, min_dist = 0.01)` | a matrix (a model too, with `ret_model = TRUE`) | no scaling unless `scale = TRUE`; `min_dist` defaults to 0.01 (Python's umap-learn: 0.1); starts from a spectral layout |
| `embed` | `step_umap(..., neighbors = 15, num_comp = 2, seed = c(1, 2))` | a recipe step: `prep()` fits, `bake()` maps any data | a **random** seed unless you pass `seed`; `outcome =` makes it supervised (section 6) |
| `tsne` | `tsne(X, perplexity = 30)` | a matrix | pure R and exact: minutes for a few hundred rows. The course uses it; we skip it |

For 3 dimensions, pass `dims = 3` (`Rtsne`) or `n_components = 3` (`uwot`). A 3-D scatter is still a flat picture that you have to rotate, so it's rarely worth it.
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 1 · One interface, many tools

Each package returns something different: a list, a matrix, a recipe. A small wrapper that always returns the same shape saves writing every plot and score three times.

✍️ **1.1** Write `embed_2d(X, method = c("pca", "tsne", "umap"), seed = 1, scale = TRUE, ...)`, returning a tibble with columns `dim1` and `dim2`:
1. If `scale`, standardize `X`.
2. Call `set.seed(seed)` right before the method runs, so the map is reproducible.
3. Run the method: `"pca"` gives the first two `prcomp()` scores; `"tsne"` calls `Rtsne::Rtsne(X, pca = FALSE, check_duplicates = FALSE, ...)$Y`; `"umap"` calls `uwot::umap(X, ...)`.
4. Pass the extra arguments in `...` on to the method (`perplexity = 5`, `n_neighbors = 50`, ...).
""")
nb.learner("embed-2d", r"""
embed_2d <- function(X, method = c("pca", "tsne", "umap"), seed = 1, scale = TRUE, ...) {
  # your code here
  todo()
}

check("embed-2d", embed_2d)
""")
nb.md(r"""
The course explores parameters by writing the same loop several times. Write it once.

✍️ **1.2** Write `embedding_grid(X, method, grid, seed = 1, scale = TRUE)`. `grid` is a data frame with one row per parameter combination, for example `expand.grid(perplexity = c(10, 30))`. Return one long tibble with:
- the parameter columns
- `row`, the observation's index
- `dim1` and `dim2`

> 🧰 **How the code works.** `do.call(f, list_of_args)` calls `f` with the arguments in a list. `as.list(grid[i, , drop = FALSE])` turns row $i$ of the grid into such a list, named by the columns.
""")
nb.learner("embedding-grid", r"""
embedding_grid <- function(X, method, grid, seed = 1, scale = TRUE) {
  # your code here
  todo()
}

check("embedding-grid", embedding_grid)
""")
nb.code(r"""
g <- embedding_grid(X, "tsne", data.frame(perplexity = c(5, 30, 100)), scale = FALSE)
g$diagnosis <- wdbc$diagnosis[g$row]
ggplot(g, aes(dim1, dim2, colour = diagnosis)) +
  geom_point(size = 0.5) +
  facet_wrap(~perplexity, labeller = label_both, scales = "free") +
  labs(title = "t-SNE of WDBC at three perplexities", x = NULL, y = NULL)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 2 · Judging a map with numbers

The course chooses the "final" parameters by looking at the maps. Your eyes are good at finding patterns, including ones that aren't there. Two numbers describe what a map keeps:

| Score | Question | Rewards |
|---|---|---|
| **neighbors kept** | Of each point's $k$ nearest neighbors in the data, what share are also among its $k$ nearest on the map? | local structure: what t-SNE and UMAP optimize |
| **distance rank correlation** | Spearman's $\rho$ (m01/04) between all pairwise distances in the data and on the map | global layout: what PCA optimizes |

The provided `map_accuracy(Y, labels, k = 10)` adds a third: the share of points whose 10 map neighbors mostly share their label (a $k$-nearest-neighbor vote). The map never sees the labels, so it measures how readable they are.

✍️ **2.1** Write `knn_preservation(X, Y, k = 10)`. `FNN::get.knn(M, k)$nn.index` gives each row's $k$ nearest neighbors, excluding itself.
""")
nb.learner("knn-preservation", r"""
knn_preservation <- function(X, Y, k = 10) {
  # your code here
  todo()
}

check("knn-preservation", knn_preservation)
""")
nb.md(r"""
✍️ **2.2** Write `distance_rank_cor(X, Y)`. `as.vector(dist(M))` lists all pairwise distances. `cor(a, b, method = "spearman")` gives Spearman's $\rho$.
""")
nb.learner("distance-rank-cor", r"""
distance_rank_cor <- function(X, Y) {
  # your code here
  todo()
}

check("distance-rank-cor", distance_rank_cor)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 3 · 🐞 The unscaled grid

A colleague explores UMAP on WDBC, as the course's scripts do:
""")
nb.code(r"""
set.seed(1)
colleague_map <- uwot::umap(wdbc_raw, n_neighbors = 15)
ggplot(data.frame(colleague_map, diagnosis = wdbc$diagnosis), aes(X1, X2, colour = diagnosis)) +
  geom_point(size = 0.8) +
  labs(title = "Colleague's UMAP of WDBC: looks reasonable", x = NULL, y = NULL)
""")
nb.md(r"""
🐞 **3.1** The map looks fine, and it's wrong. Find the problem (Notebook 01, section 3, has a clue) and store the corrected map, with the same `n_neighbors` and seed, in `map_fixed`. The cell after it scores both maps against the neighbors of the standardized data.

> ⚠️ Neither package will save you. `uwot::umap()` doesn't scale by default, and `Rtsne`'s `normalize = TRUE` divides the whole matrix by one number, so `area_mean` still dominates.
""")
nb.learner("debug-unscaled", r"""
map_fixed <- todo

check("debug-unscaled", map_fixed)
""")
nb.code(r"""
c(colleague = knn_preservation(X, colleague_map), fixed = knn_preservation(X, embed_2d(wdbc_raw, "umap")))
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 4 · Parameters and convergence

| Parameter | Method | Sets | Small values | Large values |
|---|---|---|---|---|
| `perplexity` | t-SNE | effective number of neighbors (Notebook 03) | fine detail, spurious clumps | broad layout, detail lost; must stay below $(n-1)/3$ in `Rtsne` |
| `n_neighbors` | UMAP | neighbors in the graph | the same | the same |
| `min_dist` | UMAP | how tightly map points may pack | tight islands | spread-out groups |
| `eta`, `max_iter` / `n_epochs` | both | step size, number of steps | may stop before converging | slower; too large a step diverges |
| `seed` | both | the random start | — | — |

🔮 **4.1** `Rtsne()` on the first 100 patients with `perplexity = 40`: does it `"run"` or stop with an `"error"`?
""")
nb.learner("perplexity-limit", r"""
predict("perplexity-limit", todo)
""")
nb.code(r"""
tryCatch(dim(Rtsne::Rtsne(X[1:100, ], perplexity = 40)$Y), error = function(e) conditionMessage(e))
""")
nb.md(r"""
🔮 **4.2** UMAP on the digits with `min_dist = 0.8` instead of `0.01`: will the digit groups look `"tighter"` or `"looser"`?
""")
nb.learner("min-dist-spread", r"""
predict("min-dist-spread", todo)
""")
nb.code(r"""
md <- embedding_grid(D, "umap", data.frame(min_dist = c(0.01, 0.8)), scale = FALSE)
md$digit <- digits$digit[md$row]
ggplot(md, aes(dim1, dim2, colour = digit)) +
  geom_point(size = 0.4) +
  facet_wrap(~min_dist, labeller = label_both, scales = "free") +
  labs(title = "Same neighbors, different packing", x = NULL, y = NULL)
""")
nb.md(r"""
> ⚠️ The course's grid includes `min_dist = 1.1`, larger than `spread` (1 by default). `uwot` accepts it without a word, but the target curve of Notebook 03 then stays at 1 past the point where it should start decaying. Python's umap-learn refuses. Keep `min_dist` ≤ `spread`.

**Did the optimizer finish?** `Rtsne` records the cost, KL$(P \,\|\, Q)$, every 50 iterations in `$itercosts`. For the first 250 iterations $P$ is multiplied by 12 (early exaggeration, Notebook 03), so those first values are inflated: ignore them. The course compares learning rates `eta` from 10 to 200 at a fixed `max_iter = 500`:
""")
nb.code(r"""
set.seed(1); fit_eta10  <- Rtsne::Rtsne(X, pca = FALSE, eta = 10,  max_iter = 500)
set.seed(1); fit_eta200 <- Rtsne::Rtsne(X, pca = FALSE, eta = 200, max_iter = 500)
round(rbind(eta10 = fit_eta10$itercosts, eta200 = fit_eta200$itercosts), 3)
""")
nb.md(r"""
✍️ **4.3** Write `converged(fit, tol = 0.01)`: `TRUE` if the cost dropped by less than `tol` (as a share of the previous value) between the last two recorded values.
""")
nb.learner("converged", r"""
converged <- function(fit, tol = 0.01) {
  # your code here
  todo()
}

check("converged", converged)
""")
nb.code(r"""
c(eta10 = converged(fit_eta10), eta200 = converged(fit_eta200))
""")
nb.md(r"""
★ **4.4** **Seeds.** Store four maps of the standardized WDBC in `seed_maps`: t-SNE with seeds 1 and 2, then UMAP with seeds 1 and 2. In `stability`, store `c(tsne = ..., umap = ...)`: for each method, `knn_preservation()` between its two maps, which is the share of map neighbors the two runs agree on.
""")
nb.learner("seed-stability", r"""
seed_maps <- todo
stability <- todo

check("seed-stability", stability, seed_maps)
""")
nb.md(r"""
★ **4.5** **Choosing a perplexity with numbers.** For perplexities 5, 30, 100 and 180, make a t-SNE map of the standardized WDBC and score it. Store `perp_sweep`: a tibble with columns `perplexity`, `kept` (10 neighbors) and `dist_cor`.
""")
nb.learner("perplexity-sweep", r"""
perp_sweep <- todo

check("perplexity-sweep", perp_sweep)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 5 · Reading maps without fooling yourself

Notebook 03 showed why: each point's bandwidth adapts to its local density, and the cost (KL) barely penalizes misplacing pairs that were far apart in the data. Two experiments make the consequences concrete.

🔮 **5.1** `toy_two_spreads()` has two groups in 10-D, far apart. Group "wide" is **5 times** as spread out as group "tight". In a t-SNE map, will "wide" look about 5 times larger (`"larger"`) or about the `"same"` size?
""")
nb.learner("equal-sizes", r"""
predict("equal-sizes", todo)
""")
nb.code(r"""
two <- toy_two_spreads()
set.seed(1)
Y_two <- Rtsne::Rtsne(two$X, pca = FALSE)$Y
spread <- function(M, g) tapply(seq_len(nrow(M)), g, function(i) mean(sqrt(rowSums(sweep(M[i, ], 2, colMeans(M[i, ]))^2))))
rbind(data = spread(two$X, two$group), tsne_map = spread(Y_two, two$group))   # mean distance to the group's center
""")
nb.md(r"""
🔮 **5.2** `toy_noise()` is 300 points of pure Gaussian noise in 10-D: no groups at all. With `perplexity = 2`, will the t-SNE map look like one even `"blob"` or show `"clumps"`?
""")
nb.learner("noise-clusters", r"""
predict("noise-clusters", todo)
""")
nb.code(r"""
noise <- toy_noise()
set.seed(1); n2  <- Rtsne::Rtsne(noise, perplexity = 2, pca = FALSE)$Y
set.seed(1); n30 <- Rtsne::Rtsne(noise, perplexity = 30, pca = FALSE)$Y
rbind(data.frame(n2, perplexity = "2"), data.frame(n30, perplexity = "30")) |>
  ggplot(aes(X1, X2)) +
  geom_point(size = 0.6) +
  facet_wrap(~perplexity, labeller = label_both, scales = "free") +
  labs(title = "Pure noise, two perplexities", x = NULL, y = NULL)
""")
nb.md(r"""
**Rules for reading a t-SNE or UMAP map**

| You see | It means | It doesn't mean |
|---|---|---|
| points close together | they're neighbors in the data | — |
| a group's **size** | nothing reliable | how spread out the group is (5.1) |
| **gaps** between groups | the groups are separate | how different they are (7.3 measures it) |
| clumps at a low perplexity or `n_neighbors` | possibly noise (5.2) | that groups exist |
| the **axes** | nothing: the map can be rotated or mirrored freely | a variable or a direction, as in PCA |
| a pattern in one run | a hypothesis | a finding, until it survives other seeds and parameters (4.4–4.5) |

> ⚠️ The course draws normal ellipses around each diagnosis on t-SNE maps (`ggscatter(..., ellipse.type = "norm")`). An ellipse summarizes a spread, and spread on these maps is an artifact. Use ellipses on PCA scores, not on t-SNE or UMAP maps.

💬 **5.3** A colleague's UMAP of customers shows three islands, one twice as big as the others and far from them. They conclude that there are three customer types, that the big one is the most varied, and that it's the most different from the rest. Which of those claims can the map support, and how would you check each one?
""")
nb.answer("what-you-can-claim")

# ---------------------------------------------------------------------------
nb.md(r"""
## 6 · New observations

PCA stores its centers, scales and eigenvectors, so new rows get scores from a formula (Notebook 01). t-SNE stores nothing: to add a patient, you rerun everything, and all the points move. UMAP keeps its neighbor graph, so it **can** place new points onto an existing map, either with `uwot::umap(..., ret_model = TRUE)` and `umap_transform()`, or with recipes' `step_umap()`. The second fits m01/07's rule: `prep()` on the training data, `bake()` anything.
""")
nb.code(r"""
set.seed(10)
train_rows <- sample(nrow(wdbc), 400)
train <- wdbc[train_rows, ]
test <- wdbc[-train_rows, ]
c(train = nrow(train), test = nrow(test))
""")
nb.md(r"""
✍️ **6.1** Build `umap_prep`, a recipe **prepped on `train`** that:
- keeps `id` and `diagnosis` as id columns (they come along but don't enter the map)
- normalizes the 10 features
- adds `step_umap()` on the predictors (selectors: Notebook 02, 2.3) with 2 components, `neighbors = 15` and `seed = c(1, 2)`
""")
nb.learner("umap-recipe", r"""
umap_prep <- todo

check("umap-recipe", umap_prep)
""")
nb.code(r"""
if (inherits(umap_prep, "recipe")) {
  bind_rows(train = bake(umap_prep, new_data = NULL), test = bake(umap_prep, new_data = test), .id = "set") |>
    ggplot(aes(UMAP1, UMAP2, colour = diagnosis, shape = set)) +
    geom_point(size = 1) +
    scale_shape_manual(values = c(test = 4, train = 16)) +
    labs(title = "Test patients placed onto the training map")
}
""")
nb.md(r"""
★ **6.2** `step_umap(..., outcome = vars(diagnosis))` makes UMAP **supervised**: it uses the labels to build the map, pulling patients with the same diagnosis together. Build `sup_prep`, the supervised version prepped on `train` (with `diagnosis` as the recipe's outcome: `recipe(diagnosis ~ ., data = select(train, -id))`). The check compares how well the diagnosis can be read off the training map and off the test patients, for both versions.
""")
nb.learner("supervised-leak", r"""
sup_prep <- todo

check("supervised-leak", sup_prep)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 7 · Mini-project: when does a nonlinear map pay off?

The slides present t-SNE and UMAP as improvements on PCA. Whether they are depends on the data. Put the three methods side by side on both datasets.

> ⚠️ **Don't standardize the digits.** All 64 features share one unit (ink counts), so their natural scale is meaningful. Three pixels are blank in every image, and `scale()` divides them by an sd of 0, which gives `NaN`. Standardize when the units differ (WDBC), not by reflex.

✍️ **7.1** Store `method_table`: one row per dataset × method (6 rows), with columns `dataset` (`"wdbc"`, `"digits"`), `method` (`"pca"`, `"tsne"`, `"umap"`), `kept`, `dist_cor` and `accuracy` (from `map_accuracy()` with the diagnosis or the digit). Use the default parameters and seed 1, and score each map against the data it was built from: standardized WDBC, raw digits.
""")
nb.learner("method-table", r"""
method_table <- todo

check("method-table", method_table)
""")
nb.code(r"""
maps <- bind_rows(lapply(c("pca", "tsne", "umap"), function(m) mutate(embed_2d(D, m, scale = FALSE), method = m, digit = digits$digit)))
ggplot(maps, aes(dim1, dim2, colour = digit)) +
  geom_point(size = 0.3) +
  facet_wrap(~method, scales = "free") +
  guides(colour = guide_legend(override.aes = list(size = 3))) +
  labs(title = "1797 handwritten digits: PCA overlaps them, the neighbor embeddings separate them", x = NULL, y = NULL)
""")
nb.md(r"""
💬 **7.2** Using your table, when would you reach for PCA, and when for t-SNE or UMAP? Why do the neighbor embeddings help so much on the digits and so little on WDBC? Which column would you show someone who wants to read *distances* off the map?
""")
nb.answer("when-nonlinear")
nb.md(r"""
★ **7.3** **Are the gaps between digit groups meaningful?** Write `centroid_cor(X, Y, labels)`:
1. Compute each label's centroid in the data `X` and on the map `Y`.
2. Return Spearman's $\rho$ between the 45 pairwise distances among the 10 centroids in the two spaces.

The check runs it on the PCA plane and on a t-SNE map of the digits.
""")
nb.learner("centroid-cor", r"""
centroid_cor <- function(X, Y, labels) {
  # your code here
  todo()
}

check("centroid-cor", centroid_cor)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## Wrap-up

💬 Answer briefly, in your own words.

1. Why is a wrapper like `embed_2d()` worth writing when you compare methods?
2. Your t-SNE maps at `eta = 10` and `eta = 200` look different. Before you call it "the effect of the learning rate", what do you check?
3. Name two things a t-SNE map cannot tell you, and the experiment from this notebook that shows each.
4. Why can UMAP map new patients and t-SNE can't? What would go wrong if you `prep()`-ed the UMAP recipe on all 569 patients and then evaluated on the test set?
5. One sentence each: when PCA, when t-SNE, when UMAP?

> 🐍 **In Python:** scikit-learn's `TSNE` has no `transform()` for new data, for the same reason as `Rtsne`. `umap.UMAP().fit(X_train).transform(X_test)` does what `step_umap()` does. scikit-learn's `trustworthiness()` is a close relative of `knn_preservation()`.
""")
nb.answer("wrap-up", "> Your answers:")
nb.code(r"""
progress()
""")
nb.md(r"""
**Next:** the rest of Module II, clustering: k-means, hierarchical methods, DBSCAN and Gaussian mixtures. They find the groups that these maps only *show*. If you use Claude Code with this repository, `/tutor review m02/04` gives you feedback.
""")

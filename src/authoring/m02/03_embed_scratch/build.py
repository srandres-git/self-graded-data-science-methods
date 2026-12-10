"""Builder: Module II · 03 — Neighbor embeddings from scratch (an R notebook)."""
from nbbuild import Notebook

UCI = "https://doi.org/10.24432/C5DW2B"

nb = Notebook(
    nb_id="m02/03",
    filename="03_neighbor-embeddings-from-scratch.ipynb",
    title="Neighbor embeddings from scratch",
    subtitle="t-SNE and UMAP built by hand: neighbor probabilities, perplexity, KL divergence and a map that moves",
    grader="m02/embed_scratch",
    language="R",
    can_do=["explain why a linear projection like PCA can't unroll curved structure",
            "turn distances into neighbor probabilities, and tune each point's bandwidth to a perplexity",
            "read entropy, perplexity and the Kullback–Leibler divergence without a probability course",
            "write t-SNE's similarities, cost and gradient, and run a small t-SNE yourself",
            "say exactly what UMAP changes: local radius, fuzzy union, min_dist curve, cross-entropy"],
    builds_on="m02/01 (PCA; projections shrink distances), m01/03 (Gaussian kernels and bandwidth, from the KDE), "
              "m01/08 (R), and calculus: derivatives and gradients.",
    effort="≈ 2 h",
    sources=["Diplomado *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026), Module II: "
             "the slides *Algoritmo t-SNE* and *UMAP*, and the scripts `WDBC2026_2.R` and `WDBC2026_3.R` "
             "(course materials on the module's Google Classroom)",
             "van der Maaten & Hinton (2008), *Visualizing Data using t-SNE*, JMLR 9; "
             "McInnes, Healy & Melville (2018), *UMAP: Uniform Manifold Approximation and Projection*, arXiv:1802.03426",
             f"Data: Wolberg, Mangasarian, Street & Street, *Breast Cancer Wisconsin (Diagnostic)*, "
             f"UCI Machine Learning Repository, CC BY 4.0, [{UCI}]({UCI})"],
    concept_map=["why go beyond PCA", "distances to neighbor probabilities", "perplexity",
                 "one symmetric P", "the map: Student-t, KL, gradient", "UMAP: three changes",
                 "mini-project: where are patients sparse?"],
)

# ---------------------------------------------------------------------------
nb.md(r"""
## 0 · Why go beyond PCA

PCA (Notebooks 01–02) finds the flat plane that keeps the most variance and projects onto it. It's fast, exact and interpretable, but it's **linear**: it can only rotate and drop axes. Data that lies along a *curved* surface can't be flattened that way.

A **manifold**, in plain words, is a low-dimensional surface living inside a higher-dimensional space: a sheet of paper (2-D) rolled up in a room (3-D), or a tangled thread (1-D) in a ball of yarn. Two points on a rolled sheet can be close in a straight line through the air, yet far apart if you walk along the paper. A good map should follow the paper.

`toy_roll()` is such a sheet: 600 points with a position `t` along the roll and a height `h`. We only "measure" `x`, `y`, `z`.
""")
nb.code(r"""
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
selfgrade::start("m02/embed_scratch")   # check(), hint(), predict(), progress(), load_wdbc(), toy data

roll <- toy_roll()
head(roll, 3)
R3 <- as.matrix(roll[, c("x", "y", "z")])
""")
nb.md(r"""
🔮 **0.1** Project the roll onto its first two principal components. Will points from **different turns** of the roll (far apart along the sheet) land on top of each other in the PCA map, `"yes"` or `"no"`?
""")
nb.learner("roll-pca", r"""
predict("roll-pca", todo)
""")
nb.md(r"""
The cell below draws the PCA map and a UMAP map (built in section 5), coloured by `t`, the true position along the sheet. It also counts, for each point, how many of its 10 nearest neighbors **on the map** come from more than half a turn away along the sheet ($|\Delta t| > \pi$).
""")
nb.code(r"""
pca_map <- prcomp(R3)$x[, 1:2]
set.seed(1)
umap_map <- uwot::umap(R3, n_neighbors = 15)

other_turn <- function(map, t, k = 10) {
  nn <- FNN::get.knn(map, k)$nn.index
  mean(abs(matrix(t[nn], nrow(nn)) - t) > pi)
}
c(PCA = other_turn(pca_map, roll$t), UMAP = other_turn(umap_map, roll$t))

maps <- rbind(data.frame(method = "PCA", d1 = pca_map[, 1], d2 = pca_map[, 2], t = roll$t),
              data.frame(method = "UMAP", d1 = umap_map[, 1], d2 = umap_map[, 2], t = roll$t))
ggplot(maps, aes(d1, d2, colour = t)) +
  geom_point(size = 0.8) +
  facet_wrap(~method, scales = "free") +
  scale_colour_viridis_c() +
  labs(title = "PCA squashes the roll; UMAP follows the sheet", x = NULL, y = NULL)
""")
nb.md(r"""
UMAP's map tears the sheet into pieces, but neighbors along the sheet stay neighbors, and the colour runs in order. That's the idea behind **neighbor embeddings** such as *t-distributed stochastic neighbor embedding* (t-SNE) and *uniform manifold approximation and projection* (UMAP). They all follow the same recipe:

1. In the original space, turn distances into **neighbor weights**: high for close points, about 0 for the rest.
2. Place the points at random on a 2-D **map**, and compute the same kind of weights there.
3. **Move the map points** until the two sets of weights agree, by minimizing a cost.

They care about *who is near whom*, not about distances. In this notebook you build each piece of t-SNE by hand, then see what UMAP changes. Notebook 04 uses the real libraries.
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 1 · From distances to neighbor probabilities

Imagine that point $i$ picks **one** neighbor at random and prefers close points. t-SNE models that choice with a **Gaussian kernel**, the bell shape of the normal density (the KDE of m01/03):

$$p_{j\mid i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \ne i} \exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)}, \qquad p_{i\mid i} = 0.$$

- $\lVert x_i - x_j\rVert^2$ is the squared Euclidean distance, `d2` below.
- The numerator is a **weight**: 1 at distance 0, falling fast once the distance passes a few $\sigma_i$.
- The denominator divides by the sum of all of $i$'s weights, so $p_{1\mid i}, \dots, p_{n\mid i}$ add up to 1: they're a probability distribution over the other $n-1$ points. Read $p_{j\mid i}$ as "the probability that $i$ picks $j$ as its neighbor".
- $\sigma_i$ is a **bandwidth**, as in the KDE: how far $i$ looks. Section 2 tunes one per point.

> 🧰 **How the code works.** `exp(-800)` is 0 in floating point, so with large distances every weight can **underflow** to 0, and 0/0 gives `NaN`. Subtracting the smallest distance first fixes it: $e^{-(d_j - m)} / \sum_k e^{-(d_k - m)} = e^{-d_j}/\sum_k e^{-d_k}$, because the factor $e^{m}$ cancels. Same probabilities, no underflow.
>
> 🧰 `diag(M)` reads a matrix's diagonal, and `diag(M) <- 0` overwrites it.

✍️ **1.1** Write `cond_probs(d2, sigma)`: given the squared distances `d2` from point $i$ to every **other** point, return $p_{j\mid i}$. Check by hand: with `d2 = c(1, 4, 9)` and $\sigma = \sqrt{0.5}$, the weights are $e^{-1}, e^{-4}, e^{-9}$.
""")
nb.learner("cond-probs", r"""
cond_probs <- function(d2, sigma) {
  # your code here
  todo()
}

check("cond-probs", cond_probs)
""")
nb.md(r"""
🐞 **1.2** A colleague computes all the rows at once from the matrix of squared distances `D2`, with one shared $\sigma$:
""")
nb.code(r"""
neighbor_matrix_colleague <- function(D2, sigma) {
  W <- exp(-D2 / (2 * sigma^2))
  W / rowSums(W)
}
D2_toy <- as.matrix(dist(toy_blobs()$X[1:6, ]))^2
P_bad <- neighbor_matrix_colleague(D2_toy, 1.5)
round(P_bad, 3)
rowSums(P_bad)   # every row sums to 1, so it "looks right"
""")
nb.md(r"""
The rows add up to 1, yet something is off. Look at the diagonal, then write the corrected `neighbor_matrix(D2, sigma)`.
""")
nb.learner("debug-diagonal", r"""
neighbor_matrix <- function(D2, sigma) {
  # your code here
  todo()
}

check("debug-diagonal", neighbor_matrix)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 2 · Perplexity: an effective number of neighbors

Which $\sigma_i$? A dense region needs a small one, or every point there would be a "neighbor"; a sparse region needs a larger one. t-SNE asks you for **one number**, the *perplexity*, and tunes every $\sigma_i$ to it. Perplexity comes from information theory, explained here from scratch.

**Surprise.** Seeing an outcome of probability $p$ "surprises" you by $-\log_2 p$ *bits*. A fair coin's heads: $-\log_2(1/2) = 1$ bit. One face of a fair 8-sided die: 3 bits. A sure thing: 0 bits. Rare outcomes are more surprising.

**Entropy** is the average surprise, weighting each outcome by its probability:

$$H(P_i) = -\sum_j p_{j\mid i} \log_2 p_{j\mid i} \quad \text{(with } 0 \log 0 = 0\text{)}.$$

It's large when the probability is spread out (hard to guess which neighbor $i$ picks) and 0 when one neighbor gets everything.

**Perplexity** turns bits back into a count:

$$\text{Perp}(P_i) = 2^{H(P_i)}.$$
""")
nb.md(r"""
🔮 **2.1** Point $i$ gives probability $1/5$ to each of five neighbors and 0 to everyone else. What's its perplexity?
""")
nb.learner("uniform-perplexity", r"""
predict("uniform-perplexity", todo)
""")
nb.md(r"""
✍️ **2.2** Write `perplexity(p)`. In R, `0 * log2(0)` is `NaN`: skip the zero entries.
""")
nb.learner("perplexity", r"""
perplexity <- function(p) {
  # your code here
  todo()
}

check("perplexity", perplexity)
""")
nb.md(r"""
**Tuning $\sigma_i$.** A larger $\sigma_i$ flattens the kernel, spreading $i$'s probability over more neighbors, so perplexity **increases** with $\sigma_i$. To hit a target we can use **bisection**, the safest root-finder there is: keep an interval $[lo, hi]$ where $f$ changes sign, look at the midpoint, keep the half where the sign still changes, and repeat. Each step halves the interval, so 40 steps make it about $2^{40} \approx 10^{12}$ times smaller. The only condition: $f(lo)$ and $f(hi)$ have opposite signs.

✍️ **2.3** Write `bisect(f, lo, hi, tol = 1e-8)`, returning $x$ with $f(x) \approx 0$. It should:
- work for increasing **and** decreasing $f$
- `stop()` if $f(lo)$ and $f(hi)$ have the same sign
- stop halving once `hi - lo < tol`

You'll reuse it for UMAP in section 5.
""")
nb.learner("bisect", r"""
bisect <- function(f, lo, hi, tol = 1e-8) {
  # your code here
  todo()
}

check("bisect", bisect)
""")
nb.md(r"""
✍️ **2.4** Write `find_sigma(d2, perp)`: the $\sigma$ for which `perplexity(cond_probs(d2, sigma))` equals `perp`. Use `bisect()` on a wide interval, for example from $10^{-6}\sqrt{\max d^2}$ to $10^{3}\sqrt{\max d^2}$.
""")
nb.learner("find-sigma", r"""
find_sigma <- function(d2, perp) {
  # your code here
  todo()
}

check("find-sigma", find_sigma)
""")
nb.md(r"""
🔮 **2.5** In `toy_blobs()`, group B is tight (sd 0.5) and group C is spread out (sd 2). With the same perplexity, which point gets the **larger** $\sigma$: `"A"` one in the middle of group B, or `"B"` one in the middle of group C?
""")
nb.learner("dense-sigma", r"""
predict("dense-sigma", todo)
""")
nb.code(r"""
blobs <- toy_blobs()
D2_blobs <- as.matrix(dist(blobs$X))^2
c(in_group_B = find_sigma(D2_blobs[31, -31], 10), in_group_C = find_sigma(D2_blobs[61, -61], 10))
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 3 · One symmetric $P$ for all pairs

$p_{j\mid i}$ and $p_{i\mid j}$ differ: an outlier $i$ picks *someone* as a neighbor, but nobody picks the outlier. t-SNE averages the two directions into one **joint** probability per pair:

$$p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}.$$

Dividing by $2n$ makes all $p_{ij}$ add up to 1 over the whole matrix. Each row of conditional probabilities sums to 1, so $\sum_j p_{ij} \ge 1/(2n)$ for every $i$: even the outlier keeps some pull on the map.

✍️ **3.1** Write `joint_p(X, perp)`, returning the $n \times n$ matrix $P$:
1. Compute the squared distances.
2. For each row, tune $\sigma_i$ on the distances to the **other** points and fill in $p_{j\mid i}$.
3. Symmetrize.
""")
nb.learner("joint-p", r"""
joint_p <- function(X, perp) {
  # your code here
  todo()
}

check("joint-p", joint_p)
""")
nb.code(r"""
P_blobs <- joint_p(blobs$X, 10)
image(P_blobs[, 90:1], axes = FALSE, col = hcl.colors(30, "Blues", rev = TRUE),
      main = "P for toy_blobs(): three blocks, one per group")
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 4 · The map: Student-t, KL and gradient descent

Now the 2-D map, with points $y_1, \dots, y_n$. We need similarities there ($Q$), a way to score how far $Q$ is from $P$, and a way to move the points.

### Scoring the mismatch: the Kullback–Leibler divergence

$$\mathrm{KL}(P \,\|\, Q) = \sum_{i \ne j} p_{ij} \log \frac{p_{ij}}{q_{ij}}.$$

- **Read it as extra surprise:** the average extra surprise (in *nats*, because of the natural log) of someone who believes the probabilities are $Q$ when they're really $P$.
- **Its range:** it's never negative, and it's 0 only when $Q = P$.
- **It's not symmetric:** each pair is weighted by $p_{ij}$, its similarity *in the data*.
""")
nb.md(r"""
🔮 **4.1** Which pair adds more to $\mathrm{KL}(P \,\|\, Q)$?
- `"A"`: real neighbors ($p = 0.2$) placed far apart on the map ($q = 0.001$)
- `"B"`: strangers ($p = 0.001$) placed close together ($q = 0.2$)
""")
nb.learner("kl-asymmetry", r"""
predict("kl-asymmetry", todo)
""")
nb.code(r"""
c(A = 0.2 * log(0.2 / 0.001), B = 0.001 * log(0.001 / 0.2))
""")
nb.md(r"""
✍️ **4.2** Write `kl(P, Q)` for vectors or matrices. Skip the entries with $p = 0$.
""")
nb.learner("kl", r"""
kl <- function(P, Q) {
  # your code here
  todo()
}

check("kl", kl)
""")
nb.md(r"""
### The crowding problem

Why not use a Gaussian on the map too? (The original SNE did.) Because a high-dimensional neighborhood doesn't fit on a plane.

🔮 **4.3** In a 10-dimensional ball, what share of the volume lies in the outer shell, between 90 % and 100 % of the radius? Give a number between 0 and 1.
""")
nb.learner("shell-volume", r"""
predict("shell-volume", todo)
""")
nb.code(r"""
d <- c(2, 3, 10, 30, 64)
data.frame(dimension = d, share_in_outer_shell = round(1 - 0.9^d, 3))   # volume grows like r^d
""")
nb.md(r"""
In high dimension, most of a point's neighborhood is at a **moderate distance**, and many points can be equally close to one point at once. In 2-D, only a few points fit at the same distance. If the map keeps the near neighbors close, the moderately close ones have nowhere to go but too close, and everything **crowds** into the middle.

★ **4.4** Measure it. Write `knn_ratio(X, k = 30)`: the median, over points, of (distance to the $k$-th nearest neighbor) / (distance to the nearest). `FNN::get.knn(X, k)$nn.dist` returns those distances, sorted. The check compares Gaussian clouds in 2-D and 10-D.
""")
nb.learner("knn-ratio", r"""
knn_ratio <- function(X, k = 30) {
  # your code here
  todo()
}

check("knn-ratio", knn_ratio)
""")
nb.md(r"""
**t-SNE's fix: a heavy-tailed kernel on the map.** On the map, similarities use the *Student-t distribution with one degree of freedom* (also called the Cauchy distribution):

$$q_{ij} = \frac{(1 + \lVert y_i - y_j\rVert^2)^{-1}}{\sum_{k \ne l} (1 + \lVert y_k - y_l\rVert^2)^{-1}}, \qquad q_{ii} = 0.$$

- Its tail falls like $1/d^2$, not like $e^{-d^2}$. At distance 3, a Gaussian weight is $e^{-9/2} \approx 0.011$ of its peak, while a Cauchy weight is still $1/10$ of it.
- So a moderately dissimilar pair can sit **far apart** on the map and still match its small $p_{ij}$. That frees up room, and clusters separate.
- There's **no $\sigma$** on the map: one fixed kernel for everyone.
- $Q$ is normalized over **all pairs at once**, not row by row.

✍️ **4.5** Write `q_matrix(Y)` for a map `Y` ($n \times 2$).
""")
nb.learner("q-matrix", r"""
q_matrix <- function(Y) {
  # your code here
  todo()
}

check("q-matrix", q_matrix)
""")
nb.md(r"""
### Moving the points: the gradient

The cost is $C = \mathrm{KL}(P \,\|\, Q)$. With $w_{ij} = (1 + \lVert y_i - y_j\rVert^2)^{-1}$, its gradient with respect to map point $y_i$ is

$$\frac{\partial C}{\partial y_i} = 4 \sum_{j} (p_{ij} - q_{ij})\, w_{ij}\, (y_i - y_j).$$

Read it as **springs**. Gradient descent moves $y_i$ *against* the gradient:
- If $p_{ij} > q_{ij}$ (neighbors in the data, too far apart on the map), $y_i$ moves toward $y_j$: **attraction**.
- If $p_{ij} < q_{ij}$ (too close on the map), it moves away: **repulsion**.
- $w_{ij}$ weakens the springs between points that are already far apart.

> 🧰 **How the code works.** With $M = (P - Q) \circ W$ (element by element, zero diagonal), $\sum_j M_{ij}(y_i - y_j) = \big(\sum_j M_{ij}\big) y_i - (MY)_i$, so the whole gradient is `4 * (diag(rowSums(M)) - M) %*% Y`.

✍️ **4.6** Write `tsne_grad(P, Y)`, returning an $n \times 2$ matrix. The check compares it with a **numerical derivative**: nudge each coordinate by $\pm h$ and compute $(C(y + h) - C(y - h))/2h$. That's the standard way to test any gradient you write.
""")
nb.learner("tsne-grad", r"""
tsne_grad <- function(P, Y) {
  # your code here
  todo()
}

check("tsne-grad", tsne_grad)
""")
nb.md(r"""
**A complete t-SNE**, using your functions. Two tricks from the original paper:
- **Momentum:** each step keeps part of the previous one, `V <- m * V - eta * G`, like a ball rolling downhill. It speeds up the descent and rolls past small bumps. `eta` is the **learning rate** (step size).
- **Early exaggeration:** for the first iterations, $P$ is multiplied by 12. The attractions dominate, so the groups gather first, then the rest of the layout is refined.
""")
nb.code(r"""
tiny_tsne <- function(P, n_iter = 500, eta = 100, exaggeration = 12, exaggerate_for = 100, seed = 1) {
  set.seed(seed)
  Y <- matrix(rnorm(2 * nrow(P), sd = 1e-4), ncol = 2)   # start: a tiny random cloud
  V <- 0 * Y
  for (it in seq_len(n_iter)) {
    early <- it <= exaggerate_for
    G <- tsne_grad(if (early) exaggeration * P else P, Y)
    V <- (if (early) 0.5 else 0.8) * V - eta * G
    Y <- Y + V
  }
  Y
}

Y_blobs <- tiny_tsne(P_blobs, n_iter = 300)
c(KL_start = kl(P_blobs, q_matrix(matrix(rnorm(180), 90))), KL_end = kl(P_blobs, q_matrix(Y_blobs)))
ggplot(data.frame(Y_blobs, group = blobs$group), aes(X1, X2, colour = group)) +
  geom_point() +
  coord_equal() +
  labs(title = "Your t-SNE of toy_blobs()", subtitle = "Group C had 4 times group B's spread", x = NULL, y = NULL)
""")
nb.md(r"""
Look at the sizes. In the data, C's points are on average 3.9 times as far from their group's center as B's; on the map, only 1.3 times. Every point gets the same perplexity, so dense and sparse groups come out at similar sizes. Notebook 04 turns this into a rule for reading maps.
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 5 · UMAP: the same skeleton, three changes

UMAP follows the same three steps. Its justification uses topology (*fuzzy simplicial sets*), but what it computes is a short list of changes to t-SNE.

### Change 1: only the $k$ nearest neighbors, with a local radius

UMAP links each point to its `n_neighbors` $= k$ nearest neighbors only, with weights

$$w_{j\mid i} = \exp\!\left(-\frac{d_{ij} - \rho_i}{\sigma_i}\right),$$

where $d_{ij}$ is the distance (not squared) and $\rho_i$ is the distance to $i$'s **nearest** neighbor. Subtracting $\rho_i$ gives the nearest neighbor weight 1, so even an isolated point is firmly attached to something. $\sigma_i$ is tuned so that the weights add up to $\log_2 k$. It plays the role of t-SNE's perplexity calibration: same idea, different target.

★ **5.1** Write `umap_weights(d, k = length(d))`, where `d` holds the sorted distances from a point to its $k$ nearest neighbors. Reuse your `bisect()`.
""")
nb.learner("umap-weights", r"""
umap_weights <- function(d, k = length(d)) {
  # your code here
  todo()
}

check("umap-weights", umap_weights)
""")
nb.md(r"""
### Change 2: symmetrize with a fuzzy union

$i$'s weight for $j$ and $j$'s weight for $i$ differ here too. UMAP treats them as the probabilities that the two one-way links exist and keeps the probability that **at least one** exists. For independent events, $P(A \text{ or } B) = P(A) + P(B) - P(A)P(B)$:

$$w_{ij} = w_{j\mid i} + w_{i\mid j} - w_{j\mid i}\, w_{i\mid j}.$$

🔮 **5.2** If $w_{j\mid i} = 0.5$ and $w_{i\mid j} = 0.5$, what's $w_{ij}$?
""")
nb.learner("union-value", r"""
predict("union-value", todo)
""")
nb.md(r"""
✍️ **5.3** Write `fuzzy_union(W)`, where `W[i, j]` holds $w_{j\mid i}$.
""")
nb.learner("fuzzy-union", r"""
fuzzy_union <- function(W) {
  # your code here
  todo()
}

check("fuzzy-union", fuzzy_union)
""")
nb.code(r"""
fuzzy_union(matrix(c(0, 0.5, 0.5, 0), 2))
""")
nb.md(r"""
### Change 3: a tunable kernel on the map, and a cost with explicit repulsion

On the map, UMAP uses $v_{ij} = 1 / (1 + a\, d_{ij}^{2b})$. With $a = b = 1$ it's t-SNE's kernel. $a$ and $b$ are chosen so the curve stays close to 1 up to the distance **`min_dist`** and then decays: `min_dist` sets how tightly map points may pack. It is **not** normalized over all pairs, and the cost is a *cross-entropy* summed over pairs:

$$C = \sum_{i<j} \Big[\underbrace{w_{ij} \log \frac{w_{ij}}{v_{ij}}}_{\text{attraction}} + \underbrace{(1 - w_{ij}) \log \frac{1 - w_{ij}}{1 - v_{ij}}}_{\text{repulsion}}\Big].$$

- The first term is KL's: it's large when neighbors ($w$ high) are far apart on the map ($v$ low).
- The second term is new: it's large when non-neighbors ($w \approx 0$) sit close on the map ($v \approx 1$). t-SNE gets its repulsion only indirectly, through normalizing $Q$.
- Each pair's term stands alone, so UMAP can **sample** a few non-neighbor pairs per step (*negative sampling*) instead of visiting all $n^2$. That's most of its speed.

★ **5.4** Write `fit_ab(min_dist, spread = 1)`: fit $a$ and $b$ by least squares to the target curve, which is 1 for $d <$ `min_dist` and $e^{-(d - \text{min\_dist})/\text{spread}}$ beyond, on 300 points from 0 to 3 × `spread`. Use `optim()`. Return a named vector, `c(a = ..., b = ...)`. The check compares your values with `uwot`'s.
""")
nb.learner("min-dist-curve", r"""
fit_ab <- function(min_dist, spread = 1) {
  # your code here
  todo()
}

check("min-dist-curve", fit_ab)
""")
nb.md(r"""
**t-SNE and UMAP side by side**

| | t-SNE | UMAP |
|---|---|---|
| neighbors in the data | all points, Gaussian, $\sigma_i$ set by the perplexity | $k$ nearest only, $e^{-(d - \rho_i)/\sigma_i}$, $\sigma_i$ set by $\log_2 k$ |
| symmetrize | average, $(p_{j\mid i} + p_{i\mid j})/2n$ | fuzzy union, $a + b - ab$ |
| map kernel | $1/(1 + d^2)$, normalized over all pairs | $1/(1 + a d^{2b})$, not normalized; `min_dist` sets $a, b$ |
| cost | $\mathrm{KL}(P \,\|\, Q)$ | cross-entropy: attraction + repulsion |
| starting map | random (or the PCA scores) | a *spectral* layout: eigenvectors of the neighbor graph, an eigenvalue problem like PCA's |
| new observations | rerun everything | can be placed on an existing map |
| work per step | all $n^2$ pairs (Barnes–Hut trees: about $n \log n$) | about $n k$ edges plus sampled repulsions |

The main knobs: t-SNE's `perplexity` and UMAP's `n_neighbors` both set **how many neighbors count**; UMAP's `min_dist` sets **how tightly points pack**.
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 6 · Mini-project: where are the patients sparse?

Your $\sigma_i$ are a by-product of t-SNE, and a useful one: $\sigma_i$ is how far patient $i$ has to look to find 30 effective neighbors. A large $\sigma_i$ means a **sparse** region of the 10-dimensional feature space. The data is WDBC (Notebook 01): 569 patients, 10 nucleus features, **standardized** so that no unit dominates the distances (Notebook 01, section 3).
""")
nb.code(r"""
wdbc <- load_wdbc()
X <- wdbc |> select(-id, -diagnosis) |> as.matrix() |> scale()
dim(X)
""")
nb.md(r"""
✍️ **6.1** Compute:
- `sigma_wdbc`: each patient's $\sigma_i$ at perplexity 30
- `sigma_by_diag`: the median $\sigma$ for B and for M, as a named vector
""")
nb.learner("sigma-by-diagnosis", r"""
sigma_wdbc <- todo
sigma_by_diag <- todo

check("sigma-by-diagnosis", sigma_wdbc, sigma_by_diag)
""")
nb.md(r"""
💬 **6.2** What does the difference in $\sigma$ say about benign and malignant nuclei? In a t-SNE map, will the malignant group look more spread out than the benign one? (Recall the toy blobs in section 4.)
""")
nb.answer("sparse-meaning")
nb.md(r"""
★ **6.3** Run your own t-SNE on all 569 patients: build $P$ at perplexity 30 with `joint_p()`, then optimize it with `tiny_tsne()`, and store the map in `Y_wdbc`. The check compares its KL with that of the 2-D PCA scores. The cell after it draws your map. This takes about half a minute.
""")
nb.learner("wdbc-tiny-tsne", r"""
Y_wdbc <- todo

check("wdbc-tiny-tsne", Y_wdbc)
""")
nb.code(r"""
if (is.matrix(Y_wdbc)) {
  ggplot(data.frame(Y_wdbc, diagnosis = wdbc$diagnosis), aes(X1, X2, colour = diagnosis)) +
    geom_point(size = 0.8) +
    coord_equal() +
    labs(title = "Your t-SNE of 569 patients (the labels were not used)", x = NULL, y = NULL)
}
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## Wrap-up

💬 Answer briefly, in your own words.

1. What does a perplexity of 30 mean, and why does t-SNE need a different $\sigma_i$ for each point?
2. Why does $\mathrm{KL}(P \,\|\, Q)$ make t-SNE keep neighborhoods but not large distances?
3. What problem does the Student-t kernel on the map solve?
4. Name the three changes UMAP makes to t-SNE, and the parameter that controls each one.
5. PCA has a formula for new observations; t-SNE doesn't. Why not?

> 🐍 **In Python:** `sklearn.manifold.TSNE(perplexity=30, init="pca")` and the `openTSNE` package for t-SNE; `umap.UMAP(n_neighbors=15, min_dist=0.1)` from `umap-learn` for UMAP. Both return the map as an $n \times 2$ array, as here.
""")
nb.answer("wrap-up", "> Your answers:")
nb.code(r"""
progress()
""")
nb.md(r"""
**Next:** Notebook 04 uses the real libraries (`Rtsne`, `uwot`, recipes' `step_umap()`), measures what a map keeps and loses, and shows how to avoid misreading one. If you use Claude Code with this repository, `/tutor review m02/03` gives you feedback.
""")

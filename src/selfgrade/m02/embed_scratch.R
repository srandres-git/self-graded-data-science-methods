# Grading for Module II · 03 — Neighbor embeddings from scratch (t-SNE and UMAP).
#
# ⚠️ SPOILERS: the reference computations used for grading live in this file.
# Try the exercises first; read this afterwards if you want to compare approaches.

session("m02/03", "Neighbor embeddings from scratch", packages = c("dplyr", "ggplot2", "uwot", "FNN"))

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

# ===========================================================================
# Toy data
# ===========================================================================

# A rolled-up sheet in 3-D: `t` is the position along the roll, `h` the height. Only x, y, z are "measured".
toy_roll <- function(n = 600, seed = 42) {
  set.seed(seed)
  t <- 1.5 * pi * (1 + 2 * runif(n))
  h <- 30 * runif(n)
  tibble::tibble(x = t * cos(t), y = h, z = t * sin(t), t = t, h = h)
}

# Three groups of 30 points in 5-D: two close to each other, one far away, with different spreads.
toy_blobs <- function() {
  set.seed(7)
  centers <- rbind(c(0, 0, 0, 0, 0), c(4, 0, 0, 0, 0), c(0, 12, 0, 0, 0))
  spread <- c(1, 0.5, 2)
  X <- do.call(rbind, lapply(1:3, function(g) sweep(matrix(rnorm(30 * 5, sd = spread[g]), 30), 2, centers[g, ], "+")))
  colnames(X) <- paste0("v", 1:5)
  list(X = X, group = factor(rep(c("A", "B", "C"), each = 30)))
}

# ===========================================================================
# Reference implementations (used for grading)
# ===========================================================================

.ref_cond_probs <- function(d2, sigma) {
  e <- exp(-(d2 - min(d2)) / (2 * sigma^2))
  e / sum(e)
}

.ref_perplexity <- function(p) {
  p <- p[p > 0]
  2^(-sum(p * log2(p)))
}

.ref_bisect <- function(f, lo, hi, tol = 1e-8) {
  flo <- f(lo); fhi <- f(hi)
  if (sign(flo) == sign(fhi)) stop("f(lo) and f(hi) must have opposite signs")
  while (hi - lo > tol) {
    mid <- (lo + hi) / 2
    if (sign(f(mid)) == sign(flo)) lo <- mid else hi <- mid
  }
  (lo + hi) / 2
}

.ref_find_sigma <- function(d2, perp) {
  .ref_bisect(function(s) .ref_perplexity(.ref_cond_probs(d2, s)) - perp, 1e-6 * sqrt(max(d2)), 1e3 * sqrt(max(d2)),
              tol = 1e-10 * sqrt(max(d2)))
}

.ref_neighbor_matrix <- function(D2, sigma) {
  W <- exp(-D2 / (2 * sigma^2))
  diag(W) <- 0
  W / rowSums(W)
}

.ref_sigmas <- function(X, perp) {
  D2 <- as.matrix(dist(X))^2
  vapply(seq_len(nrow(D2)), function(i) .ref_find_sigma(D2[i, -i], perp), numeric(1))
}

.ref_joint_p <- function(X, perp) {
  D2 <- as.matrix(dist(X))^2
  n <- nrow(D2)
  Pc <- matrix(0, n, n)
  for (i in seq_len(n)) Pc[i, -i] <- .ref_cond_probs(D2[i, -i], .ref_find_sigma(D2[i, -i], perp))
  (Pc + t(Pc)) / (2 * n)
}

.ref_kl <- function(P, Q) {
  m <- P > 0
  sum(P[m] * log(P[m] / Q[m]))
}

.ref_q <- function(Y) {
  W <- 1 / (1 + as.matrix(dist(Y))^2)
  diag(W) <- 0
  W / sum(W)
}

.ref_grad <- function(P, Y) {
  Y <- as.matrix(Y)
  W <- 1 / (1 + as.matrix(dist(Y))^2)
  diag(W) <- 0
  M <- (P - W / sum(W)) * W
  4 * (diag(rowSums(M)) - M) %*% Y
}

.num_grad <- function(P, Y, h = 1e-6) {
  G <- Y * 0
  for (i in seq_along(Y)) {
    a <- Y; a[i] <- a[i] + h
    b <- Y; b[i] <- b[i] - h
    G[i] <- (.ref_kl(P, .ref_q(a)) - .ref_kl(P, .ref_q(b))) / (2 * h)
  }
  G
}

.ref_knn_ratio <- function(X, k = 30) {
  d <- FNN::get.knn(as.matrix(X), k)$nn.dist
  stats::median(d[, k] / d[, 1])
}

.ref_umap_weights <- function(d, k = length(d)) {
  rho <- d[1]
  sig <- .ref_bisect(function(s) sum(exp(-(d - rho) / s)) - log2(k), 1e-8, 1e3 * max(d - rho) + 1, tol = 1e-12)
  exp(-(d - rho) / sig)
}

.ref_fuzzy_union <- function(W) W + t(W) - W * t(W)

.ref_fit_ab <- function(min_dist, spread = 1) {
  d <- seq(0, 3 * spread, length.out = 300)
  target <- ifelse(d < min_dist, 1, exp(-(d - min_dist) / spread))
  loss <- function(par) sum((1 / (1 + par[1] * d^(2 * par[2])) - target)^2)
  stats::setNames(stats::optim(c(1, 1), loss)$par, c("a", "b"))
}

.cache <- new.env()
.real <- function() {
  if (is.null(.cache$r)) {
    w <- load_wdbc()
    X <- scale(as.matrix(select(w, -id, -diagnosis)))
    sig <- .ref_sigmas(X, 30)
    P <- .ref_joint_p(X, 30)
    pc <- prcomp(X)$x[, 1:2]
    .cache$r <- list(w = w, X = X, sigma = sig, by_diag = tapply(sig, w$diagnosis, median), P = P,
                     kl_pca = .ref_kl(P, .ref_q(pc)))
  }
  .cache$r
}

.is_answer <- function(want) function(got, w) is.character(got) && length(got) == 1 && tolower(trimws(got)) == want

# ===========================================================================
# Predictions
# ===========================================================================

prediction("roll-pca", "yes",
  paste("PCA keeps the directions of largest variance: the height and one side-to-side axis of the roll. Projecting",
        "onto them flattens the roll like stepping on it, so turns that are far apart along the sheet land on top",
        "of each other: about a quarter of each point's map neighbors come from another turn. No linear projection",
        "can unroll a sheet; it takes a method that follows neighbors."),
  compare = .is_answer("yes"))

prediction("uniform-perplexity", 5,
  paste("With 1/5 on each of five neighbors, every pick has surprise log2(5) bits, so the entropy is log2(5) and",
        "the perplexity is 2^log2(5) = 5. That's why perplexity reads as an 'effective number of neighbors'.",
        "Unequal probabilities give a smaller number than the count of nonzero entries."),
  compare = function(got, want) is.numeric(got) && length(got) == 1 && abs(got - want) < 1e-9)

prediction("dense-sigma", "B",
  paste("A fixed perplexity asks every point for the same effective number of neighbors. In a dense cluster,",
        "30 neighbors fit inside a small radius, so sigma shrinks; an isolated point has to reach further",
        "to find 30, so sigma grows. Each point gets its own bandwidth: t-SNE adapts to local density."),
  compare = .is_answer("b"))

prediction("kl-asymmetry", "A",
  paste("Pair A adds 0.2 * ln(0.2 / 0.001) = 1.06 to the KL divergence; pair B adds 0.001 * ln(0.001 / 0.2) = -0.005,",
        "almost nothing. KL weights each pair by p, its similarity in the data: tearing real neighbors apart is",
        "expensive, putting strangers close together is cheap. That's why t-SNE keeps neighborhoods, not distances."),
  compare = .is_answer("a"))

prediction("shell-volume", 0.65,
  paste("A ball's volume grows like r^d, so the inner ball of radius 0.9 holds 0.9^d of it: 81% in 2-D, but only",
        "35% in 10-D, leaving 65% in the outer shell (99.9% in 64-D). In high dimension most of a neighborhood",
        "is far away, at about the same distance: there's no room to lay all of that out faithfully on a plane."),
  compare = function(got, want) is.numeric(got) && length(got) == 1 && abs(got - want) <= 0.1)

prediction("union-value", 0.75,
  paste("a + b - ab = 0.5 + 0.5 - 0.25 = 0.75. If the two one-way edges were independent events with probability",
        "0.5 each, 'at least one exists' would have probability 1 - (1 - 0.5)(1 - 0.5) = 0.75: more than either,",
        "less than their sum."),
  compare = function(got, want) is.numeric(got) && length(got) == 1 && abs(got - want) < 1e-9)

# ===========================================================================
# Exercises
# ===========================================================================

exercise("cond-probs", "cond_probs(d2, sigma)",
  hints = c("Weights exp(-d2 / (2 * sigma^2)), then divide by their sum so they add up to 1.",
            "For numerical stability, subtract min(d2) before exponentiating: it multiplies every weight by the same constant, which the division cancels.",
            "e <- exp(-(d2 - min(d2)) / (2 * sigma^2)); e / sum(e)"),
  function(cond_probs) {
    got <- cond_probs(c(1, 4, 9), sqrt(0.5))
    want <- exp(-c(1, 4, 9)) / sum(exp(-c(1, 4, 9)))
    expect(is.numeric(got) && length(got) == 3, "Return one probability per entry of d2 (here, 3).")
    expect(abs(sum(got) - 1) < 1e-9, "The probabilities should add up to 1: divide the weights by their sum.")
    expect(isTRUE(all.equal(got, want, tolerance = 1e-9)),
           sprintf("cond_probs(c(1, 4, 9), sqrt(0.5)) should be exp(-d2) / sum(exp(-d2)) = %s. Check the 2 * sigma^2.",
                   paste(round(want, 4), collapse = ", ")))
    far <- cond_probs(c(400, 401, 410), 0.5)
    expect(all(is.finite(far)),
           paste("cond_probs(c(400, 401, 410), 0.5) returned NaN: every exp() underflowed to 0 and you divided 0 by 0.",
                 "Subtract min(d2) before exponentiating; the probabilities don't change."))
    expect(isTRUE(all.equal(far, .ref_cond_probs(c(400, 401, 410), 0.5), tolerance = 1e-9)),
           "Right on the first test, wrong on cond_probs(c(400, 401, 410), 0.5).")
    flat <- cond_probs(c(1, 4, 9), 1e4)
    expect(max(abs(flat - 1 / 3)) < 1e-6, "With a huge sigma every neighbor should get about the same probability, 1/3.")
    paste("A Gaussian kernel turns distances into 'who would I pick as a neighbor': close points get most of",
          "the probability, and sigma sets how far a point looks. Subtracting the minimum before exp() is the",
          "standard guard against underflow: it changes nothing but the rounding.")
  })

exercise("perplexity", "perplexity(p)",
  hints = c("Entropy in bits: H = -sum(p * log2(p)), over the entries with p > 0 (0 * log 0 counts as 0).",
            "Perplexity is 2^H.",
            "p <- p[p > 0]; 2^(-sum(p * log2(p)))"),
  function(perplexity) {
    expect(abs(perplexity(rep(0.25, 4)) - 4) < 1e-9, "perplexity(rep(0.25, 4)) should be 4: uniform over 4 neighbors.")
    expect(abs(perplexity(c(1, 0, 0)) - 1) < 1e-9 && is.finite(perplexity(c(1, 0, 0))),
           "perplexity(c(1, 0, 0)) should be 1. Zero probabilities must be skipped: in R, 0 * log2(0) is NaN.")
    expect(abs(perplexity(c(0.5, 0.5, 0)) - 2) < 1e-9, "perplexity(c(0.5, 0.5, 0)) should be 2.")
    p <- c(0.7, 0.2, 0.1)
    expect(abs(perplexity(p) - .ref_perplexity(p)) < 1e-9,
           sprintf("perplexity(c(0.7, 0.2, 0.1)) should be %.4f: 2 to the power of -sum(p * log2(p)).", .ref_perplexity(p)))
    sprintf(paste("perplexity(c(0.7, 0.2, 0.1)) = %.2f: three possible neighbors, but effectively only about two.",
                  "The base doesn't matter as long as it matches: exp(H in nats) equals 2^(H in bits)."), .ref_perplexity(p))
  })

exercise("bisect", "bisect(f, lo, hi, tol = 1e-8)",
  hints = c("Check the precondition first: f(lo) and f(hi) must have opposite signs, or stop() with a message.",
            "Loop while hi - lo > tol: look at mid = (lo + hi) / 2 and keep the half where the sign changes.",
            "If f(mid) has the same sign as f(lo), the root is to the right: lo <- mid; otherwise hi <- mid. Return (lo + hi) / 2."),
  function(bisect) {
    r <- bisect(function(x) x^2 - 2, 0, 2)
    expect(is.numeric(r) && length(r) == 1 && abs(r - sqrt(2)) < 1e-7, "bisect(function(x) x^2 - 2, 0, 2) should return sqrt(2) = 1.414214.")
    expect(abs(bisect(function(x) log(x), 0.01, 100) - 1) < 1e-7, "bisect(log, 0.01, 100) should return 1.")
    expect(abs(bisect(function(x) 1 - x, 0, 3) - 1) < 1e-7,
           "bisect(function(x) 1 - x, 0, 3) should return 1: f can be decreasing, too. Compare signs with f(lo), not with 0.")
    calls <- 0
    r3 <- bisect(function(x) { calls <<- calls + 1; x - 0.3 }, 0, 1, tol = 1e-3)
    expect(abs(r3 - 0.3) < 1e-3 && calls <= 20,
           sprintf("With tol = 1e-3 on [0, 1], about 10 halvings are enough; your function evaluated f %d times. Use the `tol` argument.", calls))
    expect(raises(bisect, function(x) x^2 + 1, -1, 1),
           "When f(lo) and f(hi) have the same sign there may be no root inside: stop() with a message instead of returning a number.")
    paste("Bisection halves the interval at every step, so 40 steps shrink it about a trillion times. It only needs",
          "f to change sign once, which is why it's the safe way to tune a bandwidth.")
  })

exercise("find-sigma", "find_sigma(d2, perp)",
  hints = c("Perplexity grows with sigma: a wider kernel spreads the probability over more neighbors.",
            "Search for the root of f(s) = perplexity(cond_probs(d2, s)) - perp with your bisect().",
            "A safe interval: from 1e-6 * sqrt(max(d2)) to 1e3 * sqrt(max(d2)), with a small tol, e.g. 1e-10 * sqrt(max(d2))."),
  function(find_sigma) {
    d2 <- c(1, 2, 4, 8, 16, 32)
    for (target in c(2, 4)) {
      s <- find_sigma(d2, target)
      expect(is.numeric(s) && length(s) == 1 && s > 0, "find_sigma() should return one positive number, sigma.")
      expect(abs(.ref_perplexity(.ref_cond_probs(d2, s)) - target) < 1e-4,
             sprintf("With your sigma (%.4f) the perplexity is %.4f, not %g.", s, .ref_perplexity(.ref_cond_probs(d2, s)), target))
    }
    r <- .real()
    D2 <- as.matrix(dist(r$X[1:60, ]))^2
    s <- find_sigma(D2[1, -1], 10)
    expect(abs(.ref_perplexity(.ref_cond_probs(D2[1, -1], s)) - 10) < 1e-4,
           "Right on the toy distances, but not on a row of WDBC's squared distances (perplexity 10).")
    paste("Every point gets its own sigma, tuned so that its neighbor distribution has the chosen perplexity:",
          "the same effective number of neighbors everywhere, whatever the local density.")
  })

exercise("debug-diagonal", "neighbor_matrix(D2, sigma)",
  hints = c("Look at the diagonal of D2: the distance from each point to itself is 0, so its weight is exp(0) = 1, the largest of the row.",
            "A point can't be its own neighbor: set the diagonal of the weight matrix to 0 BEFORE normalizing the rows.",
            "W <- exp(-D2 / (2 * sigma^2)); diag(W) <- 0; W / rowSums(W)"),
  function(neighbor_matrix) {
    D2 <- as.matrix(dist(toy_blobs()$X[1:6, ]))^2
    got <- neighbor_matrix(D2, 1.5)
    expect(is.matrix(got) && all(dim(got) == c(6, 6)), "Return an n x n matrix: row i holds p(j | i).")
    expect(all(abs(diag(got)) < 1e-12), "The diagonal must be 0: a point is not its own neighbor.")
    expect(all(abs(rowSums(got) - 1) < 1e-9),
           "Each row should add up to 1. Zero the diagonal before you divide by the row sums, not after.")
    expect(isTRUE(all.equal(got, .ref_neighbor_matrix(D2, 1.5), tolerance = 1e-9, check.attributes = FALSE)),
           "Close, but the values are off. Use exp(-D2 / (2 * sigma^2)); D2 already holds squared distances.")
    paste("Leaving the diagonal in gives every point weight exp(0) = 1 on itself, the largest of its row, so",
          "each point mostly 'picks itself' (89% for point 1 in the toy). The rows still add up to 1: only a check",
          "on the diagonal catches it.")
  })

exercise("joint-p", "joint_p(X, perp)",
  hints = c("D2 <- as.matrix(dist(X))^2. For each row i, find sigma_i on D2[i, -i] and fill Pc[i, -i] with cond_probs().",
            "Leave Pc[i, i] = 0. Then symmetrize: P <- (Pc + t(Pc)) / (2 * n).",
            "Check: P is symmetric, has a zero diagonal and sums to 1."),
  function(joint_p) {
    b <- toy_blobs()
    got <- joint_p(b$X, 10)
    want <- .ref_joint_p(b$X, 10)
    expect(is.matrix(got) && all(dim(got) == c(90, 90)), "joint_p() should return an n x n matrix (90 x 90 for toy_blobs()).")
    expect(abs(sum(got) - 1) < 1e-6, sprintf("P should sum to 1 over all pairs; yours sums to %.4f. Divide by 2n.", sum(got)))
    expect(isSymmetric(unname(got), tol = 1e-10), "P should be symmetric: average p(j|i) and p(i|j), (Pc + t(Pc)) / (2n).")
    expect(all(abs(diag(got)) < 1e-12), "The diagonal must stay 0.")
    expect(max(abs(got - want)) < 1e-6 * max(want) * 100,
           "The structure is right but the values are off. Is each row's sigma tuned to the perplexity on D2[i, -i]?")
    paste("P is a probability distribution over all n(n-1) ordered pairs. Averaging the two directions guarantees",
          "every point at least 1/(2n) of the total: even an outlier, whom nobody picks, stays attached to the map.")
  })

exercise("kl", "kl(P, Q)",
  hints = c("KL(P || Q) = sum of p * log(p / q), using the natural log.",
            "Skip the entries where p = 0 (0 * log 0 counts as 0): m <- P > 0.",
            "sum(P[m] * log(P[m] / Q[m])). It works the same for vectors and matrices."),
  function(kl) {
    expect(abs(kl(c(0.5, 0.5, 0), c(0.25, 0.25, 0.5)) - log(2)) < 1e-9,
           "kl(c(0.5, 0.5, 0), c(0.25, 0.25, 0.5)) should be log(2) = 0.693. Skip the p = 0 entry; use the natural log.")
    expect(abs(kl(c(0.2, 0.8), c(0.2, 0.8))) < 1e-12, "KL(P || P) should be 0.")
    expect(abs(kl(c(0.9, 0.1), c(0.5, 0.5)) - .ref_kl(c(0.9, 0.1), c(0.5, 0.5))) < 1e-9 &&
             abs(kl(c(0.5, 0.5), c(0.9, 0.1)) - .ref_kl(c(0.5, 0.5), c(0.9, 0.1))) < 1e-9,
           "Check the order: it's p * log(p / q), weighted by P (the first argument).")
    expect(identical(kl(c(0.5, 0.5), c(1, 0)), Inf), "If q = 0 where p > 0, KL is infinite: let R return Inf.")
    P <- matrix(c(0, 0.3, 0.2, 0.3, 0, 0, 0.2, 0, 0), 3)
    Q <- matrix(c(0, 0.25, 0.25, 0.25, 0, 0, 0.25, 0, 0), 3)
    expect(abs(kl(P, Q) - .ref_kl(P, Q)) < 1e-9, "It should work on matrices too (the zero diagonal is skipped).")
    sprintf(paste("KL(0.9, 0.1 || 0.5, 0.5) = %.3f but KL(0.5, 0.5 || 0.9, 0.1) = %.3f: KL is not a distance, it's",
                  "not symmetric. It measures the extra surprise of using Q when the truth is P."),
            .ref_kl(c(0.9, 0.1), c(0.5, 0.5)), .ref_kl(c(0.5, 0.5), c(0.9, 0.1)))
  })

exercise("q-matrix", "q_matrix(Y)",
  hints = c("Student-t (1 degree of freedom) weights: 1 / (1 + squared distance), for every pair of map points.",
            "Zero the diagonal, then divide by the sum over ALL pairs (not row by row).",
            "W <- 1 / (1 + as.matrix(dist(Y))^2); diag(W) <- 0; W / sum(W)"),
  function(q_matrix) {
    Y <- matrix(c(0, 1, 0, 0, 0, 2), 3)
    got <- q_matrix(Y)
    expect(is.matrix(got) && all(dim(got) == c(3, 3)), "Return an n x n matrix.")
    expect(all(abs(diag(got)) < 1e-12), "The diagonal must be 0.")
    if (all(abs(rowSums(got) - 1) < 1e-9)) {
      expect(FALSE, "Your rows each sum to 1. Q is normalized over ALL pairs at once: divide by sum(W), so the whole matrix sums to 1.")
    }
    expect(abs(sum(got) - 1) < 1e-9, "Q should sum to 1 over all pairs.")
    if (isTRUE(all.equal(got, {W <- exp(-as.matrix(dist(Y))^2); diag(W) <- 0; W / sum(W)}, check.attributes = FALSE))) {
      expect(FALSE, "That's a Gaussian kernel (the original SNE). t-SNE's map uses the heavy-tailed 1 / (1 + d^2).")
    }
    expect(isTRUE(all.equal(got, .ref_q(Y), tolerance = 1e-9, check.attributes = FALSE)),
           "Use 1 / (1 + d^2) with SQUARED distances: d^2 = 1, 4 and 5 for these three points.")
    paste("No sigma in the map: every point uses the same heavy-tailed kernel, so moderately dissimilar points",
          "can sit far apart at little cost. That's what leaves room between clusters.")
  })

exercise("tsne-grad", "tsne_grad(P, Y)",
  hints = c("dC/dy_i = 4 * sum over j of (p_ij - q_ij) * w_ij * (y_i - y_j), with w_ij = 1 / (1 + |y_i - y_j|^2) and w_ii = 0.",
            "Vectorized: M <- (P - Q) * W (element by element); then row i of the gradient is sum_j M_ij * (y_i - y_j).",
            "sum_j M_ij (y_i - y_j) = rowSums(M)_i * y_i - (M %*% Y)_i, so: 4 * (diag(rowSums(M)) - M) %*% Y."),
  function(tsne_grad) {
    set.seed(11)
    X <- matrix(rnorm(40), 10)
    P <- .ref_joint_p(X, 3)
    Y <- matrix(rnorm(20), 10)
    got <- tsne_grad(P, Y)
    want <- .num_grad(P, Y)
    expect(is.matrix(got) && all(dim(got) == dim(Y)), "Return a matrix the shape of Y: one gradient row per map point.")
    if (isTRUE(all.equal(unname(got), -unname(want), tolerance = 1e-5))) {
      expect(FALSE, "Your gradient has the wrong sign: return dC/dY, not the step. The update subtracts it.")
    }
    if (isTRUE(all.equal(unname(got) * 4, unname(want), tolerance = 1e-5))) {
      expect(FALSE, "Off by a factor of 4: the t-SNE gradient is 4 * sum_j (p_ij - q_ij) w_ij (y_i - y_j).")
    }
    expect(isTRUE(all.equal(unname(got), unname(want), tolerance = 1e-5)),
           "Your gradient doesn't match a numerical derivative of kl(P, q_matrix(Y)). Did you weight by w_ij = 1 / (1 + d^2)?")
    paste("Each pair acts as a spring: when p_ij > q_ij (neighbors placed too far apart) it pulls y_i toward y_j;",
          "when p_ij < q_ij it pushes them apart. Comparing with a numerical derivative is how to test any gradient.")
  })

exercise("knn-ratio", "knn_ratio(X, k = 30)", challenge = TRUE,
  hints = c("FNN::get.knn(X, k)$nn.dist gives, for each row, the distances to its k nearest neighbors, sorted.",
            "Divide the k-th column by the first, then take the median over points.",
            "Theory: if the number of points within radius r grows like r^d, the ratio is about k^(1/d)."),
  function(knn_ratio) {
    set.seed(5)
    Z2 <- matrix(rnorm(2000 * 2), ncol = 2)
    Z10 <- matrix(rnorm(2000 * 10), ncol = 10)
    g2 <- knn_ratio(Z2); g10 <- knn_ratio(Z10)
    expect(is.numeric(g2) && length(g2) == 1, "knn_ratio() should return one number: the median ratio.")
    expect(abs(g2 - .ref_knn_ratio(Z2)) < 1e-9 && abs(g10 - .ref_knn_ratio(Z10)) < 1e-9,
           sprintf("Expected %.2f (2-D) and %.2f (10-D): the median of (distance to the k-th neighbor) / (distance to the 1st).",
                   .ref_knn_ratio(Z2), .ref_knn_ratio(Z10)))
    expect(abs(knn_ratio(Z2, k = 10) - .ref_knn_ratio(Z2, 10)) < 1e-9, "Use the `k` argument.")
    sprintf(paste("In 2-D the 30th neighbor is %.1f times farther than the 1st; in 10-D only %.1f times (about",
                  "30^(1/d)). In high dimension all neighbors sit at nearly the same distance, which a plane can't",
                  "reproduce: the crowding problem."), g2, g10)
  })

exercise("umap-weights", "umap_weights(d, k = length(d))", challenge = TRUE,
  hints = c("rho is the distance to the nearest neighbor, d[1]. The weights are exp(-(d - rho) / sigma).",
            "Choose sigma so that the weights add up to log2(k): find the root of f(s) = sum(exp(-(d - rho) / s)) - log2(k) with your bisect().",
            "Search on an interval like [1e-8, 1e3 * max(d - rho) + 1]; the nearest neighbor always gets weight 1."),
  function(umap_weights) {
    d <- c(1, 1.5, 2, 4)
    got <- umap_weights(d)
    expect(is.numeric(got) && length(got) == 4, "Return one weight per neighbor.")
    expect(abs(got[1] - 1) < 1e-9, "The nearest neighbor should get weight exactly 1: subtract rho = d[1] from every distance.")
    expect(abs(sum(got) - log2(4)) < 1e-6, sprintf("The weights should add up to log2(k) = 2; yours add up to %.4f.", sum(got)))
    expect(isTRUE(all.equal(got, .ref_umap_weights(d), tolerance = 1e-6)), "Use exp(-(d - rho) / sigma): distances, not squared.")
    d2 <- c(3, 3.1, 3.3, 3.6, 4, 5, 7, 10)
    expect(isTRUE(all.equal(umap_weights(d2), .ref_umap_weights(d2), tolerance = 1e-6)),
           "Right on the first example, wrong on a longer one (k = 8, so the target is log2(8) = 3).")
    paste("UMAP's local radius: subtracting rho makes every point fully connected to its nearest neighbor, however",
          "isolated, and sigma plays the role of t-SNE's perplexity calibration, with log2(k) as the target.")
  })

exercise("fuzzy-union", "fuzzy_union(W)",
  hints = c("W[i, j] is i's weight for j; t(W)[i, j] is j's weight for i.",
            "Probabilistic OR, element by element: a + b - a * b.",
            "W + t(W) - W * t(W)"),
  function(fuzzy_union) {
    W <- matrix(c(0, 1, 0.5, 0, 0, 0.2, 0.5, 0.3, 0), 3, byrow = TRUE)
    got <- fuzzy_union(W)
    expect(is.matrix(got) && all(dim(got) == c(3, 3)), "Return a matrix the shape of W.")
    expect(isSymmetric(unname(got)), "The result should be symmetric: the union doesn't depend on who looked at whom.")
    if (isTRUE(all.equal(got, (W + t(W)) / 2))) expect(FALSE, "That's t-SNE's average. UMAP uses the fuzzy union a + b - ab.")
    if (isTRUE(all.equal(got, W * t(W)))) expect(FALSE, "That's an intersection (AND). UMAP uses the union (OR): a + b - ab.")
    expect(isTRUE(all.equal(got, .ref_fuzzy_union(W))), "Use a + b - a * b, element by element, with a = W and b = t(W).")
    paste("A one-way edge of weight 1 survives the union whole: if i is sure j is its neighbor, they are",
          "neighbors, even if j never looked back. Averaging would halve it.")
  })

exercise("min-dist-curve", "fit_ab(min_dist, spread = 1)", challenge = TRUE,
  hints = c("Target curve on a grid d <- seq(0, 3 * spread, length.out = 300): 1 where d < min_dist, exp(-(d - min_dist) / spread) beyond.",
            "Model: 1 / (1 + a * d^(2 * b)). Minimize the sum of squared differences over (a, b).",
            "optim(c(1, 1), function(par) sum((1 / (1 + par[1] * d^(2 * par[2])) - target)^2))$par, named c(a = ..., b = ...)."),
  function(fit_ab) {
    for (md in c(0.01, 0.1, 0.5)) {
      got <- fit_ab(md)
      expect(is.numeric(got) && length(got) == 2 && all(c("a", "b") %in% names(got)), "Return a named vector c(a = ..., b = ...).")
      want <- uwot:::find_ab_params(spread = 1, min_dist = md)
      expect(abs(got[["a"]] - want[["a"]]) < 0.05 * want[["a"]] + 0.02 && abs(got[["b"]] - want[["b"]]) < 0.05 * want[["b"]] + 0.02,
             sprintf("For min_dist = %g, uwot uses a = %.3f, b = %.3f; you got a = %.3f, b = %.3f. Fit on d from 0 to 3 * spread.",
                     md, want[["a"]], want[["b"]], got[["a"]], got[["b"]]))
    }
    paste("min_dist only reshapes the map's similarity curve: with a larger min_dist, close map points already count",
          "as 'fully similar', so nothing pulls them tighter and clusters spread out. a = b = 1 is t-SNE's kernel.")
  })

exercise("sigma-by-diagnosis", "sigma_wdbc, sigma_by_diag",
  hints = c("D2 <- as.matrix(dist(X))^2 on the standardized features (X is already scaled in the setup).",
            "For each patient i: find_sigma(D2[i, -i], 30). vapply(seq_len(nrow(D2)), function(i) ..., numeric(1)).",
            "sigma_by_diag <- tapply(sigma_wdbc, wdbc$diagnosis, median)"),
  function(sigma_wdbc, sigma_by_diag) {
    r <- .real()
    expect(is.numeric(sigma_wdbc) && length(sigma_wdbc) == nrow(r$X), "`sigma_wdbc` should hold one sigma per patient (569).")
    if (max(abs(sigma_wdbc - r$sigma)) > 1e-3) {
      expect(FALSE, paste("Your sigmas are off. Use the standardized 10 features (X), squared distances, row i without",
                          "itself (D2[i, -i]) and perplexity 30."))
    }
    expect(is.numeric(sigma_by_diag) && all(c("B", "M") %in% names(sigma_by_diag)),
           "`sigma_by_diag` should be a named vector with the median sigma for B and for M.")
    expect(max(abs(sigma_by_diag[c("B", "M")] - r$by_diag[c("B", "M")])) < 1e-3, "Use the MEDIAN sigma within each diagnosis.")
    sprintf(paste("Median sigma: %.2f for benign, %.2f for malignant. To find 30 effective neighbors a malignant patient",
                  "has to look about %.0f%% further: malignant nuclei are more varied, so their patients are spread more thinly."),
            r$by_diag["B"], r$by_diag["M"], 100 * (r$by_diag["M"] / r$by_diag["B"] - 1))
  })

exercise("wdbc-tiny-tsne", "Y_wdbc", challenge = TRUE,
  hints = c("P_wdbc <- joint_p(X, 30) for the 569 standardized patients (takes a few seconds).",
            "Y_wdbc <- tiny_tsne(P_wdbc, n_iter = 500): the function from the demo of section 4.",
            "If the KL is still high, run more iterations, or check that early exaggeration ends."),
  function(Y_wdbc) {
    r <- .real()
    expect(is.matrix(Y_wdbc) && all(dim(Y_wdbc) == c(nrow(r$X), 2)), "`Y_wdbc` should be a 569 x 2 matrix: one map point per patient.")
    expect(all(is.finite(Y_wdbc)), "Your map has NaN or infinite coordinates: the step size (eta) is probably too large.")
    k <- .ref_kl(r$P, .ref_q(Y_wdbc))
    expect(k < r$kl_pca, sprintf(paste("KL(P || Q) of your map is %.3f, no better than the 2-D PCA scores (%.3f). Run",
                                       "the optimizer on P from joint_p(X, 30), for at least 500 iterations."), k, r$kl_pca))
    sprintf(paste("Your map's KL is %.2f, against %.2f for the PCA plane: t-SNE wins at its own game, keeping",
                  "neighborhoods. Notebook 04 measures what it gives up for it."), k, r$kl_pca)
  })

# ⚠️ SPOILERS — reference solutions for Module II · 03. Run by verify.py; every check must pass.
Sys.setenv(SELFGRADE_NO_LOG = "1")
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
selfgrade::start("m02/embed_scratch")

wdbc <- load_wdbc()
X <- wdbc |> select(-id, -diagnosis) |> as.matrix() |> scale()

cond_probs <- function(d2, sigma) {
  e <- exp(-(d2 - min(d2)) / (2 * sigma^2))
  e / sum(e)
}

perplexity <- function(p) {
  p <- p[p > 0]
  2^(-sum(p * log2(p)))
}

bisect <- function(f, lo, hi, tol = 1e-8) {
  flo <- f(lo)
  if (sign(flo) == sign(f(hi))) stop("f(lo) and f(hi) must have opposite signs")
  while (hi - lo > tol) {
    mid <- (lo + hi) / 2
    if (sign(f(mid)) == sign(flo)) lo <- mid else hi <- mid
  }
  (lo + hi) / 2
}

find_sigma <- function(d2, perp) {
  s <- sqrt(max(d2))
  bisect(function(sigma) perplexity(cond_probs(d2, sigma)) - perp, 1e-6 * s, 1e3 * s, tol = 1e-10 * s)
}

neighbor_matrix <- function(D2, sigma) {
  W <- exp(-D2 / (2 * sigma^2))
  diag(W) <- 0
  W / rowSums(W)
}

joint_p <- function(X, perp) {
  D2 <- as.matrix(dist(X))^2
  n <- nrow(D2)
  Pc <- matrix(0, n, n)
  for (i in seq_len(n)) Pc[i, -i] <- cond_probs(D2[i, -i], find_sigma(D2[i, -i], perp))
  (Pc + t(Pc)) / (2 * n)
}

kl <- function(P, Q) {
  m <- P > 0
  sum(P[m] * log(P[m] / Q[m]))
}

q_matrix <- function(Y) {
  W <- 1 / (1 + as.matrix(dist(Y))^2)
  diag(W) <- 0
  W / sum(W)
}

tsne_grad <- function(P, Y) {
  W <- 1 / (1 + as.matrix(dist(Y))^2)
  diag(W) <- 0
  M <- (P - W / sum(W)) * W
  4 * (diag(rowSums(M)) - M) %*% Y
}

# The optimizer from the notebook's demo (section 4).
tiny_tsne <- function(P, n_iter = 500, eta = 100, exaggeration = 12, exaggerate_for = 100, seed = 1) {
  set.seed(seed)
  Y <- matrix(rnorm(2 * nrow(P), sd = 1e-4), ncol = 2)
  V <- 0 * Y
  for (it in seq_len(n_iter)) {
    early <- it <= exaggerate_for
    G <- tsne_grad(if (early) exaggeration * P else P, Y)
    V <- (if (early) 0.5 else 0.8) * V - eta * G
    Y <- Y + V
  }
  Y
}

knn_ratio <- function(X, k = 30) {
  d <- FNN::get.knn(as.matrix(X), k)$nn.dist
  median(d[, k] / d[, 1])
}

umap_weights <- function(d, k = length(d)) {
  rho <- d[1]
  sigma <- bisect(function(s) sum(exp(-(d - rho) / s)) - log2(k), 1e-8, 1e3 * max(d - rho) + 1, tol = 1e-12)
  exp(-(d - rho) / sigma)
}

fuzzy_union <- function(W) W + t(W) - W * t(W)

fit_ab <- function(min_dist, spread = 1) {
  d <- seq(0, 3 * spread, length.out = 300)
  target <- ifelse(d < min_dist, 1, exp(-(d - min_dist) / spread))
  par <- optim(c(1, 1), function(p) sum((1 / (1 + p[1] * d^(2 * p[2])) - target)^2))$par
  c(a = par[1], b = par[2])
}

D2 <- as.matrix(dist(X))^2
sigma_wdbc <- vapply(seq_len(nrow(D2)), function(i) find_sigma(D2[i, -i], 30), numeric(1))
sigma_by_diag <- tapply(sigma_wdbc, wdbc$diagnosis, median)

Y_wdbc <- tiny_tsne(joint_p(X, 30), n_iter = 500)

verify_reference(list(
  "cond-probs" = check("cond-probs", cond_probs),
  "perplexity" = check("perplexity", perplexity),
  "bisect" = check("bisect", bisect),
  "find-sigma" = check("find-sigma", find_sigma),
  "debug-diagonal" = check("debug-diagonal", neighbor_matrix),
  "joint-p" = check("joint-p", joint_p),
  "kl" = check("kl", kl),
  "q-matrix" = check("q-matrix", q_matrix),
  "tsne-grad" = check("tsne-grad", tsne_grad),
  "knn-ratio" = check("knn-ratio", knn_ratio),
  "umap-weights" = check("umap-weights", umap_weights),
  "fuzzy-union" = check("fuzzy-union", fuzzy_union),
  "min-dist-curve" = check("min-dist-curve", fit_ab),
  "sigma-by-diagnosis" = check("sigma-by-diagnosis", sigma_wdbc, sigma_by_diag),
  "wdbc-tiny-tsne" = check("wdbc-tiny-tsne", Y_wdbc)
))

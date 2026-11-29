# ⚠️ SPOILERS — reference solutions for Module II · 01. Run by verify.py; every check must pass.
Sys.setenv(SELFGRADE_NO_LOG = "1")
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
selfgrade::start("m02/pca_scratch")

wdbc <- load_wdbc()
X <- wdbc |> select(-id, -diagnosis) |> as.matrix()

R <- cor(X)
det_r <- det(R)
n_strong <- sum(abs(R[upper.tri(R)]) > 0.8)

bartlett_sphericity <- function(X) {
  X <- as.matrix(X)
  n <- nrow(X)
  p <- ncol(X)
  statistic <- -(n - 1 - (2 * p + 5) / 6) * log(det(cor(X)))
  df <- p * (p - 1) / 2
  list(statistic = statistic, df = df, p_value = pchisq(statistic, df, lower.tail = FALSE))
}

kmo <- function(X) {
  R <- cor(as.matrix(X))
  P <- solve(R)
  Q <- -P / sqrt(outer(diag(P), diag(P)))
  off <- row(R) != col(R)
  sum(R[off]^2) / (sum(R[off]^2) + sum(Q[off]^2))
}

pca_eigen <- function(X, scale = TRUE) {
  X <- as.matrix(X)
  S <- if (scale) cor(X) else cov(X)
  e <- eigen(S, symmetric = TRUE)
  list(values = e$values, vectors = e$vectors, center = colMeans(X),
       scale = if (scale) apply(X, 2, sd) else FALSE)
}

pca <- pca_eigen(X)
total_var <- sum(apply(scale(X), 2, var))
sum_eigen <- sum(pca$values)

scores_fixed <- scale(X) %*% pca$vectors

pc_scores <- function(X, pca, q = ncol(as.matrix(X))) {
  Xs <- sweep(as.matrix(X), 2, pca$center)
  if (!isFALSE(pca$scale)) Xs <- sweep(Xs, 2, pca$scale, "/")
  Z <- Xs %*% pca$vectors[, 1:q, drop = FALSE]
  colnames(Z) <- paste0("PC", 1:q)
  Z
}

loading_correlations <- function(pca) sweep(pca$vectors, 2, sqrt(pca$values), "*")

reconstruct <- function(X, pca, q) {
  A <- pca$vectors[, 1:q, drop = FALSE]
  approx <- pc_scores(X, pca, q) %*% t(A)
  if (!isFALSE(pca$scale)) approx <- sweep(approx, 2, pca$scale, "*")
  sweep(approx, 2, pca$center, "+")
}

power_iteration <- function(S, iters = 1000, tol = 1e-12) {
  v <- rep(1, nrow(S)) / sqrt(nrow(S))
  for (i in seq_len(iters)) {
    w <- as.numeric(S %*% v)
    w <- w / sqrt(sum(w^2))
    done <- sum((w - v)^2) < tol
    v <- w
    if (done) break
  }
  list(value = as.numeric(t(v) %*% S %*% v), vector = v)
}

wdbc_values <- pca$values
share_2 <- sum(wdbc_values[1:2]) / sum(wdbc_values)

verify_reference(list(
  "det-r" = check("det-r", det_r, n_strong),
  "bartlett" = check("bartlett", bartlett_sphericity),
  "kmo" = check("kmo", kmo),
  "pca-eigen" = check("pca-eigen", pca_eigen),
  "trace-check" = check("trace-check", total_var, sum_eigen),
  "debug-scores" = check("debug-scores", scores_fixed),
  "scores" = check("scores", pc_scores),
  "loading-corr" = check("loading-corr", loading_correlations),
  "reconstruction" = check("reconstruction", reconstruct),
  "power-iteration" = check("power-iteration", power_iteration),
  "wdbc-eigen" = check("wdbc-eigen", wdbc_values, share_2)
))

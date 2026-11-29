# Grading for Module II · 01 — Principal components from scratch.
#
# ⚠️ SPOILERS: the reference computations used for grading live in this file.
# Try the exercises first; read this afterwards if you want to compare approaches.

session("m02/01", "Principal components from scratch", packages = c("dplyr", "ggplot2", "psych"))

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

# ===========================================================================
# Toy data: small enough to verify every answer by hand
# ===========================================================================

# Eight cells: area is about pi * radius^2, texture is unrelated to both.
toy_cells <- function() {
  tibble::tibble(
    radius  = c(10, 12, 11, 15, 14, 18, 13, 16),
    texture = c(20, 18, 22, 19, 25, 21, 17, 23),
    area    = c(310, 450, 380, 700, 610, 1010, 530, 800)
  )
}

# ===========================================================================
# Reference implementations (used for grading)
# ===========================================================================

.features <- function(df) as.matrix(df[, vapply(df, is.numeric, logical(1))])

.ref_bartlett <- function(X) {
  X <- as.matrix(X); n <- nrow(X); p <- ncol(X)
  stat <- -(n - 1 - (2 * p + 5) / 6) * log(det(cor(X)))
  df <- p * (p - 1) / 2
  list(statistic = stat, df = df, p_value = stats::pchisq(stat, df, lower.tail = FALSE))
}

.ref_kmo <- function(X) {
  R <- cor(as.matrix(X)); P <- solve(R)
  Q <- -P / sqrt(outer(diag(P), diag(P)))
  off <- row(R) != col(R)
  sum(R[off]^2) / (sum(R[off]^2) + sum(Q[off]^2))
}

.ref_pca <- function(X, scale = TRUE) {
  X <- as.matrix(X)
  S <- if (scale) cor(X) else cov(X)
  e <- eigen(S, symmetric = TRUE)
  list(values = e$values, vectors = e$vectors, center = colMeans(X),
       scale = if (scale) apply(X, 2, sd) else FALSE)
}

.standardize <- function(X, pca) {
  X <- as.matrix(X)
  Xc <- sweep(X, 2, pca$center)
  if (isFALSE(pca$scale) || is.null(pca$scale)) Xc else sweep(Xc, 2, pca$scale, "/")
}

.ref_scores <- function(X, pca, q = ncol(as.matrix(X))) {
  Z <- .standardize(X, pca) %*% pca$vectors[, 1:q, drop = FALSE]
  colnames(Z) <- paste0("PC", 1:q)
  Z
}

.ref_loading_corr <- function(pca) sweep(pca$vectors, 2, sqrt(pca$values), "*")

.ref_reconstruct <- function(X, pca, q) {
  A <- pca$vectors[, 1:q, drop = FALSE]
  Xs <- .standardize(X, pca) %*% A %*% t(A)
  if (!(isFALSE(pca$scale) || is.null(pca$scale))) Xs <- sweep(Xs, 2, pca$scale, "*")
  sweep(Xs, 2, pca$center, "+")
}

.cache <- new.env()
.real <- function() {
  if (is.null(.cache$r)) {
    w <- load_wdbc()
    X <- .features(w)
    R <- cor(X)
    pca <- .ref_pca(X)
    .cache$r <- list(X = X, det = det(R), n_strong = sum(abs(R[upper.tri(R)]) > 0.8),
                     bartlett = .ref_bartlett(X), kmo = .ref_kmo(X), pca = pca,
                     raw = .ref_pca(X, scale = FALSE))
  }
  .cache$r
}

# Same column up to sign? (eigenvectors are defined up to a factor of -1)
.same_dir <- function(a, b, tol = 1e-6) abs(abs(sum(a * b)) / sqrt(sum(a^2) * sum(b^2)) - 1) < tol

.is_num_matrix <- function(x) is.matrix(x) && is.numeric(x)

# ===========================================================================
# Predictions
# ===========================================================================

prediction("det-identity", 1,
  paste("With no correlation at all, R is the identity matrix, and det(I) = 1. The determinant is the product",
        "of the eigenvalues; strong correlations push some eigenvalues toward 0, so det(R) near 0 means",
        "'some directions carry almost no information', which is exactly what PCA exploits."))

prediction("max-variance", 45,
  paste("For two standardized variables with correlation r > 0, the variance along a unit vector (cos t, sin t)",
        "is 1 + 2 r cos t sin t = 1 + r sin 2t, largest at t = 45°: the direction (1, 1)/sqrt(2), with variance",
        "1 + r = 1.6. The answer doesn't depend on r's size, only on its sign; with r < 0 it would be -45°."),
  compare = function(got, want) is.numeric(got) && length(got) == 1 && (abs(got - 45) < 0.5 || abs(got + 135) < 0.5))

prediction("inches-dominate", "area_mean",
  paste("Unscaled PCA maximizes raw variance, and area_mean's variance (about 124,000 square units) dwarfs",
        "everything else (radius about 12, smoothness 0.0002). PC1 is essentially area alone and explains",
        "99.97% of the 'total variance': a statement about units, not about the cells. Same story as feet vs",
        "inches, where changing units multiplies a variance by 144."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) %in% c("area_mean", "area"))

prediction("distance-kept", "smaller",
  paste("Keeping all 10 components only rotates the axes, and rotations preserve distances (A is orthogonal):",
        "7.08 in both spaces. Dropping components projects the points onto a plane, which can only shrink",
        "distances (6.72 here). The more variance the dropped components carry, the bigger the shrinkage."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) == want)

# ===========================================================================
# Exercises
# ===========================================================================

exercise("det-r", "det_r, n_strong",
  hints = c("cor() of the 10 numeric columns gives R; det() its determinant.",
            "Each pair appears twice in R (and the diagonal is all 1s): use R[upper.tri(R)].",
            "n_strong <- sum(abs(R[upper.tri(R)]) > 0.8)"),
  function(det_r, n_strong) {
    r <- .real()
    expect(is.numeric(det_r) && length(det_r) == 1, "`det_r` should be one number.")
    expect(abs(det_r - r$det) < 1e-6 * max(1e-12, r$det) + 1e-14,
           "`det_r` is off. Use the correlation matrix of the 10 features (not the covariance matrix, and not the id).")
    expect(is.numeric(n_strong) && length(n_strong) == 1, "`n_strong` should be one count.")
    expect(n_strong != 2 * r$n_strong, "You counted every pair twice: R is symmetric. Use the upper triangle only.")
    expect(n_strong == r$n_strong, "`n_strong` is off: count pairs (upper triangle, no diagonal) with |r| > 0.8.")
    sprintf(paste("det(R) = %.1e: the 10 features are nearly linearly dependent. %d of the 45 pairs have |r| > 0.8:",
                  "within the size measures (radius, perimeter, area), within the shape measures (compactness,",
                  "concavity, concave points), and between the two through concave points."), r$det, r$n_strong)
  })

exercise("bartlett", "bartlett_sphericity(X)", challenge = TRUE,
  hints = c("The statistic is -(n - 1 - (2p + 5)/6) * log(det(R)), with n rows and p columns.",
            "Under the null hypothesis (R = I) it follows a chi-squared distribution with p(p - 1)/2 degrees of freedom.",
            "p_value <- pchisq(statistic, df, lower.tail = FALSE); return list(statistic = ..., df = ..., p_value = ...)."),
  function(bartlett_sphericity) {
    toy <- toy_cells()
    got <- bartlett_sphericity(toy)
    want <- .ref_bartlett(toy)
    expect(is.list(got) && all(c("statistic", "df", "p_value") %in% names(got)),
           "Return a list with elements statistic, df and p_value.")
    expect(isTRUE(all.equal(as.numeric(got$df), want$df)),
           sprintf("df should be p(p - 1)/2 = %g for p = 3: the number of distinct correlations.", want$df))
    expect(isTRUE(all.equal(as.numeric(got$statistic), want$statistic, tolerance = 1e-8)),
           sprintf(paste("The statistic should be %.4f on the toy data. Check the factor (n - 1 - (2p + 5)/6)",
                         "and that you take log(det(R)) of the CORRELATION matrix."), want$statistic))
    expect(isTRUE(all.equal(as.numeric(got$p_value), want$p_value, tolerance = 1e-8)),
           "p_value: the upper tail, pchisq(statistic, df, lower.tail = FALSE).")
    rg <- bartlett_sphericity(.real()$X)
    expect(isTRUE(all.equal(as.numeric(rg$statistic), .real()$bartlett$statistic, tolerance = 1e-8)),
           "Right on the toy data, but not on WDBC.")
    sprintf(paste("WDBC: chi-squared = %s on %d df, p-value ~ 0 (psych::cortest.bartlett agrees). With n = 569,",
                  "Bartlett rejects almost anything: it says 'not the identity', not 'strong enough for PCA'."),
            format(round(.real()$bartlett$statistic), big.mark = ","), .real()$bartlett$df)
  })

exercise("kmo", "kmo(X)", challenge = TRUE,
  hints = c("Partial correlations come from the inverse of R: with P = solve(R), q_ij = -p_ij / sqrt(p_ii * p_jj).",
            "KMO = sum of r_ij^2 / (sum of r_ij^2 + sum of q_ij^2), both sums over i != j.",
            "outer(diag(P), diag(P)) gives all products p_ii * p_jj; row(R) != col(R) selects the off-diagonal."),
  function(kmo) {
    toy <- toy_cells()
    got <- kmo(toy)
    expect(is.numeric(got) && length(got) == 1, "kmo() should return one number (the overall KMO).")
    expect(got > 0 && got <= 1, sprintf("KMO is a ratio between 0 and 1, got %.4f. Did you include the diagonal?", got))
    expect(abs(got - .ref_kmo(toy)) < 1e-8,
           sprintf(paste("kmo(toy_cells()) should be %.4f. Partial correlations: q_ij = -p_ij / sqrt(p_ii p_jj),",
                         "with P = solve(cor(X)); sum over i != j only."), .ref_kmo(toy)))
    expect(abs(kmo(.real()$X) - .real()$kmo) < 1e-8, "Right on the toy data, but not on WDBC.")
    sprintf(paste("KMO = %.3f on WDBC ('middling', just below 'meritorious' at 0.8, on Kaiser's scale; psych::KMO agrees).",
                  "It compares correlations with partial correlations: high when what two variables share is",
                  "shared with the others too, which is what a few components can capture."), .real()$kmo)
  })

exercise("pca-eigen", "pca_eigen(X, scale = TRUE)",
  hints = c("S <- if (scale) cor(X) else cov(X); then e <- eigen(S, symmetric = TRUE).",
            "eigen() on a symmetric matrix already sorts the values in decreasing order, with unit-length vectors as columns.",
            "Return list(values = e$values, vectors = e$vectors, center = colMeans(X), scale = if (scale) apply(X, 2, sd) else FALSE)."),
  function(pca_eigen) {
    toy <- toy_cells()
    for (sc in c(TRUE, FALSE)) {
      got <- pca_eigen(toy, scale = sc)
      want <- .ref_pca(toy, scale = sc)
      lbl <- if (sc) "scale = TRUE" else "scale = FALSE"
      expect(is.list(got) && all(c("values", "vectors", "center", "scale") %in% names(got)),
             "Return a list with values, vectors, center and scale.")
      expect(length(got$values) == 3 && all(diff(got$values) <= 1e-12),
             "values should be the 3 eigenvalues in decreasing order.")
      expect(isTRUE(all.equal(as.numeric(got$values), want$values, tolerance = 1e-8)),
             sprintf("With %s the eigenvalues are off. %s", lbl,
                     if (sc) "Use the correlation matrix." else "Use the covariance matrix."))
      expect(.is_num_matrix(got$vectors) && all(dim(got$vectors) == c(3, 3)), "vectors should be a 3 x 3 matrix.")
      expect(max(abs(crossprod(got$vectors) - diag(3))) < 1e-8,
             "The columns of vectors should be orthonormal: crossprod(vectors) should be the identity.")
      expect(all(vapply(1:3, function(j) .same_dir(got$vectors[, j], want$vectors[, j]), logical(1))),
             "Column j of vectors should be the eigenvector of eigenvalue j (columns, not rows: eigen()$vectors).")
      expect(isTRUE(all.equal(as.numeric(got$center), unname(want$center))), "center should be the column means.")
    }
    got <- pca_eigen(toy, scale = TRUE)
    expect(isTRUE(all.equal(as.numeric(got$scale), unname(apply(as.matrix(toy), 2, sd)))),
           "With scale = TRUE, scale should be the column standard deviations (sd(), with n - 1).")
    r <- pca_eigen(.real()$X)
    expect(isTRUE(all.equal(as.numeric(r$values), .real()$pca$values, tolerance = 1e-8)), "Right on toy, not on WDBC.")
    paste("PCA is an eigendecomposition: the eigenvectors of R are the directions, the eigenvalues the variance",
          "along each. prcomp() gets the same through the singular value decomposition, which is numerically safer.")
  })

exercise("trace-check", "total_var, sum_eigen",
  hints = c("scale() standardizes every column; var() of each column of the result is 1.",
            "sum(apply(scale(X), 2, var)) is the total variance; sum(your_pca$values) is the sum of eigenvalues.",
            "Both should be p = 10 for standardized data: trace(R) = sum of the eigenvalues."),
  function(total_var, sum_eigen) {
    expect(is.numeric(total_var) && length(total_var) == 1, "`total_var` should be one number.")
    expect(abs(total_var - 10) < 1e-8,
           sprintf("total_var = %.4g: the 10 standardized variables have variance 1 each. Did you standardize (scale())?", total_var))
    expect(is.numeric(sum_eigen) && length(sum_eigen) == 1 && abs(sum_eigen - 10) < 1e-8,
           "sum_eigen should be the sum of the eigenvalues of R, which is also 10.")
    paste("trace(R) = sum of eigenvalues: PCA redistributes the total variance among new axes without creating or",
          "losing any. 'PC1 explains 54.8%' means 5.48 of these 10 units.")
  })

exercise("debug-scores", "scores_fixed",
  hints = c("The eigenvectors were computed from the CORRELATION matrix, i.e. for standardized data.",
            "Scores must be computed from the same data the eigenvectors describe: center and scale X first.",
            "scores_fixed <- scale(X) %*% e$vectors"),
  function(scores_fixed) {
    r <- .real()
    expect(.is_num_matrix(scores_fixed) && all(dim(scores_fixed) == c(569, 10)),
           "`scores_fixed` should be a 569 x 10 numeric matrix (one row per patient, one column per component).")
    v <- apply(scores_fixed, 2, var)
    expect(max(abs(v - r$pca$values)) < 1e-6,
           sprintf(paste("The scores' variances should equal the eigenvalues (5.48, 2.52, ...), got %.4g, %.4g, ...",
                         "Standardize X before multiplying by the eigenvectors."), v[1], v[2]))
    C <- cor(scores_fixed)
    expect(max(abs(C[upper.tri(C)])) < 1e-6, "The scores should be uncorrelated with each other.")
    "Scores live in the space the eigenvectors were computed for: same centering, same scaling."
  })

exercise("scores", "pc_scores(X, pca, q)",
  hints = c("Standardize with the pca's own center and scale, NOT with scale(X): sweep(X, 2, pca$center) and sweep(..., 2, pca$scale, \"/\").",
            "Then multiply by the first q eigenvectors: Xs %*% pca$vectors[, 1:q, drop = FALSE].",
            "Name the columns PC1, PC2, ...: colnames(Z) <- paste0(\"PC\", 1:q). If pca$scale is FALSE, only center."),
  function(pc_scores) {
    toy <- toy_cells()
    pca <- .ref_pca(toy)
    got <- pc_scores(toy, pca, 2)
    expect(.is_num_matrix(got) && all(dim(got) == c(8, 2)), "pc_scores(toy, pca, 2) should be an 8 x 2 numeric matrix.")
    expect(identical(colnames(got), c("PC1", "PC2")), "Name the columns PC1, PC2, ...")
    want <- .ref_scores(toy, pca, 2)
    expect(max(abs(got - want)) < 1e-8, "Wrong scores: standardize with pca$center and pca$scale, then multiply by pca$vectors[, 1:q].")
    two <- pc_scores(toy[1:2, ], pca, 2)
    expect(max(abs(two - want[1:2, ])) < 1e-8,
           paste("Scoring two NEW rows gives different results than scoring them with everyone. Use pca$center and",
                 "pca$scale, not scale(X): new data must be standardized with the training data's parameters (Notebook m01/07)."))
    raw <- .ref_pca(toy, scale = FALSE)
    expect(max(abs(pc_scores(toy, raw, 3) - .ref_scores(toy, raw, 3))) < 1e-8,
           "With an unscaled PCA (pca$scale is FALSE), only center the data.")
    paste("Scores are coordinates in the new axes. Standardizing with the stored center and scale is what lets",
          "the same PCA score new patients: it's the fit/transform split of m01/07.")
  })

exercise("loading-corr", "loading_correlations(pca)",
  hints = c("cor(X_j, Z_i) = sqrt(lambda_i) * a_ij for a correlation-matrix PCA.",
            "Multiply column i of pca$vectors by sqrt(pca$values[i]).",
            "sweep(pca$vectors, 2, sqrt(pca$values), \"*\")"),
  function(loading_correlations) {
    toy <- toy_cells()
    pca <- .ref_pca(toy)
    got <- loading_correlations(pca)
    expect(.is_num_matrix(got) && all(dim(got) == c(3, 3)), "Return a p x p matrix (variables in rows, components in columns).")
    want <- cor(as.matrix(toy), .ref_scores(toy, pca))
    expect(max(abs(got - unname(want))) < 1e-8,
           paste("Column i should be multiplied by sqrt(lambda_i), not lambda_i, and not row-wise. Check:",
                 "it must equal cor(X, scores)."))
    L <- .ref_loading_corr(.real()$pca)
    paste0("Loadings as correlations are on a scale you can read: on WDBC, PC1 correlates ",
           sprintf("%.2f with concave points and %.2f with perimeter", abs(L[8, 1]), abs(L[3, 1])),
           ", but only ", sprintf("%.2f", abs(L[10, 1])), " with fractal dimension. Each row's squares sum to 1.")
  })

exercise("reconstruction", "reconstruct(X, pca, q)", challenge = TRUE,
  hints = c("Keep the first q eigenvectors A_q. The standardized approximation is Xs %*% A_q %*% t(A_q).",
            "Then undo the standardization: multiply each column by pca$scale and add pca$center.",
            "With q = p you must get X back exactly: A A' = I because A is orthogonal."),
  function(reconstruct) {
    toy <- toy_cells()
    pca <- .ref_pca(toy)
    full <- reconstruct(toy, pca, 3)
    expect(.is_num_matrix(full) && all(dim(full) == c(8, 3)), "reconstruct() should return a numeric matrix shaped like X.")
    expect(max(abs(full - as.matrix(toy))) < 1e-8,
           "With q = p you should get X back exactly (in its original units: undo the scaling and centering).")
    one <- reconstruct(toy, pca, 1)
    expect(max(abs(one - .ref_reconstruct(toy, pca, 1))) < 1e-8,
           "With q = 1 the approximation is off. Project on A_q, map back with t(A_q), then unscale and uncenter.")
    X <- .real()$X; P <- .real()$pca
    Xs <- .standardize(X, P)
    Xh <- .standardize(reconstruct(X, P, 2), P)
    err <- sum((Xs - Xh)^2) / sum(Xs^2)
    expect(abs(err - (1 - sum(P$values[1:2]) / 10)) < 1e-8, "Right on the toy data, but not on WDBC.")
    sprintf(paste("With 2 components, the standardized WDBC data is reproduced up to %.1f%% of its total squared",
                  "deviation, exactly 1 minus the share the two components explain: PCA is the best rank-q",
                  "approximation of the data (Eckart–Young)."), 100 * err)
  })

exercise("power-iteration", "power_iteration(S, iters, tol)", challenge = TRUE,
  hints = c("Start from any vector v (e.g. rep(1, nrow(S))), then repeat v <- S %*% v and normalize it to length 1.",
            "Each multiplication stretches v most along the top eigenvector, so the other directions fade away.",
            "Stop when v changes less than tol; the eigenvalue is the Rayleigh quotient t(v) %*% S %*% v."),
  function(power_iteration) {
    R <- cor(as.matrix(toy_cells()))
    got <- power_iteration(R)
    e <- eigen(R, symmetric = TRUE)
    expect(is.list(got) && all(c("value", "vector") %in% names(got)), "Return list(value = ..., vector = ...).")
    v <- as.numeric(got$vector)
    expect(length(v) == 3 && abs(sum(v^2) - 1) < 1e-6, "The vector should have length 1: normalize it.")
    expect(.same_dir(v, e$vectors[, 1], 1e-6), "The vector isn't the top eigenvector (up to sign). Iterate more?")
    expect(abs(as.numeric(got$value) - e$values[1]) < 1e-6, "value should be the largest eigenvalue: t(v) %*% S %*% v.")
    rw <- power_iteration(cor(.real()$X))
    expect(abs(as.numeric(rw$value) - .real()$pca$values[1]) < 1e-6, "Right on the toy data, but not on WDBC.")
    paste("Power iteration converges at the rate lambda2/lambda1 (0.46 on WDBC, so fast). Variants of it compute",
          "the top components of matrices far too big for eigen(): PageRank is one.")
  })

exercise("wdbc-eigen", "wdbc_values, share_2",
  hints = c("Use your pca_eigen() on the 10 feature columns (drop id and diagnosis).",
            "share_2 is the fraction of the total variance (sum of all eigenvalues) carried by the first two.",
            "sum(wdbc_values[1:2]) / sum(wdbc_values)"),
  function(wdbc_values, share_2) {
    r <- .real()
    expect(is.numeric(wdbc_values) && length(wdbc_values) == 10,
           "`wdbc_values` should hold the 10 eigenvalues. Did you drop id and diagnosis?")
    expect(isTRUE(all.equal(as.numeric(wdbc_values), r$pca$values, tolerance = 1e-8)),
           if (abs(sum(wdbc_values) - 10) > 1e-6) "These aren't eigenvalues of the CORRELATION matrix (they don't sum to 10)."
           else "The eigenvalues are off, or not in decreasing order.")
    expect(is.numeric(share_2) && length(share_2) == 1, "`share_2` should be one number between 0 and 1.")
    expect(abs(share_2 - sum(r$pca$values[1:2]) / 10) < 1e-8, "share_2 = (lambda1 + lambda2) / sum of all lambdas.")
    sprintf(paste("Two components carry %.2f%% of the variance of 10 measurements: PC1 alone %.1f%%. Notebook 02",
                  "decides how many to keep, and what they mean."), 100 * share_2, 10 * r$pca$values[1])
  })

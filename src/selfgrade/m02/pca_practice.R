# Grading for Module II · 02 — PCA in practice.
#
# ⚠️ SPOILERS: the reference computations used for grading live in this file.
# Try the exercises first; read this afterwards if you want to compare approaches.

session("m02/02", "PCA in practice", packages = c("dplyr", "ggplot2", "recipes", "FactoMineR"))

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)
})

# ===========================================================================
# Reference implementations (used for grading)
# ===========================================================================

.ref_choose_q <- function(values, target = 0.8) {
  list(kaiser = sum(values > 1), by_share = which(cumsum(values) / sum(values) >= target - 1e-12)[1])
}

.ref_mahalanobis <- function(pca) rowSums(sweep(pca$x^2, 2, pca$sdev^2, "/"))

.cache <- new.env()
.real <- function() {
  if (is.null(.cache$r)) {
    w <- load_wdbc()
    X <- as.matrix(select(w, -id, -diagnosis))
    pca <- prcomp(X, scale. = TRUE)
    s1 <- pca$x[, 1] * sign(pca$rotation["radius_mean", 1])
    wa <- load_wdbc("all")
    ea <- eigen(cor(as.matrix(select(wa, -id, -diagnosis))), symmetric = TRUE)$values
    d2 <- .ref_mahalanobis(pca)
    .cache$r <- list(
      w = w, X = X, pca = pca, values = pca$sdev^2,
      by_diag = tapply(s1, w$diagnosis, mean),
      accuracy = mean((s1 > 0) == (w$diagnosis == "M")),
      d2 = d2, n_unusual = sum(d2 > qchisq(0.999, df = ncol(X))),
      share_2_all = sum(ea[1:2]) / sum(ea), kaiser_all = sum(ea > 1),
      q80_all = which(cumsum(ea) / sum(ea) >= 0.8)[1]
    )
  }
  .cache$r
}

.mapped <- function(p, aesthetic) {
  m <- p$mapping[[aesthetic]]
  for (l in p$layers) if (is.null(m)) m <- l$mapping[[aesthetic]]
  if (is.null(m)) "" else rlang::as_label(m)
}

.panel <- function(p) suppressWarnings(ggplot2::ggplot_build(p))$layout$panel_params[[1]]

.layer_data <- function(p, geom) {
  i <- which(plot_geoms(p) %in% geom)
  if (!length(i)) return(NULL)
  plot_built(p, i[1])
}

# ===========================================================================
# Predictions
# ===========================================================================

prediction("pc-count-30", "more",
  paste("With 30 features the total variance is 30, and the eigenvalues average 1 by construction, so Kaiser's",
        "rule (keep lambda > 1) tends to keep more components as p grows: 6 here, against 2 with 10 features.",
        "That's a property of the rule, not a discovery about the data."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) == want)

prediction("sign-flip", "no",
  paste("Flipping a component's sign flips its loadings AND its scores together: the variance it explains, the",
        "distances between points and every correlation's size stay the same. Only the direction of reading",
        "changes ('larger PC1 = bigger nuclei' vs 'smaller'), so orient components explicitly before you interpret them."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) == want)

# ===========================================================================
# Exercises
# ===========================================================================

exercise("kaiser-count", "choose_q(values, target = 0.8)",
  hints = c("Kaiser's rule: count the eigenvalues strictly greater than 1 (the average, for a correlation PCA).",
            "Cumulative share: cumsum(values) / sum(values).",
            "by_share is the first q whose cumulative share reaches the target: which(cum >= target)[1]."),
  function(choose_q) {
    got <- choose_q(c(3.1, 1.2, 0.5, 0.2))
    expect(is.list(got) && all(c("kaiser", "by_share") %in% names(got)), "Return list(kaiser = ..., by_share = ...).")
    expect(got$kaiser == 2 && got$by_share == 2,
           sprintf("choose_q(c(3.1, 1.2, 0.5, 0.2)) should give kaiser = 2, by_share = 2 (62%%, then 86%%); got %s, %s.",
                   format(got$kaiser), format(got$by_share)))
    g2 <- choose_q(c(2, 1, 1, 0.5, 0.5))
    expect(g2$kaiser == 1, "An eigenvalue of exactly 1 doesn't pass Kaiser's rule: use > 1, not >= 1.")
    expect(g2$by_share == 3, "When the cumulative share hits the target exactly (80% at q = 3), that q is enough: use >=.")
    expect(choose_q(c(2, 1, 1, 0.5, 0.5), target = 0.85)$by_share == 4, "Use the `target` argument, don't hard-code 0.8.")
    r <- choose_q(.real()$values)
    expect(r$kaiser == 2 && r$by_share == 3, "Right on the toy values, but not on WDBC's eigenvalues.")
    paste("On WDBC the two rules disagree: Kaiser keeps 2, the 80% rule needs 3, because 2 components explain",
          "79.97%. Rules of thumb are starting points: decide with the scree plot and with what you'll use the components for.")
  })

exercise("scree-plot", "plot_scree(values)",
  hints = c("Build a data frame: component = seq_along(values), share = values / sum(values).",
            "geom_line() + geom_point(), with the share on y.",
            "Label every component: scale_x_continuous(breaks = seq_along(values)); add labs(title = ..., y = ...)."),
  function(plot_scree) {
    v <- .real()$values
    p <- plot_scree(v)
    expect(inherits(p, "ggplot"), "plot_scree() should return the ggplot object.")
    expect(all(c("GeomPoint", "GeomLine") %in% plot_geoms(p)), "Draw points joined by a line: geom_point() and geom_line().")
    d <- .layer_data(p, "GeomPoint")
    expect(nrow(d) == length(v), sprintf("Expected one point per component (%d), got %d.", length(v), nrow(d)))
    d <- d[order(d$x), ]
    share <- v / sum(v)
    expect(isTRUE(all.equal(d$x, as.numeric(seq_along(v)))), "Put the component number (1, 2, ...) on the x axis.")
    expect(isTRUE(all.equal(d$y, share, tolerance = 1e-6)) || isTRUE(all.equal(d$y, 100 * share, tolerance = 1e-6)),
           "Plot each component's SHARE of the total variance (values / sum(values)), as a fraction or a percentage.")
    xl <- .panel(p)$x$get_labels()
    expect(length(xl[!is.na(xl)]) == length(v),
           "Label every component on the x axis: scale_x_continuous(breaks = seq_along(values)).")
    expect(!is.null(p$labels$title) && nzchar(p$labels$title), "Give the plot a title.")
    "A scree plot shows where the eigenvalues stop dropping fast (the 'elbow'). On WDBC it bends after PC2 or PC3."
  })

exercise("prcomp-unscaled", "pca_fixed",
  hints = c("prcomp() centers the data but does NOT scale it by default.",
            "With variables in such different units, you want the correlation-matrix PCA.",
            "pca_fixed <- prcomp(X, scale. = TRUE)"),
  function(pca_fixed) {
    expect(inherits(pca_fixed, "prcomp"), "`pca_fixed` should be the result of prcomp().")
    expect(!isFALSE(pca_fixed$scale), "Still unscaled: pass scale. = TRUE.")
    expect(length(pca_fixed$sdev) == 10 && isTRUE(all.equal(pca_fixed$sdev^2, .real()$values, tolerance = 1e-8)),
           "The variances (sdev^2) should be the eigenvalues of the correlation matrix of the 10 features.")
    "prcomp(scale. = FALSE) is the default, and R won't warn you. With mixed units, always pass scale. = TRUE."
  })

exercise("recipe-pca", "wdbc_prep",
  hints = c("recipe(~ ., data = select(wdbc, -id)) declares every column a predictor; update_role(diagnosis, new_role = \"id\") takes the label out.",
            "Add step_normalize(all_predictors()) and step_pca(all_predictors(), num_comp = 3).",
            "prep() fits the steps (means, sds, eigenvectors); bake(wdbc_prep, new_data = NULL) returns the transformed training data."),
  function(wdbc_prep) {
    expect(inherits(wdbc_prep, "recipe"), "`wdbc_prep` should be a recipe.")
    expect(recipes::fully_trained(wdbc_prep), "The recipe isn't trained yet: call prep() on it.")
    steps <- vapply(wdbc_prep$steps, function(s) class(s)[1], character(1))
    expect("step_pca" %in% steps, "Add step_pca(all_predictors(), num_comp = 3).")
    expect(any(c("step_normalize", "step_scale") %in% steps),
           "Standardize before PCA: step_normalize(all_predictors()) must come before step_pca().")
    expect(which(steps == "step_pca")[1] > which(steps %in% c("step_normalize", "step_scale"))[1],
           "step_normalize() must come BEFORE step_pca(): steps run in order.")
    b <- recipes::bake(wdbc_prep, new_data = NULL)
    expect(all(c("PC1", "PC2", "PC3") %in% names(b)), "Keep 3 components: step_pca(..., num_comp = 3).")
    expect("diagnosis" %in% names(b), "Keep diagnosis in the output, as an id (update_role) rather than a predictor.")
    expect(abs(var(b$PC1) - .real()$values[1]) < 1e-6,
           "PC1's variance should be 5.48, the top eigenvalue of R. Is the id column inside the PCA, or the data unscaled?")
    paste("A recipe is the fit/transform split made explicit: prep() learns the means, sds and eigenvectors,",
          "bake() applies them. That's what keeps test data out of the fitting (m01/07).")
  })

exercise("biplot", "plot_biplot(pca, groups, arrow_scale = 4)", challenge = TRUE,
  hints = c("Two data frames: scores = data.frame(pca$x[, 1:2], group = groups); arrows = data.frame(pca$rotation[, 1:2], name = rownames(pca$rotation)).",
            "geom_point(data = scores, aes(PC1, PC2, colour = group)) + geom_segment(data = arrows, aes(x = 0, y = 0, xend = PC1 * arrow_scale, yend = PC2 * arrow_scale), arrow = arrow()).",
            "Add geom_text() for the variable names and coord_equal(): both axes must use the same scale, or the angles lie."),
  function(plot_biplot) {
    r <- .real()
    p <- plot_biplot(r$pca, r$w$diagnosis, arrow_scale = 3)
    expect(inherits(p, "ggplot"), "plot_biplot() should return the ggplot object.")
    pts <- .layer_data(p, "GeomPoint")
    expect(!is.null(pts) && nrow(pts) == nrow(r$X), "Plot one point per patient (geom_point of the PC1, PC2 scores).")
    seg <- .layer_data(p, c("GeomSegment", "GeomCurve"))
    expect(!is.null(seg) && nrow(seg) == 10, "Draw one arrow per variable: geom_segment() from (0, 0), 10 rows.")
    want <- r$pca$rotation[, 1:2] * 3
    expect(isTRUE(all.equal(sort(seg$xend), sort(unname(want[, 1])), tolerance = 1e-6)),
           "The arrows should end at the eigenvector weights (pca$rotation) times arrow_scale (I called it with arrow_scale = 3).")
    expect(any(c("GeomText", "GeomLabel", "GeomTextRepel", "GeomLabelRepel") %in% plot_geoms(p)),
           "Label the arrows with the variable names (geom_text()).")
    expect(.mapped(p, "colour") != "", "Colour the points by group (the diagnosis).")
    expect(isTRUE(p$coordinates$ratio == 1), "Use coord_equal(): with unequal axis scales, the angles between arrows lie.")
    paste("In a biplot, arrows that point the same way are positively correlated variables (as far as the plane",
          "represents them); patients far along",
          "an arrow have high values of that variable. Shrink or stretch the arrows freely: only directions matter.")
  })

exercise("separation", "pc1_by_diagnosis, rule_accuracy",
  hints = c("Orient PC1 first: if pca$rotation[\"radius_mean\", 1] is negative, multiply PC1's scores by -1.",
            "tapply(score, wdbc$diagnosis, mean) gives a named vector with B and M.",
            "rule_accuracy <- mean((score > 0) == (wdbc$diagnosis == \"M\"))"),
  function(pc1_by_diagnosis, rule_accuracy) {
    r <- .real()
    expect(is.numeric(pc1_by_diagnosis) && length(pc1_by_diagnosis) == 2 && all(c("B", "M") %in% names(pc1_by_diagnosis)),
           "`pc1_by_diagnosis` should be a named numeric vector: the mean PC1 score for B and for M.")
    got <- pc1_by_diagnosis[c("B", "M")]
    if (isTRUE(all.equal(unname(got), -unname(r$by_diag[c("B", "M")]), tolerance = 1e-6))) {
      expect(FALSE, paste("Right numbers, wrong orientation: flip PC1 so that radius_mean loads positively",
                          "(bigger nuclei = larger PC1). Then M should be positive."))
    }
    expect(isTRUE(all.equal(unname(got), unname(r$by_diag[c("B", "M")]), tolerance = 1e-6)),
           "The means are off. Use the correlation PCA (scale. = TRUE) of the 10 features.")
    expect(is.numeric(rule_accuracy) && length(rule_accuracy) == 1 && abs(rule_accuracy - r$accuracy) < 1e-9,
           "rule_accuracy: the share of patients for whom (oriented PC1 > 0) agrees with (diagnosis == \"M\").")
    sprintf(paste("PCA never saw the diagnoses, yet the sign of one component agrees with %.1f%% of them: malignant",
                  "nuclei are larger and more irregular, and that is the main axis of variation. It's not a",
                  "classifier yet: Modules V-VI fit one, and measure it on data it hasn't seen."), 100 * r$accuracy)
  })

exercise("unusual-patients", "pc_mahalanobis(pca), n_unusual", challenge = TRUE,
  hints = c("Standardize each score by its component's standard deviation: z_ij / sdev_j. Then sum the squares over ALL components.",
            "rowSums(sweep(pca$x^2, 2, pca$sdev^2, \"/\")) is the squared Mahalanobis distance of each patient.",
            "Under multivariate normality it follows a chi-squared distribution with p = 10 df: compare with qchisq(0.999, 10)."),
  function(pc_mahalanobis, n_unusual) {
    r <- .real()
    d <- pc_mahalanobis(r$pca)
    expect(is.numeric(d) && length(d) == nrow(r$X), "pc_mahalanobis() should return one number per patient.")
    want <- stats::mahalanobis(scale(r$X), rep(0, 10), cor(r$X))
    if (isTRUE(all.equal(unname(d), unname(rowSums(r$pca$x[, 1:2]^2 / rep(r$pca$sdev[1:2]^2, each = nrow(r$X)))),
                         tolerance = 1e-6))) {
      expect(FALSE, "Use ALL 10 components: the small ones are exactly where unusual combinations show up.")
    }
    expect(isTRUE(all.equal(unname(d), unname(want), tolerance = 1e-6)),
           "Divide each squared score by its eigenvalue (sdev^2) before summing: that's the Mahalanobis distance.")
    expect(is.numeric(n_unusual) && length(n_unusual) == 1 && n_unusual == r$n_unusual,
           "n_unusual: how many squared distances exceed qchisq(0.999, df = 10)?")
    sprintf(paste("%d patients exceed the 99.9%% chi-squared cutoff, where a multivariate normal sample would give",
                  "about %.1f: these features have heavy tails. Unusual isn't wrong: look at them before deciding anything (m01/07)."),
            r$n_unusual, 0.001 * nrow(r$X))
  })

exercise("all-30", "share_2_all, kaiser_all, q80_all", challenge = TRUE,
  hints = c("load_wdbc(\"all\") has 30 features: _mean, _se and _worst.",
            "Eigenvalues of the correlation matrix of the 30 features (or prcomp(scale. = TRUE)$sdev^2).",
            "Reuse choose_q() for Kaiser and the 80% rule."),
  function(share_2_all, kaiser_all, q80_all) {
    r <- .real()
    expect(is.numeric(share_2_all) && abs(share_2_all - r$share_2_all) < 1e-6,
           "share_2_all is off: the first two eigenvalues' share of the total (30) for the 30 standardized features.")
    expect(kaiser_all == r$kaiser_all, "kaiser_all: eigenvalues > 1 among the 30.")
    expect(q80_all == r$q80_all, "q80_all: the first q with a cumulative share >= 80%.")
    sprintf(paste("With 30 features two components carry %.0f%% (vs 80%% with 10), and you need %d for 80%%. The 20",
                  "extra columns add some new directions of variation, but much of what they hold repeats the means."),
            100 * r$share_2_all, r$q80_all)
  })

exercise("bootstrap-pc1", "boot_pc1_share(X, B = 200, seed = 1)", challenge = TRUE,
  hints = c("A bootstrap sample draws n rows WITH replacement: X[sample(nrow(X), replace = TRUE), ].",
            "For each sample, the share of PC1 is the top eigenvalue of its correlation matrix divided by p.",
            "set.seed(seed) once at the start; vapply(seq_len(B), function(b) ..., numeric(1))."),
  function(boot_pc1_share) {
    X <- .real()$X
    b1 <- boot_pc1_share(X, B = 200, seed = 1)
    expect(is.numeric(b1) && length(b1) == 200, "Return one share per bootstrap sample: a numeric vector of length B.")
    expect(all(b1 > 0 & b1 < 1), "Each value should be a share between 0 and 1.")
    expect(identical(b1, boot_pc1_share(X, B = 200, seed = 1)), "Same seed, same results: call set.seed(seed) inside.")
    expect(!identical(b1, boot_pc1_share(X, B = 200, seed = 2)), "Different seeds should give different samples.")
    expect(abs(mean(b1) - .real()$values[1] / 10) < 0.01,
           sprintf(paste("The average share (%.3f) should be close to PC1's share on the full data (0.548). Resample",
                           "rows (patients), not columns: X[sample(nrow(X), replace = TRUE), ]."), mean(b1)))
    expect(sd(b1) > 0.004 && sd(b1) < 0.03,
           sprintf(paste("The spread looks wrong (sd = %.4f). Resample ROWS with replacement, and recompute the",
                         "correlation matrix for each sample."), sd(b1)))
    sprintf(paste("PC1's share is 54.8%% give or take about %.1f points (bootstrap standard error). Eigenvalues are",
                  "estimates too: with a small n, the 'elbow' of a scree plot can move."), 100 * sd(b1))
  })

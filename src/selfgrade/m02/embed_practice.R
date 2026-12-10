# Grading for Module II · 04 — Neighbor embeddings in practice (Rtsne, uwot, step_umap).
#
# ⚠️ SPOILERS: the reference computations used for grading live in this file.
# Try the exercises first; read this afterwards if you want to compare approaches.

session("m02/04", "Neighbor embeddings in practice",
        packages = c("dplyr", "ggplot2", "Rtsne", "uwot", "recipes", "embed", "FNN"))

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)
})

# ===========================================================================
# Toy data and a helper
# ===========================================================================

# Two groups in 10-D, far apart; "wide" is 5 times as spread out as "tight".
toy_two_spreads <- function() {
  set.seed(4)
  tight <- matrix(rnorm(150 * 10, sd = 1), 150)
  wide <- matrix(rnorm(150 * 10, sd = 5), 150)
  wide[, 1] <- wide[, 1] + 60
  list(X = rbind(tight, wide), group = factor(rep(c("tight", "wide"), each = 150)))
}

# 300 points of pure noise in 10-D: no groups at all.
toy_noise <- function() {
  set.seed(2)
  matrix(rnorm(300 * 10), 300)
}

#' Share of points whose k nearest neighbors ON THE MAP mostly share their label (a k-nearest-neighbor vote).
map_accuracy <- function(Y, labels, k = 10) {
  idx <- FNN::get.knn(as.matrix(Y), k)$nn.index
  labels <- as.character(labels)
  vote <- apply(idx, 1, function(r) names(which.max(table(labels[r]))))
  mean(vote == labels)
}

# ===========================================================================
# Reference implementations (used for grading)
# ===========================================================================

.as_map <- function(Y) {
  if (is.data.frame(Y)) {
    num <- vapply(Y, is.numeric, logical(1))
    Y <- if (all(c("dim1", "dim2") %in% names(Y))) Y[, c("dim1", "dim2")] else Y[, num][, 1:2]
  }
  as.matrix(Y)
}

.ref_embed <- function(X, method = c("pca", "tsne", "umap"), seed = 1, scale = TRUE, ...) {
  method <- match.arg(method)
  X <- as.matrix(X)
  if (scale) X <- base::scale(X)
  set.seed(seed)
  Y <- switch(method,
              pca = prcomp(X)$x[, 1:2],
              tsne = Rtsne::Rtsne(X, pca = FALSE, check_duplicates = FALSE, ...)$Y,
              umap = uwot::umap(X, ...))
  tibble::tibble(dim1 = Y[, 1], dim2 = Y[, 2])
}

.ref_kept <- function(X, Y, k = 10) {
  a <- FNN::get.knn(as.matrix(X), k)$nn.index
  b <- FNN::get.knn(.as_map(Y), k)$nn.index
  mean(vapply(seq_len(nrow(a)), function(i) length(intersect(a[i, ], b[i, ])), numeric(1))) / k
}

.ref_dcor <- function(X, Y) cor(as.vector(dist(as.matrix(X))), as.vector(dist(.as_map(Y))), method = "spearman")

.ref_converged <- function(fit, tol = 0.01) {
  cost <- fit$itercosts
  n <- length(cost)
  (cost[n - 1] - cost[n]) / cost[n - 1] < tol
}

.ref_centroid_cor <- function(X, Y, labels) {
  cen <- function(M) apply(as.matrix(M), 2, function(col) tapply(col, labels, mean))
  cor(as.vector(dist(cen(X))), as.vector(dist(cen(.as_map(Y)))), method = "spearman")
}

.split_rows <- function() { set.seed(10); sample(569, 400) }

.cache <- new.env()
.real <- function() {
  if (is.null(.cache$r)) {
    w <- load_wdbc()
    raw <- as.matrix(select(w, -id, -diagnosis))
    X <- scale(raw)
    pca <- prcomp(X)$x[, 1:2]
    .cache$r <- list(w = w, raw = raw, X = X, pca = pca, kept_pca = .ref_kept(X, pca), dcor_pca = .ref_dcor(X, pca),
                     acc_pca = map_accuracy(pca, w$diagnosis))
  }
  .cache$r
}

.digits <- function() {
  if (is.null(.cache$d)) {
    d <- load_digits()
    D <- as.matrix(select(d, starts_with("r")))
    P <- prcomp(D)$x[, 1:2]
    set.seed(1)
    Tm <- Rtsne::Rtsne(D, pca = FALSE, check_duplicates = FALSE)$Y
    .cache$d <- list(D = D, digit = d$digit, pca = P, tsne = Tm, kept_pca = .ref_kept(D, P), dcor_pca = .ref_dcor(D, P),
                     acc_pca = map_accuracy(P, d$digit))
  }
  .cache$d
}

.is_answer <- function(want) function(got, w) is.character(got) && length(got) == 1 && tolower(trimws(got)) == want

# ===========================================================================
# Predictions
# ===========================================================================

prediction("perplexity-limit", "error",
  paste("Rtsne refuses: 'perplexity is too large for the number of samples'. Its fast approximation uses only",
        "the 3 x perplexity nearest neighbors of each point, so it needs n - 1 >= 3 * perplexity: at most 33 for 100",
        "rows. More generally, a perplexity close to n means 'everyone is my neighbor', and local structure vanishes."),
  compare = .is_answer("error"))

prediction("min-dist-spread", "looser",
  paste("min_dist is the distance below which two map points already count as fully similar. With 0.8 nothing",
        "pulls close points tighter than that, so groups spread out and fill the space between them; with 0.01",
        "they shrink into tight islands. It changes how the map looks, not which points are neighbors."),
  compare = .is_answer("looser"))

prediction("equal-sizes", "same",
  paste("About the same size. Every point gets the same perplexity, so each one's sigma adapts to its local",
        "density: the wide group's points simply use larger sigmas. In the map both groups come out with the same",
        "spread (ratio about 1.0, against 5.0 in the data). The size of a group on a t-SNE map says nothing about its spread."),
  compare = .is_answer("same"))

prediction("noise-clusters", "clumps",
  paste("Clumps. With a perplexity of 2 (or n_neighbors = 3), each point only cares about its 2 or 3 nearest",
        "neighbors, and random noise always has some points a bit closer together than others. The optimizer",
        "exaggerates those accidents into little groups. Groups that only show up at very low perplexity aren't evidence."),
  compare = .is_answer("clumps"))

# ===========================================================================
# Exercises
# ===========================================================================

exercise("embed-2d", "embed_2d(X, method, seed = 1, scale = TRUE, ...)",
  hints = c("Start with X <- as.matrix(X); if (scale) X <- scale(X); then set.seed(seed) right before the method runs.",
            "pca: prcomp(X)$x[, 1:2]; tsne: Rtsne::Rtsne(X, pca = FALSE, check_duplicates = FALSE, ...)$Y; umap: uwot::umap(X, ...).",
            "method <- match.arg(method) and switch(method, pca = ..., tsne = ..., umap = ...); return tibble(dim1 = Y[, 1], dim2 = Y[, 2])."),
  function(embed_2d) {
    r <- .real()
    Xs <- r$raw[1:200, ]
    p <- embed_2d(Xs, "pca")
    expect(is.data.frame(p) && all(c("dim1", "dim2") %in% names(p)) && nrow(p) == 200,
           "Return a data frame (tibble) with columns dim1 and dim2, one row per observation.")
    want <- prcomp(scale(Xs))$x[, 1:2]
    if (isTRUE(all.equal(abs(p$dim1), abs(unname(prcomp(Xs)$x[, 1])), tolerance = 1e-6))) {
      expect(FALSE, "With scale = TRUE (the default), standardize X before the method runs: these features have very different units.")
    }
    expect(isTRUE(all.equal(abs(p$dim1), abs(unname(want[, 1])), tolerance = 1e-6)),
           "The 'pca' map should be the first two PCA scores of the standardized data.")
    expect(isTRUE(all.equal(abs(embed_2d(scale(Xs), "pca", scale = FALSE)$dim1), abs(unname(want[, 1])), tolerance = 1e-6)),
           "With scale = FALSE, use X as given.")
    t1 <- embed_2d(Xs, "tsne", perplexity = 20)
    expect(nrow(t1) == 200 && all(is.finite(t1$dim1)), "The 'tsne' map should have one finite row per observation.")
    expect(identical(t1, embed_2d(Xs, "tsne", perplexity = 20)),
           "Same seed, same map: call set.seed(seed) inside, right before Rtsne().")
    expect(!identical(t1, embed_2d(Xs, "tsne", seed = 2, perplexity = 20)), "A different seed should give a different t-SNE map.")
    expect(!isTRUE(all.equal(t1$dim1, embed_2d(Xs, "tsne", perplexity = 5)$dim1)),
           "Pass the extra arguments (...) on to the method: perplexity = 5 should change the map.")
    u1 <- embed_2d(Xs, "umap", n_neighbors = 10)
    expect(nrow(u1) == 200 && identical(u1, embed_2d(Xs, "umap", n_neighbors = 10)),
           "The 'umap' map should be reproducible too: set.seed(seed) before uwot::umap().")
    expect(.ref_kept(scale(Xs), u1) > 0.3 && .ref_kept(scale(Xs), t1) > 0.3,
           "Your t-SNE or UMAP maps keep too few neighbors of the standardized data: did you scale before embedding?")
    paste("One wrapper, one output shape: from now on, swapping PCA, t-SNE or UMAP is a single argument, and",
          "everything downstream (plots, scores) works for all of them. That's how you avoid three copies of every analysis.")
  })

exercise("embedding-grid", "embedding_grid(X, method, grid, seed = 1, scale = TRUE)",
  hints = c("Loop over the rows of `grid` (a data frame, e.g. from expand.grid()); each row is one set of arguments.",
            "For row i: args <- as.list(grid[i, , drop = FALSE]); m <- do.call(embed_2d, c(list(X, method, seed = seed, scale = scale), args)).",
            "Add the parameter columns and row = seq_len(nrow(m)) to each map, then bind them with dplyr::bind_rows()."),
  function(embedding_grid) {
    Xs <- .real()$raw[1:150, ]
    g <- embedding_grid(Xs, "tsne", data.frame(perplexity = c(10, 30)))
    expect(is.data.frame(g) && nrow(g) == 300, "Two parameter values x 150 observations: expected 300 rows.")
    expect(all(c("perplexity", "dim1", "dim2", "row") %in% names(g)),
           "Keep the parameter columns (here `perplexity`), dim1, dim2 and `row`, the observation's index.")
    expect(setequal(unique(g$perplexity), c(10, 30)) && all(table(g$perplexity) == 150), "Each perplexity should get one full map (150 rows).")
    expect(all(sort(g$row[g$perplexity == 10]) == 1:150), "`row` should run from 1 to n within each map.")
    expect(!isTRUE(all.equal(g$dim1[g$perplexity == 10], g$dim1[g$perplexity == 30])),
           "The two maps are identical: pass each grid row's parameters on to the method.")
    expect(identical(g, embedding_grid(Xs, "tsne", data.frame(perplexity = c(10, 30)))), "Same seed, same grid of maps.")
    g2 <- embedding_grid(Xs, "umap", expand.grid(n_neighbors = c(5, 15), min_dist = c(0.01, 0.5)))
    expect(nrow(g2) == 600 && all(c("n_neighbors", "min_dist") %in% names(g2)),
           "With two parameters (2 x 2 grid), expect 4 maps of 150 rows and both parameter columns.")
    paste("A parameter grid is just a loop over a data frame of arguments. In long format, one facet_wrap()",
          "draws every map, whatever the method.")
  })

exercise("knn-preservation", "knn_preservation(X, Y, k = 10)",
  hints = c("FNN::get.knn(X, k)$nn.index gives each row's k nearest neighbors (itself excluded).",
            "Do it in the original space and on the map, then count, for each point, how many neighbors the two lists share.",
            "mean over points of length(intersect(a[i, ], b[i, ])) / k."),
  function(knn_preservation) {
    set.seed(3)
    Z <- matrix(rnorm(200 * 5), 200)
    expect(is.numeric(knn_preservation(Z, Z)) && abs(knn_preservation(Z, Z) - 1) < 1e-12,
           "A map identical to the data keeps every neighbor: knn_preservation(Z, Z) should be 1.")
    rot <- Z %*% qr.Q(qr(matrix(rnorm(25), 5)))
    expect(abs(knn_preservation(Z, rot) - 1) < 1e-12, "A rotation keeps all distances, so all neighbors: expected 1.")
    r <- .real()
    expect(abs(knn_preservation(r$X, r$pca) - r$kept_pca) < 1e-9,
           sprintf("On WDBC's PCA plane, expected %.3f: the average share of each patient's 10 nearest neighbors (in the standardized data) that are also among its 10 nearest on the map.", r$kept_pca))
    expect(abs(knn_preservation(r$X, r$pca, k = 30) - .ref_kept(r$X, r$pca, 30)) < 1e-9, "Use the `k` argument.")
    sprintf(paste("PCA's plane keeps %.0f%% of each patient's 10 nearest neighbors. A score like this judges any map, from",
                  "any method, without trusting your eyes."), 100 * r$kept_pca)
  })

exercise("distance-rank-cor", "distance_rank_cor(X, Y)",
  hints = c("dist(X) holds all pairwise distances; as.vector() turns it into one long vector.",
            "Compare the distances in the data with those on the map, pair by pair.",
            "cor(as.vector(dist(X)), as.vector(dist(Y)), method = \"spearman\")"),
  function(distance_rank_cor) {
    set.seed(3)
    Z <- matrix(rnorm(100 * 4), 100)
    expect(abs(distance_rank_cor(Z, 3 * Z) - 1) < 1e-12, "Scaling the map changes no distance ranking: distance_rank_cor(Z, 3 * Z) should be 1.")
    r <- .real()
    got <- distance_rank_cor(r$X, r$pca)
    if (abs(got - cor(as.vector(dist(r$X)), as.vector(dist(r$pca)))) < 1e-9) {
      expect(FALSE, "That's Pearson's r. Use Spearman's (method = \"spearman\"): we only care whether far pairs stay far, not about a linear scale.")
    }
    expect(abs(got - r$dcor_pca) < 1e-9, sprintf("On WDBC's PCA plane, expected %.3f.", r$dcor_pca))
    sprintf(paste("PCA's plane ranks the pairwise distances almost as the data does (rho = %.2f). This score rewards",
                  "the global layout, the neighbor score rewards local detail: together they show what a map trades away."),
            r$dcor_pca)
  })

exercise("debug-unscaled", "map_fixed", hints = c(
  "What dominates a Euclidean distance between rows with area_mean (~700) and smoothness_mean (~0.1)?",
  "Standardize the 10 features before UMAP: scale(), or embed_2d()'s scale = TRUE.",
  "map_fixed <- embed_2d(wdbc_raw, \"umap\", n_neighbors = 15)"),
  function(map_fixed) {
    r <- .real()
    Y <- .as_map(map_fixed)
    expect(is.matrix(Y) && is.numeric(Y) && all(dim(Y) == c(569, 2)), "`map_fixed` should be a 569 x 2 map (matrix or data frame with dim1, dim2).")
    k <- .ref_kept(r$X, Y)
    expect(k > 0.35, sprintf(paste("Your map keeps only %.0f%% of the neighbors of the standardized data: is it still built",
                                   "from the raw columns?"), 100 * k))
    sprintf(paste("Standardized: %.0f%% of the neighbors kept, against about 9%% for the raw columns, where area_mean decides",
                  "every distance. The raw maps look just as tidy: a map never tells you its input was wrong."), 100 * k)
  })

exercise("converged", "converged(fit, tol = 0.01)",
  hints = c("fit$itercosts holds the cost (KL) every 50 iterations.",
            "Compare the last two values: the relative drop (previous - last) / previous.",
            "converged if that drop is below tol."),
  function(converged) {
    expect(isTRUE(converged(list(itercosts = c(60, 59, 1.5, 1.2, 1.0, 0.999)))),
           "itercosts ending in 1.0, 0.999 dropped by 0.1%: that's converged (TRUE).")
    expect(isFALSE(converged(list(itercosts = c(60, 59, 1.5, 1.2, 1.0, 0.95)))),
           "itercosts ending in 1.0, 0.95 dropped by 5%: still moving (FALSE).")
    expect(isFALSE(converged(list(itercosts = c(60, 59, 1.5, 1.2, 1.0, 0.95)), tol = 0.01)) &&
             isTRUE(converged(list(itercosts = c(60, 59, 1.5, 1.2, 1.0, 0.95)), tol = 0.1)), "Use the `tol` argument.")
    expect(is.logical(converged(list(itercosts = c(2, 1)))) && length(converged(list(itercosts = c(2, 1)))) == 1,
           "Return a single TRUE or FALSE.")
    paste("A cost that is still dropping means the map is still moving: differences between maps with different",
          "learning rates (eta) at a fixed number of iterations can be convergence, not structure.")
  })

exercise("seed-stability", "stability, seed_maps", challenge = TRUE,
  hints = c("Four maps of the standardized WDBC: t-SNE with seeds 1 and 2, UMAP with seeds 1 and 2 (embed_2d does this).",
            "stability[\"tsne\"] = knn_preservation(map with seed 1, map with seed 2): how many map neighbors the two runs share.",
            "seed_maps <- list(tsne_1, tsne_2, umap_1, umap_2); stability <- c(tsne = ..., umap = ...)."),
  function(stability, seed_maps) {
    expect(is.list(seed_maps) && length(seed_maps) == 4, "`seed_maps` should be a list of 4 maps: tsne seed 1, tsne seed 2, umap seed 1, umap seed 2.")
    M <- lapply(seed_maps, .as_map)
    expect(all(vapply(M, function(m) all(dim(m) == c(569, 2)), logical(1))), "Each map should be 569 x 2.")
    expect(!isTRUE(all.equal(M[[1]], M[[2]])) && !isTRUE(all.equal(M[[3]], M[[4]])),
           "The two maps of a method are identical: use different seeds.")
    want <- c(tsne = .ref_kept(M[[1]], M[[2]]), umap = .ref_kept(M[[3]], M[[4]]))
    expect(is.numeric(stability) && all(c("tsne", "umap") %in% names(stability)), "`stability` should be c(tsne = ..., umap = ...).")
    expect(max(abs(stability[c("tsne", "umap")] - want)) < 1e-9,
           sprintf("From your maps I get tsne = %.3f, umap = %.3f: the 10-nearest-neighbor overlap between the two runs of each method.",
                   want[1], want[2]))
    expect(all(want > 0.4), "The runs share very few neighbors: check that all four maps use the same standardized data.")
    sprintf(paste("Changing only the seed, the runs share %.0f%% (t-SNE) and %.0f%% (UMAP) of each patient's map",
                  "neighbors. Report only what survives a reseed."), 100 * want["tsne"], 100 * want["umap"])
  })

exercise("perplexity-sweep", "perp_sweep", challenge = TRUE,
  hints = c("For each perplexity in c(5, 30, 100, 180): one t-SNE map of the standardized WDBC.",
            "Score each map with knn_preservation() and distance_rank_cor() against the standardized data.",
            "perp_sweep <- tibble(perplexity = ..., kept = ..., dist_cor = ...), one row per perplexity."),
  function(perp_sweep) {
    sweep <- perp_sweep
    expect(is.data.frame(sweep) && all(c("perplexity", "kept", "dist_cor") %in% names(sweep)),
           "`perp_sweep` should be a data frame with columns perplexity, kept and dist_cor.")
    expect(setequal(sweep$perplexity, c(5, 30, 100, 180)), "Use the perplexities 5, 30, 100 and 180.")
    s <- sweep[order(sweep$perplexity), ]
    expect(all(s$kept > 0.25 & s$kept < 0.8) && all(s$dist_cor > 0.4 & s$dist_cor <= 1),
           "Some scores are out of range. Score each map against the STANDARDIZED features.")
    expect(s$dist_cor[4] > s$dist_cor[1], "At perplexity 180 the distance ranks should be kept better than at 5. Check which map each score belongs to.")
    expect(s$kept[4] < max(s$kept), "At perplexity 180 fewer near neighbors should be kept than at the best perplexity.")
    sprintf(paste("From perplexity 5 to 180, the distance rank correlation rises from %.2f to %.2f and the kept",
                  "neighbors fall from a peak of %.0f%% to %.0f%%: perplexity slides one dial between local and global.",
                  "Pick it for the question you're asking, and show more than one."),
            s$dist_cor[1], s$dist_cor[4], 100 * max(s$kept), 100 * s$kept[4])
  })

exercise("umap-recipe", "umap_prep", hints = c(
  "recipe(~ ., data = train) declares all columns predictors; update_role(id, diagnosis, new_role = \"id\") keeps them out.",
  "step_normalize(all_predictors()) |> step_umap(all_predictors(), num_comp = 2, neighbors = 15, seed = c(1, 2))",
  "prep() on train only. Then bake(umap_prep, new_data = test) maps the test patients."),
  function(umap_prep) {
    r <- .real()
    expect(inherits(umap_prep, "recipe") && recipes::fully_trained(umap_prep), "`umap_prep` should be a recipe, trained with prep().")
    expect(umap_prep$tr_info$nrows == 400, sprintf("prep() it on the 400 training rows, not on %d.", umap_prep$tr_info$nrows))
    steps <- vapply(umap_prep$steps, function(s) class(s)[1], character(1))
    expect("step_umap" %in% steps && any(steps %in% c("step_normalize", "step_scale")),
           "Use step_normalize() and then step_umap().")
    expect(which(steps == "step_umap")[1] > which(steps %in% c("step_normalize", "step_scale"))[1], "Normalize BEFORE step_umap(): steps run in order.")
    expect(is.null(umap_prep$steps[[which(steps == "step_umap")[1]]]$outcome), "Leave `outcome` out here: this map is unsupervised.")
    test <- r$w[-.split_rows(), ]
    b <- recipes::bake(umap_prep, new_data = test)
    expect(all(c("UMAP1", "UMAP2") %in% names(b)) && nrow(b) == 169, "bake(umap_prep, new_data = test) should give UMAP1 and UMAP2 for the 169 test patients.")
    expect(!"radius_mean" %in% names(b) && "diagnosis" %in% names(b),
           "Keep diagnosis (and id) as id columns, so they ride along without entering the map.")
    nm <- umap_prep$steps[[which(steps %in% c("step_normalize", "step_scale"))[1]]]$means
    expect(is.null(nm) || abs(nm[["radius_mean"]] - mean(r$w$radius_mean[.split_rows()])) < 1e-9,
           "The normalization should use the TRAINING means: prep() on train, not on all the data.")
    paste("Unlike t-SNE, UMAP keeps a model: bake() places new patients onto the existing map without moving the",
          "old ones. Fit on training data, map anything: m01/07's rule again.")
  })

exercise("supervised-leak", "sup_prep", challenge = TRUE, hints = c(
  "recipe(diagnosis ~ ., data = select(train, -id)) makes diagnosis the outcome.",
  "step_umap(all_predictors(), outcome = vars(diagnosis), num_comp = 2, neighbors = 15, seed = c(1, 2)).",
  "prep() on train. The check measures how well the diagnosis can be read off the training map and off the test map."),
  function(sup_prep) {
    r <- .real()
    expect(inherits(sup_prep, "recipe") && recipes::fully_trained(sup_prep) && sup_prep$tr_info$nrows == 400,
           "`sup_prep` should be a recipe prepped on the 400 training rows.")
    steps <- vapply(sup_prep$steps, function(s) class(s)[1], character(1))
    expect("step_umap" %in% steps, "Add step_umap().")
    expect(length(sup_prep$steps[[which(steps == "step_umap")[1]]]$outcome) == 1,
           "Make it supervised: step_umap(..., outcome = vars(diagnosis)).")
    rows <- .split_rows()
    train <- r$w[rows, ]; test <- r$w[-rows, ]
    unsup <- recipe(~ ., data = train) |> update_role(id, diagnosis, new_role = "id") |>
      step_normalize(all_predictors()) |> step_umap(all_predictors(), num_comp = 2, neighbors = 15, seed = c(1, 2)) |> prep()
    score <- function(rec) {
      tr <- recipes::bake(rec, new_data = NULL); te <- recipes::bake(rec, new_data = test)
      nn <- FNN::get.knnx(as.matrix(tr[, c("UMAP1", "UMAP2")]), as.matrix(te[, c("UMAP1", "UMAP2")]), k = 10)$nn.index
      vote <- apply(nn, 1, function(i) names(which.max(table(as.character(tr$diagnosis[i])))))
      c(train = map_accuracy(tr[, c("UMAP1", "UMAP2")], tr$diagnosis), test = mean(vote == as.character(te$diagnosis)))
    }
    s <- score(sup_prep); u <- score(unsup)
    sprintf(paste("Training map: %.1f%% (supervised) vs %.1f%% (unsupervised). Test patients, voted by their training-map",
                  "neighbors: %.1f%% vs %.1f%%. Using the labels makes the training map look cleaner than what carries over",
                  "to new patients: a supervised map is no evidence that the features separate the groups."),
            100 * s["train"], 100 * u["train"], 100 * s["test"], 100 * u["test"])
  })

exercise("method-table", "method_table", hints = c(
  "Six maps: (WDBC standardized, digits as they are) x (pca, tsne, umap), all with embed_2d() and seed 1.",
  "Digits: scale = FALSE. All 64 pixels share one unit (ink counts 0-16), and 3 pixels are always blank: scale() would turn them into NaN.",
  "For each map: kept = knn_preservation(data, map), dist_cor = distance_rank_cor(data, map), accuracy = map_accuracy(map, labels). Bind into a tibble."),
  function(method_table) {
    r <- .real(); d <- .digits()
    expect(is.data.frame(method_table) && all(c("dataset", "method", "kept", "dist_cor", "accuracy") %in% names(method_table)),
           "`method_table` should have columns dataset, method, kept, dist_cor and accuracy.")
    expect(nrow(method_table) == 6 && setequal(tolower(method_table$method), c("pca", "tsne", "umap")),
           "Expected 6 rows: 2 datasets x 3 methods (pca, tsne, umap).")
    mt <- method_table
    mt$dataset <- ifelse(grepl("dig", tolower(mt$dataset)), "digits", "wdbc")
    mt$method <- tolower(mt$method)
    get <- function(ds, m, col) mt[[col]][mt$dataset == ds & mt$method == m]
    expect(length(get("digits", "pca", "kept")) == 1 && length(get("wdbc", "pca", "kept")) == 1,
           "Name the datasets so that one contains 'digits' and the other 'wdbc'.")
    expect(all(is.finite(c(mt$kept, mt$dist_cor, mt$accuracy))),
           "Some scores are NaN. Did you scale() the digits? Three pixels are always 0, so their sd is 0: use scale = FALSE.")
    expect(abs(get("wdbc", "pca", "kept") - r$kept_pca) < 1e-6 && abs(get("wdbc", "pca", "accuracy") - r$acc_pca) < 1e-6,
           "The WDBC PCA row is off: standardized features, scored against the standardized data.")
    expect(abs(get("digits", "pca", "accuracy") - d$acc_pca) < 1e-6 && abs(get("digits", "pca", "dist_cor") - d$dcor_pca) < 1e-6,
           "The digits PCA row is off: use the 64 pixels as they are (scale = FALSE), scored against the raw pixels.")
    expect(all(c(get("digits", "tsne", "accuracy"), get("digits", "umap", "accuracy")) > 0.95),
           "t-SNE and UMAP should read the digit off the map for over 95% of the images. Did you use the pixels unscaled, with default settings?")
    for (ds in c("wdbc", "digits")) {
      expect(get(ds, "pca", "dist_cor") > max(get(ds, "tsne", "dist_cor"), get(ds, "umap", "dist_cor")),
             sprintf("For %s, PCA should keep the distance ranking best. Check your dist_cor column.", ds))
    }
    sprintf(paste("Digits: the label can be read off the PCA plane for %.0f%% of the images, off t-SNE and UMAP for over 98%%.",
                  "WDBC: all three score 92-94%%. Nonlinear maps pay off when the structure is curved and has many groups;",
                  "on nearly linear data, PCA already shows it, and it's honest about distances."), 100 * d$acc_pca)
  })

exercise("centroid-cor", "centroid_cor(X, Y, labels)", challenge = TRUE, hints = c(
  "Group centroids: apply(X, 2, function(col) tapply(col, labels, mean)) gives one row per label.",
  "Do the same on the map Y, then compare the pairwise distances between centroids.",
  "cor(as.vector(dist(centroids_X)), as.vector(dist(centroids_Y)), method = \"spearman\")"),
  function(centroid_cor) {
    d <- .digits()
    got <- centroid_cor(d$D, d$pca, d$digit)
    want <- .ref_centroid_cor(d$D, d$pca, d$digit)
    expect(is.numeric(got) && length(got) == 1 && abs(got - want) < 1e-9,
           sprintf("For the digits' PCA plane, expected %.3f: Spearman's rho between the 45 distances among the 10 digit centroids, in 64-D and on the map.", want))
    wt <- .ref_centroid_cor(d$D, d$tsne, d$digit)
    expect(abs(centroid_cor(d$D, d$tsne, d$digit) - wt) < 1e-9, "Right for PCA, but not for a t-SNE map.")
    sprintf(paste("Distances between digit groups: rho = %.2f on the PCA plane, %.2f on t-SNE (UMAP does no better).",
                  "Neighbor embeddings keep the groups but scramble how far apart they are: don't read gaps between clusters."),
            want, wt)
  })

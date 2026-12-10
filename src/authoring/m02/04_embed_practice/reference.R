# ⚠️ SPOILERS — reference solutions for Module II · 04. Run by verify.py; every check must pass.
Sys.setenv(SELFGRADE_NO_LOG = "1")
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)
  library(embed)
})
selfgrade::start("m02/embed_practice")

wdbc <- load_wdbc()
wdbc_raw <- wdbc |> select(-id, -diagnosis) |> as.matrix()
X <- scale(wdbc_raw)
digits <- load_digits()
D <- digits |> select(starts_with("r")) |> as.matrix()

embed_2d <- function(X, method = c("pca", "tsne", "umap"), seed = 1, scale = TRUE, ...) {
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

embedding_grid <- function(X, method, grid, seed = 1, scale = TRUE) {
  bind_rows(lapply(seq_len(nrow(grid)), function(i) {
    args <- as.list(grid[i, , drop = FALSE])
    m <- do.call(embed_2d, c(list(X, method, seed = seed, scale = scale), args))
    bind_cols(grid[rep(i, nrow(m)), , drop = FALSE], row = seq_len(nrow(m)), m)
  }))
}

knn_preservation <- function(X, Y, k = 10) {
  a <- FNN::get.knn(as.matrix(X), k)$nn.index
  b <- FNN::get.knn(as.matrix(Y), k)$nn.index
  mean(vapply(seq_len(nrow(a)), function(i) length(intersect(a[i, ], b[i, ])), numeric(1))) / k
}

distance_rank_cor <- function(X, Y) cor(as.vector(dist(as.matrix(X))), as.vector(dist(as.matrix(Y))), method = "spearman")

map_fixed <- embed_2d(wdbc_raw, "umap", n_neighbors = 15)

converged <- function(fit, tol = 0.01) {
  cost <- fit$itercosts
  n <- length(cost)
  (cost[n - 1] - cost[n]) / cost[n - 1] < tol
}

seed_maps <- list(embed_2d(X, "tsne", seed = 1, scale = FALSE), embed_2d(X, "tsne", seed = 2, scale = FALSE),
                  embed_2d(X, "umap", seed = 1, scale = FALSE), embed_2d(X, "umap", seed = 2, scale = FALSE))
stability <- c(tsne = knn_preservation(seed_maps[[1]], seed_maps[[2]]),
               umap = knn_preservation(seed_maps[[3]], seed_maps[[4]]))

perp_sweep <- bind_rows(lapply(c(5, 30, 100, 180), function(p) {
  m <- embed_2d(X, "tsne", scale = FALSE, perplexity = p)
  tibble(perplexity = p, kept = knn_preservation(X, m), dist_cor = distance_rank_cor(X, m))
}))

set.seed(10)
train_rows <- sample(nrow(wdbc), 400)
train <- wdbc[train_rows, ]
test <- wdbc[-train_rows, ]

umap_prep <- recipe(~ ., data = train) |>
  update_role(id, diagnosis, new_role = "id") |>
  step_normalize(all_predictors()) |>
  step_umap(all_predictors(), num_comp = 2, neighbors = 15, seed = c(1, 2)) |>
  prep()

sup_prep <- recipe(diagnosis ~ ., data = select(train, -id)) |>
  step_normalize(all_predictors()) |>
  step_umap(all_predictors(), outcome = vars(diagnosis), num_comp = 2, neighbors = 15, seed = c(1, 2)) |>
  prep()

score_map <- function(data, map, labels) {
  tibble(kept = knn_preservation(data, map), dist_cor = distance_rank_cor(data, map), accuracy = map_accuracy(map, labels))
}
method_table <- bind_rows(lapply(c("pca", "tsne", "umap"), function(m) {
  bind_rows(
    tibble(dataset = "wdbc", method = m, score_map(X, embed_2d(X, m, scale = FALSE), wdbc$diagnosis)),
    tibble(dataset = "digits", method = m, score_map(D, embed_2d(D, m, scale = FALSE), digits$digit))
  )
}))

centroid_cor <- function(X, Y, labels) {
  cen <- function(M) apply(as.matrix(M), 2, function(col) tapply(col, labels, mean))
  cor(as.vector(dist(cen(X))), as.vector(dist(cen(Y))), method = "spearman")
}

verify_reference(list(
  "embed-2d" = check("embed-2d", embed_2d),
  "embedding-grid" = check("embedding-grid", embedding_grid),
  "knn-preservation" = check("knn-preservation", knn_preservation),
  "distance-rank-cor" = check("distance-rank-cor", distance_rank_cor),
  "debug-unscaled" = check("debug-unscaled", map_fixed),
  "converged" = check("converged", converged),
  "seed-stability" = check("seed-stability", stability, seed_maps),
  "perplexity-sweep" = check("perplexity-sweep", perp_sweep),
  "umap-recipe" = check("umap-recipe", umap_prep),
  "supervised-leak" = check("supervised-leak", sup_prep),
  "method-table" = check("method-table", method_table),
  "centroid-cor" = check("centroid-cor", centroid_cor)
))

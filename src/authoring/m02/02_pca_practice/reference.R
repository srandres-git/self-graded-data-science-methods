# ⚠️ SPOILERS — reference solutions for Module II · 02. Run by verify.py; every check must pass.
Sys.setenv(SELFGRADE_NO_LOG = "1")
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(recipes)
})
selfgrade::start("m02/pca_practice")

wdbc <- load_wdbc()
X <- wdbc |> select(-id, -diagnosis) |> as.matrix()

choose_q <- function(values, target = 0.8) {
  list(kaiser = sum(values > 1), by_share = which(cumsum(values) / sum(values) >= target)[1])
}

plot_scree <- function(values) {
  data.frame(component = seq_along(values), share = values / sum(values)) |>
    ggplot(aes(component, share)) +
    geom_line() +
    geom_point(size = 2) +
    scale_x_continuous(breaks = seq_along(values)) +
    scale_y_continuous(labels = scales::percent) +
    labs(title = "Two components carry 80% of the variance", x = "component", y = "share of the total variance")
}

pca_fixed <- prcomp(X, scale. = TRUE)

wdbc_prep <- recipe(~ ., data = select(wdbc, -id)) |>
  update_role(diagnosis, new_role = "id") |>
  step_normalize(all_predictors()) |>
  step_pca(all_predictors(), num_comp = 3) |>
  prep()

plot_biplot <- function(pca, groups, arrow_scale = 4) {
  scores <- data.frame(pca$x[, 1:2], group = groups)
  arrows <- data.frame(pca$rotation[, 1:2], name = rownames(pca$rotation))
  ggplot() +
    geom_point(data = scores, aes(PC1, PC2, colour = group), alpha = 0.6) +
    geom_segment(data = arrows, aes(x = 0, y = 0, xend = PC1 * arrow_scale, yend = PC2 * arrow_scale),
                 arrow = arrow(length = unit(0.2, "cm"))) +
    geom_text(data = arrows, aes(PC1 * arrow_scale * 1.15, PC2 * arrow_scale * 1.15, label = name), size = 3) +
    coord_equal() +
    labs(title = "WDBC biplot", colour = "diagnosis")
}

pca <- prcomp(X, scale. = TRUE)
score <- pca$x[, 1] * sign(pca$rotation["radius_mean", 1])
pc1_by_diagnosis <- tapply(score, wdbc$diagnosis, mean)
rule_accuracy <- mean((score > 0) == (wdbc$diagnosis == "M"))

pc_mahalanobis <- function(pca) rowSums(sweep(pca$x^2, 2, pca$sdev^2, "/"))
n_unusual <- sum(pc_mahalanobis(pca) > qchisq(0.999, df = ncol(X)))

wdbc_all <- load_wdbc("all")
values_all <- prcomp(select(wdbc_all, -id, -diagnosis), scale. = TRUE)$sdev^2
share_2_all <- sum(values_all[1:2]) / sum(values_all)
kaiser_all <- choose_q(values_all)$kaiser
q80_all <- choose_q(values_all)$by_share

boot_pc1_share <- function(X, B = 200, seed = 1) {
  set.seed(seed)
  X <- as.matrix(X)
  vapply(seq_len(B), function(b) {
    e <- eigen(cor(X[sample(nrow(X), replace = TRUE), ]), symmetric = TRUE, only.values = TRUE)$values
    e[1] / sum(e)
  }, numeric(1))
}

verify_reference(list(
  "kaiser-count" = check("kaiser-count", choose_q),
  "scree-plot" = check("scree-plot", plot_scree),
  "prcomp-unscaled" = check("prcomp-unscaled", pca_fixed),
  "recipe-pca" = check("recipe-pca", wdbc_prep),
  "biplot" = check("biplot", plot_biplot),
  "separation" = check("separation", pc1_by_diagnosis, rule_accuracy),
  "unusual-patients" = check("unusual-patients", pc_mahalanobis, n_unusual),
  "all-30" = check("all-30", share_2_all, kaiser_all, q80_all),
  "bootstrap-pc1" = check("bootstrap-pc1", boot_pc1_share)
))

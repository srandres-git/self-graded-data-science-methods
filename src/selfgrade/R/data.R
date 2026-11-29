# Datasets for the R notebooks, downloaded on first use and cached in <repo>/data/ (git-ignored).
# Set SELFGRADE_DATA_DIR to use another folder. Sourced by core.R; load_* functions are public.

# Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, CC BY 4.0.
# Wolberg, W., Mangasarian, O., Street, N. & Street, W. (1993). https://doi.org/10.24432/C5DW2B
.WDBC <- list(
  url = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
  member = "wdbc.data",
  md5 = "c6dd5a2909808f3a901cf00cfd8dfff0"
)
.WDBC_FEATURES <- c("radius", "texture", "perimeter", "area", "smoothness", "compactness",
                    "concavity", "concave_points", "symmetry", "fractal_dimension")

sg_data_dir <- function() {
  env <- Sys.getenv("SELFGRADE_DATA_DIR")
  if (nzchar(env)) env else file.path(.sg$root, "data")
}

.wdbc_path <- function() {
  dir <- file.path(sg_data_dir(), "wdbc")
  path <- file.path(dir, .WDBC$member)
  ok <- function() file.exists(path) && identical(unname(tools::md5sum(path)), .WDBC$md5)
  if (!ok()) {
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    zip <- tempfile(fileext = ".zip")
    on.exit(unlink(zip), add = TRUE)
    message("Downloading the breast cancer (WDBC) data from the UCI repository (50 KB)...")
    utils::download.file(.WDBC$url, zip, mode = "wb", quiet = TRUE)
    utils::unzip(zip, files = .WDBC$member, exdir = dir, overwrite = TRUE)
    if (!ok()) stop("The downloaded WDBC file doesn't match its checksum. Delete ", dir, " and try again.")
  }
  path
}

#' The breast cancer data: one row per patient, a fresh copy on every call.
#'
#' columns = "mean" (default) keeps id, diagnosis and the 10 *_mean features, as in the course;
#' "all" adds the *_se (standard error) and *_worst (mean of the three largest values) versions: 30 features.
load_wdbc <- function(columns = c("mean", "all")) {
  columns <- match.arg(columns)
  f <- .WDBC_FEATURES
  nm <- c("id", "diagnosis", paste0(f, "_mean"), paste0(f, "_se"), paste0(f, "_worst"))
  df <- utils::read.csv(.wdbc_path(), header = FALSE, col.names = nm,
                        colClasses = c("character", "character", rep("numeric", 30)))
  df$diagnosis <- factor(df$diagnosis, levels = c("B", "M"))
  if (columns == "mean") df <- df[, c("id", "diagnosis", paste0(f, "_mean"))]
  tibble::as_tibble(df)
}

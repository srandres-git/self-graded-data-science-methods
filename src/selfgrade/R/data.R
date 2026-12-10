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

# Download a zip once, extract the members, check their MD5 sums. Returns the members' paths.
.fetch <- function(folder, url, md5, label) {
  dir <- file.path(sg_data_dir(), folder)
  paths <- file.path(dir, names(md5))
  ok <- function() all(file.exists(paths)) && identical(unname(tools::md5sum(paths)), unname(md5))
  if (!ok()) {
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    zip <- tempfile(fileext = ".zip")
    on.exit(unlink(zip), add = TRUE)
    message("Downloading ", label, " from the UCI repository...")
    utils::download.file(url, zip, mode = "wb", quiet = TRUE)
    utils::unzip(zip, files = names(md5), exdir = dir, overwrite = TRUE)
    if (!ok()) stop("The downloaded ", label, " files don't match their checksums. Delete ", dir, " and try again.")
  }
  stats::setNames(paths, names(md5))
}

.wdbc_path <- function() {
  .fetch("wdbc", .WDBC$url, stats::setNames(.WDBC$md5, .WDBC$member), "the breast cancer (WDBC) data (50 KB)")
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

# Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, CC BY 4.0.
# Alpaydin, E. & Kaynak, C. (1998). https://doi.org/10.24432/C50P49
.DIGITS <- list(
  url = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
  md5 = c(optdigits.tes = "a0339c30a8a5312a1b6f9e5c719dcce5", optdigits.tra = "268ce7771f3f15afbc54402478b1d454")
)

#' Handwritten digits: one row per scanned digit, an 8 x 8 grid of ink counts (0-16), a fresh copy on every call.
#'
#' set = "test" (default) gives the 1797 digits written by 13 people (the same set as scikit-learn's
#' load_digits()); "all" adds the 3823 digits of 30 other people: 5620 rows. Pixel columns are named
#' r1c1 ... r8c8 (row, column of the grid, from the top left).
load_digits <- function(set = c("test", "all")) {
  set <- match.arg(set)
  paths <- .fetch("digits", .DIGITS$url, .DIGITS$md5, "the handwritten digits data (600 KB)")
  px <- paste0("r", rep(1:8, each = 8), "c", rep(1:8, times = 8))
  read1 <- function(path, writers) {
    df <- utils::read.csv(path, header = FALSE, col.names = c(px, "digit"), colClasses = "integer")
    df$writers <- writers
    df
  }
  df <- read1(paths[["optdigits.tes"]], "test")
  if (set == "all") df <- rbind(df, read1(paths[["optdigits.tra"]], "train"))
  df$digit <- factor(df$digit, levels = 0:9)
  tibble::as_tibble(df[, c("digit", "writers", px)])
}

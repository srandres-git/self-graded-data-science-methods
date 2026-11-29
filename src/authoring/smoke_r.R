# Execute an R notebook's code cells in order, without Jupyter: the R twin of smoke.py.
#
#     Rscript src/authoring/smoke_r.R <notebook.ipynb> [<reference.R>]
#
# * Blank notebook + reference: learner stubs that call todo() are expected to stop; after every cell
#   the reference's functions are injected, so later demo cells that use learner functions can run.
# * A learner's notebook without a reference: runs their code as-is (used by `/tutor review`).
# Visible values are printed, as in a notebook, and plots are drawn on a null device, so errors that
# only appear when a ggplot is rendered are caught too. Exits 1 if any cell raised an unexpected error.

args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) stop("usage: Rscript smoke_r.R <notebook.ipynb> [<reference.R>]")
nb_path <- normalizePath(args[1], winslash = "/")
ref_path <- if (length(args) > 1) normalizePath(args[2], winslash = "/") else NA
quiet <- nzchar(Sys.getenv("SMOKE_QUIET"))
Sys.setenv(SELFGRADE_NO_LOG = "1", SELFGRADE_NO_GUARD = "1", SELFGRADE_REF_NO_EXIT = "1")
grDevices::pdf(NULL)

ref <- list()
if (!is.na(ref_path)) {
  renv <- new.env(parent = globalenv())
  invisible(utils::capture.output(sys.source(ref_path, envir = renv, keep.source = FALSE)))
  for (nm in ls(renv)) if (is.function(renv[[nm]])) ref[[nm]] <- renv[[nm]]
}

nb <- jsonlite::read_json(nb_path, simplifyVector = FALSE)
setwd(dirname(nb_path))
bad <- 0L
run_cell <- function(src) {
  exprs <- parse(text = src, keep.source = FALSE)
  for (e in exprs) {
    v <- withVisible(eval(e, envir = globalenv()))
    if (v$visible) print(v$value)
  }
}
for (i in seq_along(nb$cells)) {
  cell <- nb$cells[[i]]
  if (cell$cell_type != "code") next
  src <- paste(unlist(cell$source), collapse = "")
  first <- substr(strsplit(paste0(src, "\n"), "\n", fixed = TRUE)[[1]][1], 1, 70)
  out <- character()
  status <- tryCatch({
    out <- utils::capture.output(run_cell(src), type = "output")
    "ok"
  },
  sg_not_implemented = function(e) "stub (expected)",
  error = function(e) paste0("ERROR ", conditionMessage(e)))
  if (startsWith(status, "ERROR")) bad <- bad + 1L
  if (!quiet || startsWith(status, "ERROR")) {
    cat(sprintf("--- cell %03d [%s] %s\n", i - 1L, status, first))
    if (!quiet && length(out)) cat("    ", substr(paste(out, collapse = "\n    "), 1, 600), "\n", sep = "")
  }
  for (nm in names(ref)) assign(nm, ref[[nm]], envir = globalenv())
  while (grDevices::dev.cur() > 1) grDevices::dev.off()
  grDevices::pdf(NULL)
}
cat(sprintf("unexpected errors: %d\n", bad))
quit(save = "no", status = if (bad) 1L else 0L)

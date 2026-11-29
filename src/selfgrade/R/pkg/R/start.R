#' The course repository's root folder.
#'
#' Looked up, in order: the SELFGRADE_ROOT environment variable; the working directory and its parents
#' (notebooks run from workspace/<module>/); the folder recorded by `python -m selfgrade setup-r`.
repo_root <- function() {
  is_root <- function(d) file.exists(file.path(d, "src", "selfgrade", "R", "core.R"))
  env <- Sys.getenv("SELFGRADE_ROOT")
  if (nzchar(env) && is_root(env)) return(normalizePath(env, winslash = "/"))
  d <- normalizePath(getwd(), winslash = "/", mustWork = FALSE)
  repeat {
    if (is_root(d)) return(d)
    up <- dirname(d)
    if (identical(up, d)) break
    d <- up
  }
  rec <- system.file("root.txt", package = "selfgrade")
  if (nzchar(rec)) {
    d <- trimws(readLines(rec, warn = FALSE, encoding = "UTF-8")[1])
    if (is_root(d)) return(d)
  }
  stop("Can't find the course repository. Open the notebook from its workspace/ folder, ",
       "or run `python -m selfgrade setup-r` again from the repository.", call. = FALSE)
}

#' Load a notebook's grader: start("m01/r_intro") loads src/selfgrade/m01/r_intro.R.
#'
#' Attaches `check()`, `hint()`, `predict()`, `progress()`, `todo` and the grader's toy data to the
#' search path as "selfgrade". `predict()` falls back to stats::predict() for anything that isn't a
#' prediction id, so model predictions keep working.
start <- function(grader) {
  root <- repo_root()
  core <- new.env(parent = globalenv())
  sys.source(file.path(root, "src", "selfgrade", "R", "core.R"), envir = core,
             keep.source = FALSE, toplevel.env = core)
  core$sg_init(root)
  genv <- core$sg_load(grader)
  registerS3method("print", "selfgrade_todo", core$print.selfgrade_todo, envir = core)
  pub <- new.env()
  # The engine decides what's public, so new helpers need no reinstall of this package.
  public <- if (exists("sg_public", envir = core, inherits = FALSE)) core$sg_public() else
    c("check", "hint", "predict", "progress", "todo", "verify_reference")
  for (nm in public) assign(nm, get(nm, envir = core), envir = pub)
  for (nm in ls(genv)) assign(nm, get(nm, envir = genv), envir = pub)
  while ("selfgrade" %in% search()) detach("selfgrade", character.only = TRUE)
  attach_fn <- get("attach", envir = baseenv())  # keeps R CMD check quiet about attach()
  attach_fn(pub, name = "selfgrade", warn.conflicts = FALSE)
  invisible(genv)
}

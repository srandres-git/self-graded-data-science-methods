# Grading machinery for the R notebooks: the R twin of src/selfgrade/core.py.
#
# Loaded by selfgrade::start("<module>/<grader>") (the tiny R package in src/selfgrade/R/pkg), which
# sources this file and then the notebook's grading file, src/selfgrade/<module>/<grader>.R:
#
#   session("m01/08", "R for Python users", packages = c("dplyr", "ggplot2"))
#   prediction("recycle-result", c(11, 22), "why ...")
#   exercise("late-share", "late_share(delay, threshold)", hints = c("...", "..."),
#     function(late_share) {
#       expect(..., "diagnostic message")
#       "one-line takeaway"
#     })
#
# Learners call check("late-share", late_share), hint("late-share"), predict("recycle-result", ...)
# and progress(). Every attempt is appended to workspace/.progress/<notebook>.json, in the same format
# as the Python notebooks.

.sg <- new.env()

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

sg_init <- function(root) {
  .sg$root <- normalizePath(root, winslash = "/", mustWork = TRUE)
  .sg$S <- NULL
  sys.source(file.path(.sg$root, "src", "selfgrade", "R", "data.R"), envir = parent.env(environment()),
             keep.source = FALSE)
  invisible(TRUE)
}

# Names the loader (selfgrade::start) puts on the learner's search path, besides the grader's own.
sg_public <- function() {
  c("check", "hint", "predict", "progress", "todo", "verify_reference", "load_wdbc", "load_digits")
}

sg_workspace <- function() {
  env <- Sys.getenv("SELFGRADE_WORKSPACE")
  if (nzchar(env)) return(normalizePath(env, winslash = "/", mustWork = FALSE))
  file.path(.sg$root, "workspace")
}

sg_grader_path <- function(grader) file.path(.sg$root, "src", "selfgrade", paste0(grader, ".R"))

# Source a grading file into its own environment (a child of this one, so it sees the helpers).
sg_load <- function(grader) {
  path <- sg_grader_path(grader)
  if (!file.exists(path)) stop("No grading file for '", grader, "' (looked for ", path, ").")
  genv <- new.env(parent = parent.env(environment()))  # = this file's environment: sees every helper
  sys.source(path, envir = genv, keep.source = FALSE, toplevel.env = genv)
  if (is.null(.sg$S)) stop(path, " never called session(...).")
  genv
}

# ---------------------------------------------------------------------------
# Not-attempted marker: `x <- todo` for values, `todo()` inside a function body
# ---------------------------------------------------------------------------

todo <- structure(function() {
  stop(structure(class = c("sg_not_implemented", "error", "condition"),
                 list(message = "not implemented yet: replace todo() with your code", call = NULL)))
}, class = c("selfgrade_todo", "function"))

print.selfgrade_todo <- function(x, ...) cat("<todo: replace me with your answer>\n")

not_attempted <- function(...) {
  any(vapply(list(...), function(v) inherits(v, "selfgrade_todo"), logical(1)))
}

# ---------------------------------------------------------------------------
# Helpers used inside checks
# ---------------------------------------------------------------------------

expect <- function(condition, message) {
  if (!isTRUE(condition)) {
    stop(structure(class = c("sg_check_failed", "error", "condition"),
                   list(message = message, call = NULL)))
  }
  invisible(TRUE)
}

expect_close <- function(got, want, name, tol = 1e-6) {
  expect(is.numeric(got) && length(got) == 1,
         sprintf("`%s` should be a single number, got %s of length %d.", name, class(got)[1], length(got)))
  expect(is.finite(got) && abs(got - want) <= tol * max(1, abs(want)),
         sprintf("`%s` = %s is not what I expected. Re-check your population and definitions.",
                 name, format(signif(got, 6))))
}

expect_df <- function(x, name) {
  expect(is.data.frame(x), sprintf("`%s` should be a data frame (or tibble), got %s.", name, class(x)[1]))
}

expect_cols <- function(x, cols, name) {
  expect_df(x, name)
  missing <- setdiff(cols, names(x))
  expect(length(missing) == 0, sprintf("`%s` is missing the column(s): %s. It has: %s.", name,
                                       paste(missing, collapse = ", "), paste(names(x), collapse = ", ")))
}

# TRUE if fn(...) raises an error, FALSE otherwise.
raises <- function(fn, ...) {
  tryCatch({ fn(...); FALSE }, error = function(e) TRUE)
}

# Geoms of a ggplot's layers, e.g. c("GeomCol", "GeomText").
plot_geoms <- function(p) vapply(p$layers, function(l) class(l$geom)[1], character(1))

# The data ggplot computed for layer i (after stats, scales and positions).
plot_built <- function(p, i = 1) suppressWarnings(ggplot2::ggplot_build(p)$data[[i]])

# ---------------------------------------------------------------------------
# Registration (called by grading files)
# ---------------------------------------------------------------------------

session <- function(nb_id, title = "", packages = character()) {
  missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) {
    stop("This notebook needs R packages you don't have yet: ", paste(missing, collapse = ", "),
         ".\nIn a terminal, run:  python -m selfgrade setup-r", call. = FALSE)
  }
  S <- new.env()
  S$nb_id <- nb_id
  S$title <- title
  S$packages <- packages
  S$exercises <- list()
  S$predictions <- list()
  .sg$S <- S
  sg_blank_copy_warning()
  invisible(S)
}

sg_taken <- function(id) id %in% c(names(.sg$S$exercises), names(.sg$S$predictions))

exercise <- function(id, title, fn, hints = character(), challenge = FALSE) {
  if (sg_taken(id)) stop("duplicate id ", id)
  ex <- new.env()
  ex$id <- id; ex$title <- title; ex$fn <- fn; ex$hints <- hints
  ex$challenge <- challenge; ex$hints_shown <- 0L; ex$passed <- FALSE
  .sg$S$exercises[[id]] <- ex
  invisible(ex)
}

prediction <- function(id, answer, explanation, compare = NULL) {
  if (sg_taken(id)) stop("duplicate id ", id)
  p <- new.env()
  p$id <- id; p$answer <- answer; p$explanation <- explanation; p$compare <- compare
  p$committed <- FALSE
  .sg$S$predictions[[id]] <- p
  invisible(p)
}

# ---------------------------------------------------------------------------
# Learner API
# ---------------------------------------------------------------------------

check <- function(id, ...) {
  S <- .sg$S
  ex <- S$exercises[[id]]
  if (is.null(ex)) {
    cat(sprintf("Unknown exercise id '%s'. Known: %s\n", id, paste(names(S$exercises), collapse = ", ")))
    return(invisible(FALSE))
  }
  star <- if (ex$challenge) "★ " else ""
  head <- sprintf("%s%s · %s", star, id, ex$title)
  if (not_attempted(...)) {
    cat(sprintf("⏳ %s: not attempted yet (replace the `todo`).\n", head))
    return(invisible(FALSE))
  }
  res <- tryCatch(
    list(status = "pass", msg = ex$fn(...)),
    sg_check_failed = function(e) list(status = "fail", msg = conditionMessage(e)),
    sg_not_implemented = function(e) list(status = "todo", msg = ""),
    error = function(e) list(status = "error", msg = conditionMessage(e))
  )
  if (res$status == "todo") {
    cat(sprintf("⏳ %s: not attempted yet.\n", head))
    return(invisible(FALSE))
  }
  if (res$status == "fail") {
    cat(sprintf("❌ %s\n   %s\n   (hint(\"%s\") for a nudge)\n", head, res$msg, id))
    sg_log(id, "fail", res$msg)
    return(invisible(FALSE))
  }
  if (res$status == "error") {
    cat(sprintf("\U0001f4a5 %s: your code raised an error while being tested:\n   %s\n", head, res$msg))
    sg_log(id, "error", res$msg)
    return(invisible(FALSE))
  }
  ex$passed <- TRUE
  msg <- sprintf("✅ %s", head)
  if (is.character(res$msg) && length(res$msg) == 1 && nzchar(res$msg)) {
    msg <- paste0(msg, "\n   \U0001f4a1 ", res$msg)
  }
  cat(msg, "\n", sep = "")
  sg_log(id, "pass", "")
  invisible(TRUE)
}

hint <- function(id) {
  ex <- .sg$S$exercises[[id]]
  if (is.null(ex) || !length(ex$hints)) {
    cat(sprintf("No hints registered for '%s'.\n", id))
    return(invisible())
  }
  if (ex$hints_shown < length(ex$hints)) ex$hints_shown <- ex$hints_shown + 1L
  n <- ex$hints_shown
  for (i in seq_len(n)) cat(sprintf("Hint %d/%d: %s\n", i, length(ex$hints), ex$hints[[i]]))
  if (n == length(ex$hints)) cat("(That was the last hint.)\n")
  sg_log(id, "hint", as.character(n))
  invisible()
}

sg_show <- function(x) paste(utils::capture.output(dput(x)), collapse = " ")

# predict("id", value) records a prediction. Anything else is passed on to stats::predict, so model
# predictions keep working in later modules.
predict <- function(object, ...) {
  S <- .sg$S
  if (!(is.character(object) && length(object) == 1 && !is.null(S) && ...length() == 1)) {
    return(stats::predict(object, ...))
  }
  p <- S$predictions[[object]]
  if (is.null(p)) {
    cat(sprintf("Unknown prediction id '%s'. Known: %s\n", object,
                paste(names(S$predictions), collapse = ", ")))
    return(invisible())
  }
  value <- ..1
  if (inherits(value, "selfgrade_todo")) {
    cat(sprintf("⏳ Prediction %s: write your guess first, then run this cell.\n", object))
    return(invisible())
  }
  same <- tryCatch(
    if (is.null(p$compare)) isTRUE(all.equal(value, p$answer, check.attributes = FALSE)) else isTRUE(p$compare(value, p$answer)),
    error = function(e) FALSE)
  p$committed <- TRUE
  head <- if (same) "\U0001f3af Correct!" else
    sprintf("\U0001f914 Not quite. Answer: %s (you said %s).", sg_show(p$answer), sg_show(value))
  cat(head, "\n   ", p$explanation, "\n", sep = "")
  sg_log(object, if (same) "predict-right" else "predict-wrong", sg_show(value))
  invisible()
}

progress <- function() {
  S <- .sg$S
  log <- sg_read_log()
  events <- vapply(log, function(e) as.character(e$event %||% ""), character(1))
  exs <- vapply(log, function(e) as.character(e$ex %||% ""), character(1))
  logged <- exs[events == "pass"]
  cat(S$nb_id, "·", S$title, "\n")
  all_ex <- S$exercises
  is_star <- vapply(all_ex, function(e) e$challenge, logical(1))
  for (grp in list(list("Core", all_ex[!is_star]), list("★ Challenge", all_ex[is_star]))) {
    done <- sum(vapply(grp[[2]], function(e) e$passed || e$id %in% logged, logical(1)))
    cat(sprintf("%s: %d/%d passed\n", grp[[1]], done, length(grp[[2]])))
    for (e in grp[[2]]) {
      mark <- if (e$passed || e$id %in% logged) "✅" else "·"
      h <- if (e$hints_shown > 0) sprintf("  (hints used: %d)", e$hints_shown) else ""
      cat(sprintf("  %s %s · %s%s\n", mark, e$id, e$title, h))
    }
  }
  made <- unique(c(exs[startsWith(events, "predict")],
                   names(Filter(function(p) p$committed, S$predictions))))
  cat(sprintf("Predictions made: %d/%d\n", length(intersect(made, names(S$predictions))),
              length(S$predictions)))
  invisible()
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------------------------------------------------------------------------
# Reference self-test (authors only)
# ---------------------------------------------------------------------------

verify_reference <- function(results, skip = character()) {
  ok <- vapply(results, isTRUE, logical(1))
  missing <- setdiff(names(.sg$S$exercises), c(names(results), skip))
  cat(sprintf("\n%d/%d reference solutions accepted.\n", sum(ok), length(ok)))
  if (length(missing)) cat("Exercises never checked by the reference:", sort(missing), "\n")
  if (any(!ok)) cat("Failed:", names(results)[!ok], "\n")
  status <- if (all(ok) && !length(missing)) 0L else 1L
  if (!nzchar(Sys.getenv("SELFGRADE_REF_NO_EXIT"))) quit(save = "no", status = status)
  invisible(status == 0L)
}

# Registered ids as JSON, for the Python build and verify tools.
sg_registry_json <- function(grader) {
  sg_load(grader)
  S <- .sg$S
  jsonlite::toJSON(list(
    nb = S$nb_id, title = S$title, packages = I(S$packages),
    exercises = lapply(unname(S$exercises), function(e) list(id = e$id, challenge = e$challenge)),
    predictions = I(names(S$predictions))
  ), auto_unbox = TRUE)
}

# ---------------------------------------------------------------------------
# Logging and the blank-copy guard
# ---------------------------------------------------------------------------

sg_log_path <- function() file.path(sg_workspace(), ".progress", paste0(gsub("/", "-", .sg$S$nb_id), ".json"))

sg_read_log <- function() {
  path <- sg_log_path()
  if (!file.exists(path)) return(list())
  tryCatch(jsonlite::read_json(path, simplifyVector = FALSE), error = function(e) list())
}

sg_log <- function(id, event, detail) {
  if (nzchar(Sys.getenv("SELFGRADE_NO_LOG"))) return(invisible())
  try({
    data <- sg_read_log()
    data[[length(data) + 1]] <- list(t = format(Sys.time(), "%Y-%m-%dT%H:%M:%S"), nb = .sg$S$nb_id,
                                     ex = id, event = event, detail = substr(detail, 1, 300))
    path <- sg_log_path()
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    writeLines(jsonlite::toJSON(data, auto_unbox = TRUE, pretty = TRUE), path, useBytes = TRUE)
  }, silent = TRUE)
  invisible()
}

sg_blank_copy_warning <- function() {
  if (nzchar(Sys.getenv("SELFGRADE_NO_GUARD"))) return(invisible())
  here <- normalizePath(getwd(), winslash = "/", mustWork = FALSE)
  blank <- file.path(.sg$root, "notebooks")
  if (startsWith(tolower(here), tolower(blank))) {
    cat("⚠️  You're running the BLANK copy in notebooks/. Your work here may be overwritten by `git pull`.\n",
        "    Run `python -m selfgrade update` in a terminal, then open the same notebook under workspace/.\n\n",
        sep = "")
  }
  invisible()
}

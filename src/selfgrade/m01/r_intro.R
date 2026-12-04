# Grading for Module I · 08 — R for Python users.
#
# ⚠️ SPOILERS: the reference computations used for grading live in this file.
# Try the exercises first; read this afterwards if you want to compare approaches.

session("m01/08", "R for Python users", packages = c("dplyr", "tidyr", "ggplot2", "nycflights13"))

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

# ===========================================================================
# Toy data: small enough to verify every answer by hand
# ===========================================================================

toy_flights <- function() {
  tibble::tibble(
    carrier   = c("AA", "AA", "AA", "BB", "BB", "BB", "BB", "CC", "CC", "DD"),
    origin    = c("JFK", "JFK", "LGA", "JFK", "LGA", "LGA", "EWR", "EWR", "EWR", "JFK"),
    month     = c(1L, 1L, 2L, 1L, 1L, 2L, 2L, 1L, 2L, 1L),
    dest      = c("BOS", "SJU", "BOS", "ATL", "ATL", "BOS", "XYZ", "ATL", "ATL", "BOS"),
    dep_delay = c(-5, 20, NA, 0, 15, 16, 10, NA, NA, 3),
    arr_delay = c(-10, 25, NA, -2, 12, 30, 5, NA, NA, NA),
    time_hour = as.POSIXct(c("2013-01-01 06:00", "2013-01-01 07:00", "2013-02-01 06:00",
                             "2013-01-01 06:00", "2013-01-01 06:00", "2013-02-01 06:00",
                             "2013-02-01 08:00", "2013-01-01 07:00", "2013-02-01 08:00",
                             "2013-01-01 09:00"), tz = "America/New_York")
  )
}

toy_weather <- function() {
  tibble::tibble(
    origin     = c("JFK", "JFK", "LGA", "LGA", "EWR", "EWR", "JFK"),
    time_hour  = as.POSIXct(c("2013-01-01 06:00", "2013-01-01 07:00", "2013-01-01 06:00",
                              "2013-02-01 06:00", "2013-02-01 08:00", "2013-01-01 07:00",
                              "2013-02-01 06:00"), tz = "America/New_York"),
    temp       = c(30.2, 31.1, 29.8, 25.0, 27.5, 30.9, 24.1),
    wind_speed = c(10.4, 12.7, 8.1, 15.0, NA, 11.5, 14.2)
  )
}

# Same table, but one (origin, time_hour) appears twice: a duplicated key.
toy_weather_dup <- function() {
  w <- toy_weather()
  dplyr::bind_rows(w, w[1, ] |> dplyr::mutate(temp = 33.0))
}

# ===========================================================================
# Reference implementations (used for grading)
# ===========================================================================

.BANDS <- c("early or on time", "up to 15 min late", "more than 15 min late", "not departed")

.ref_late_share <- function(delay, threshold = 15) {
  stopifnot(is.numeric(delay))
  d <- delay[!is.na(delay)]
  if (!length(d)) return(NA_real_)
  mean(d > threshold)
}

.ref_carriers <- function(fl) {
  fl |>
    group_by(carrier) |>
    summarise(n_flights = n(), n_departed = sum(!is.na(dep_delay)),
              median_delay = median(dep_delay, na.rm = TRUE),
              late_share = .ref_late_share(dep_delay), .groups = "drop") |>
    arrange(desc(late_share))
}

.ref_band <- function(delay) {
  b <- case_when(is.na(delay) ~ "not departed", delay <= 0 ~ "early or on time",
                 delay <= 15 ~ "up to 15 min late", .default = "more than 15 min late")
  factor(b, levels = .BANDS)
}

.ref_add_weather <- function(fl, wx) {
  fl |> left_join(wx |> select(origin, time_hour, temp, wind_speed),
                  by = c("origin", "time_hour"), relationship = "many-to-one")
}

.ref_summarise_by <- function(df, group, value) {
  df |>
    group_by(.data[[group]]) |>
    summarise(n = n(), n_valid = sum(!is.na(.data[[value]])),
              median = median(.data[[value]], na.rm = TRUE), .groups = "drop")
}

.ref_monthly <- function(fl) {
  fl |>
    group_by(origin, month) |>
    summarise(n_flights = n(), n_departed = sum(!is.na(dep_delay)),
              median_delay = median(dep_delay, na.rm = TRUE),
              late_share = .ref_late_share(dep_delay), .groups = "drop")
}

.cache <- new.env()
.real <- function() {
  if (is.null(.cache$r)) {
    fl <- nycflights13::flights
    .cache$r <- list(
      late = .ref_late_share(fl$dep_delay),
      carriers = .ref_carriers(fl),
      bands = table(.ref_band(fl$dep_delay)),
      n_no_temp = sum(is.na(.ref_add_weather(fl, nycflights13::weather)$temp)),
      unknown = sort(setdiff(unique(fl$dest), nycflights13::airports$faa)),
      monthly = .ref_monthly(fl)
    )
    .cache$r$n_unknown <- sum(fl$dest %in% .cache$r$unknown)
  }
  .cache$r
}

.same_num <- function(a, b, tol = 1e-9) {
  length(a) == length(b) && all(is.na(a) == is.na(b)) &&
    all(abs(a[!is.na(a)] - b[!is.na(b)]) <= tol * pmax(1, abs(b[!is.na(b)])))
}

# Text of a ggplot mapping (plot-level or first layer), e.g. "late_share", or "" if not mapped.
.mapped <- function(p, aesthetic) {
  m <- p$mapping[[aesthetic]]
  for (l in p$layers) if (is.null(m)) m <- l$mapping[[aesthetic]]
  if (is.null(m)) "" else rlang::as_label(m)
}

.panel <- function(p) suppressWarnings(ggplot2::ggplot_build(p))$layout$panel_params[[1]]

# ===========================================================================
# Predictions
# ===========================================================================

prediction("recycle-result", c(11, 22, 13, 24, 15, 26),
  paste("R recycles the shorter vector until it matches the longer one: c(10, 20) is reused as",
        "10, 20, 10, 20, 10, 20. No error and no warning, because 6 is a multiple of 2; you only get a",
        "warning when the lengths don't divide evenly. NumPy would refuse these shapes."))

prediction("index-from-one", c(20, 30, 40),
  paste("Indexing starts at 1, and a negative index means 'everything except': x[-1] drops the first",
        "element. In Python x[-1] is the LAST element; in R that's x[length(x)]."))

prediction("factor-codes", c(1, 3, 2),
  paste("A factor stores integer codes plus a table of labels (its levels). Levels default to",
        "alphabetical order of the TEXT: \"10\" < \"20\" < \"5\". as.numeric() returns the codes, not the",
        "labels. To get the numbers, go through the text: as.numeric(as.character(f))."))

prediction("if-length-two", "error",
  paste("if() needs exactly one TRUE or FALSE. Since R 4.2, a longer condition is an error",
        "('the condition has length > 1'). For element-wise choices, use ifelse(), dplyr::if_else() or",
        "case_when(), the counterparts of np.where and np.select."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) == want)

prediction("mixed-types", "character",
  paste("A vector holds one type, so c() converts everything to the most general type it was given:",
        "c(1, \"2\", 3) is c(\"1\", \"2\", \"3\"). No error, no warning. That's why one is.numeric(x) checks",
        "every entry: if a single value were text, the whole vector would be text."),
  compare = function(got, want) is.character(got) && tolower(trimws(gsub("\"", "", got))) == want)

prediction("empty-mean", NaN,
  paste("mean() divides the sum by the count: 0/0, which is NaN ('not a number'), not NA. Both print",
        "differently and is.nan() tells them apart. A function that summarises possibly-empty data should",
        "decide what 'no data' returns, e.g. NA_real_, instead of leaking NaN."),
  compare = function(got, want) length(got) == 1 && is.numeric(got) && is.nan(got))

prediction("zoom-boxplot", "lower",
  paste("ylim() (like scale_y_continuous(limits = ...)) REMOVES every value outside the limits before the",
        "box plot's statistics are computed: JFK loses its long right tail of big delays, and the median",
        "drops from -1 to -2 minutes. coord_cartesian(ylim = ...) only zooms the camera: the statistics use",
        "all the data. ggplot even warns you: 'Removed ... rows containing non-finite values'."),
  compare = function(got, want) is.character(got) && tolower(trimws(got)) == want)

# ===========================================================================
# Exercises
# ===========================================================================

exercise("late-share", "late_share(delay, threshold = 15)",
  hints = c("Keep only the values that are not missing: d <- delay[!is.na(delay)].",
            "mean() of a logical vector is the share of TRUE values: mean(d > threshold).",
            "Handle the edge cases first: stopifnot(is.numeric(delay)), and return NA_real_ when length(d) == 0."),
  function(late_share) {
    expect(is.function(late_share), "`late_share` should be a function.")
    d <- c(0, 20, NA, 16, 15)
    got <- late_share(d)
    expect(length(got) == 1 && is.numeric(got), "late_share() should return a single number.")
    expect(!is.na(got), paste("late_share(c(0, 20, NA, 16, 15)) returned NA: one missing value poisons",
                              "mean() and sum() unless you remove it first."))
    expect(abs(got - 0.4) > 1e-9, paste("You got 2/5: the NA counted in the denominator. The share is among",
                                        "flights with a recorded delay, so drop NA from both the count and the total."))
    expect(abs(got - 0.75) > 1e-9, "You got 3/4: a 15-minute delay is not late. Use strictly greater than (>).")
    expect(abs(got - 0.5) < 1e-9, sprintf("late_share(c(0, 20, NA, 16, 15)) should be 0.5 (2 of 4), got %s.", format(got)))
    expect(isTRUE(abs(late_share(d, threshold = 0) - 0.75) < 1e-9),
           "With threshold = 0 the answer is 3/4: use the `threshold` argument, don't hard-code 15.")
    e <- late_share(c(NA_real_, NA_real_))
    expect(length(e) == 1 && is.na(e) && !is.nan(e),
           paste("With no recorded delays the answer should be NA. Careful: mean() of an empty vector is",
                 "NaN (0/0) in R, not NA. Return NA_real_ explicitly."))
    expect(raises(late_share, c("5", "20")),
           paste("late_share(c(\"5\", \"20\")) should stop with an error. Text compares alphabetically in R",
                 "(\"5\" > \"15\" is TRUE!), so check the type: stopifnot(is.numeric(delay))."))
    expect_close(late_share(nycflights13::flights$dep_delay), .real()$late, "late_share(flights$dep_delay)")
    sprintf(paste("%.1f%% of the departures that happened left more than 15 minutes late. In R, NA spreads",
                  "through every calculation until you remove it, and an empty mean is NaN: say what 'no data' returns."),
            100 * .real()$late)
  })

exercise("carrier-summary", "summarise_carriers(fl)",
  hints = c("group_by(carrier) |> summarise(...) is groupby('carrier').agg(...).",
            "n() counts rows; sum(!is.na(dep_delay)) counts recorded values. You can call your own late_share() inside summarise().",
            "Finish with arrange(desc(late_share)). desc() puts the biggest first, and NA always goes last."),
  function(summarise_carriers) {
    cols <- c("carrier", "n_flights", "n_departed", "median_delay", "late_share")
    toy <- toy_flights()
    got <- summarise_carriers(toy)
    expect_cols(got, cols, "summarise_carriers(toy_flights())")
    want <- .ref_carriers(toy)
    expect(nrow(got) == nrow(want), sprintf("Expected one row per carrier (%d), got %d.", nrow(want), nrow(got)))
    expect(identical(as.character(got$carrier), want$carrier),
           paste("Rows should be sorted by late_share, largest first, with the carrier that has no recorded",
                 "delays (CC, late_share NA) last. Expected order:", paste(want$carrier, collapse = ", ")))
    expect(all(got$n_flights == want$n_flights), "n_flights should count every row of the group: n().")
    expect(all(got$n_departed == want$n_departed),
           "n_departed counts flights with a recorded dep_delay: sum(!is.na(dep_delay)), not n().")
    expect(.same_num(got$median_delay, want$median_delay),
           "median_delay is wrong. Did you pass na.rm = TRUE? (AA's is 7.5, the median of -5 and 20.)")
    expect(.same_num(got$late_share, want$late_share),
           "late_share is wrong: check it against your late_share() (AA 0.5, BB 0.25, DD 0, CC NA).")
    real <- summarise_carriers(nycflights13::flights)
    w <- .real()$carriers
    expect(nrow(real) == nrow(w) && identical(as.character(real$carrier), w$carrier) &&
             .same_num(real$late_share, w$late_share, 1e-6),
           "Correct on the toy data but not on flights: did you hard-code something?")
    sprintf(paste("group_by() + summarise() is groupby().agg(), one row per group. %s has the largest late",
                  "share (%.0f%%) and HA the smallest; OO's %.0f%% rests on %d flights, so mind the group sizes (Notebook 04)."),
            w$carrier[1], 100 * w$late_share[1], 100 * w$late_share[w$carrier == "OO"], w$n_departed[w$carrier == "OO"])
  })

exercise("delay-band", "delay_band(delay)",
  hints = c("case_when(condition ~ value, ...) is np.select: conditions are tried in order, and the first TRUE wins.",
            "A comparison with NA gives NA, which case_when treats as FALSE: missing delays fall through to .default. Put is.na(delay) first.",
            "Wrap the result in factor(x, levels = c(\"early or on time\", \"up to 15 min late\", \"more than 15 min late\", \"not departed\"))."),
  function(delay_band) {
    d <- c(-3, 0, 1, 15, 15.5, NA, 200)
    got <- delay_band(d)
    expect(is.factor(got), paste("Return a factor, not text: factor(x, levels = ...) keeps the bands in their",
                                 "natural order in tables and plots, instead of alphabetical order."))
    expect(identical(levels(got), .BANDS), paste("The levels should be, in this order:", paste(.BANDS, collapse = " | ")))
    want <- .ref_band(d)
    if (!is.na(got[6]) && as.character(got[6]) == "more than 15 min late") {
      expect(FALSE, paste("The missing delay became 'more than 15 min late': case_when treats an NA condition",
                          "as FALSE, so NA fell through to the default. Test is.na(delay) first."))
    }
    expect(identical(as.character(got), as.character(want)),
           paste("Boundaries: 0 is 'early or on time', 15 is 'up to 15 min late', 15.5 is 'more than 15 min",
                 "late', NA is 'not departed'. Expected:", paste(as.character(want), collapse = " | ")))
    tab <- table(delay_band(nycflights13::flights$dep_delay))
    expect(all(tab == .real()$bands), "Right on the toy data, but the counts on flights differ.")
    paste("case_when() is np.select, first TRUE wins, and an NA condition counts as FALSE. A factor with",
          "explicit levels is the R version of an ordered Categorical.")
  })

exercise("weather-join", "add_weather(fl, wx)",
  hints = c("A flight matches the weather at its origin airport and hour: the key is two columns, by = c(\"origin\", \"time_hour\").",
            "left_join() keeps every flight; select only the key and the two columns you add before joining.",
            "relationship = \"many-to-one\" is merge(validate=\"many_to_one\"): it stops with an error when the right-hand key is duplicated."),
  function(add_weather) {
    fl <- toy_flights(); wx <- toy_weather()
    got <- add_weather(fl, wx)
    expect_df(got, "add_weather(toy_flights(), toy_weather())")
    expect(nrow(got) == nrow(fl), sprintf(paste("The result has %d rows, the flights %d. A left join on a unique",
                                                "key keeps the row count: is your key complete (origin AND time_hour)?"),
                                          nrow(got), nrow(fl)))
    expect(identical(names(got), c(names(fl), "temp", "wind_speed")),
           paste("Keep every flight column, in order, and add exactly temp and wind_speed.",
                 "Got:", paste(names(got), collapse = ", ")))
    want <- .ref_add_weather(fl, wx)
    expect(.same_num(got$temp, want$temp) && .same_num(got$wind_speed, want$wind_speed),
           "Some flights got the wrong weather (or none). Match on both origin and time_hour.")
    dup <- tryCatch(add_weather(fl, toy_weather_dup()), error = function(e) NULL)
    expect(is.null(dup), sprintf(paste("With a duplicated weather key your function silently returned %d rows",
                                       "instead of failing. Add relationship = \"many-to-one\" so a broken key stops the join."),
                                 if (is.null(dup)) 0L else nrow(dup)))
    real <- add_weather(nycflights13::flights, nycflights13::weather)
    expect(nrow(real) == nrow(nycflights13::flights), "On the real data the row count changed.")
    expect(sum(is.na(real$temp)) == .real()$n_no_temp, "On the real data, the number of flights without a temperature differs.")
    sprintf(paste("relationship = is dplyr's validate=. %s flights have no temperature: most have no weather row",
                  "for their hour at all (an anti_join() finds them), a few match a row whose temp is missing."),
            format(.real()$n_no_temp, big.mark = ","))
  })

exercise("unknown-dest", "destinations missing from `airports`", challenge = TRUE,
  hints = c("anti_join(x, y) keeps the rows of x with no match in y: indicator=True, then keep 'left_only'.",
            "The key has different names on each side: by = c(\"dest\" = \"faa\").",
            "distinct(dest) or unique(), then sort(); count the flights with nrow() or sum(dest %in% ...)."),
  function(unknown_dest, n_to_unknown) {
    r <- .real()
    expect(is.character(unknown_dest), "`unknown_dest` should be a character vector of airport codes.")
    expect(identical(sort(unique(unknown_dest)), r$unknown),
           sprintf("Expected %d codes. Did you join dest to airports$faa, and keep the flights WITHOUT a match?", length(r$unknown)))
    expect(is.numeric(n_to_unknown) && length(n_to_unknown) == 1 && n_to_unknown == r$n_unknown,
           "`n_to_unknown` should count flights (rows), not airports.")
    sprintf(paste("BQN (Aguadilla), PSE (Ponce) and SJU (San Juan) are in Puerto Rico, STT (St. Thomas) in the",
                  "US Virgin Islands, and the airports table simply has no rows for them. An inner join with it would",
                  "silently drop %s flights (%.1f%%)."),
            format(r$n_unknown, big.mark = ","), 100 * r$n_unknown / nrow(nycflights13::flights))
  })

exercise("summary-by", "summarise_by(df, group, value)", challenge = TRUE,
  hints = c("Inside dplyr verbs, a bare name refers to a column. When the column name is stored in a string, use .data[[group]].",
            "group_by(.data[[group]]) names the output column after the string's content, so the first column is called whatever `group` holds.",
            "Validate first: stopifnot(group %in% names(df), value %in% names(df), is.numeric(df[[value]]))."),
  function(summarise_by) {
    toy <- toy_flights()
    got <- summarise_by(toy, "origin", "arr_delay")
    expect_cols(got, c("origin", "n", "n_valid", "median"), "summarise_by(toy, \"origin\", \"arr_delay\")")
    expect(names(got)[1] == "origin", paste("The first column should be named after the grouping column",
                                            "(\"origin\"), not \"group\". group_by(.data[[group]]) does that."))
    want <- .ref_summarise_by(toy, "origin", "arr_delay")
    got <- got[order(got$origin), ]
    expect(identical(got$origin, want$origin) && all(got$n == want$n) && all(got$n_valid == want$n_valid) &&
             .same_num(got$median, want$median),
           "Wrong numbers for summarise_by(toy, \"origin\", \"arr_delay\"). n counts rows, n_valid recorded values.")
    g2 <- summarise_by(toy, "carrier", "dep_delay")
    w2 <- .ref_summarise_by(toy, "carrier", "dep_delay")
    expect(names(g2)[1] == "carrier" && .same_num(g2$median[order(g2$carrier)], w2$median),
           "It works for origin/arr_delay but not for carrier/dep_delay: did you hard-code a column name?")
    expect(raises(summarise_by, toy, "carrier", "dest"),
           "summarise_by(toy, \"carrier\", \"dest\") should stop: a median of text makes no sense. Check is.numeric(df[[value]]).")
    paste(".data[[col]] is how dplyr takes a column name from a string, the counterpart of df[col] in pandas.",
          "Write a function once you've written the same group_by() twice.")
  })

exercise("mapping-vs-setting", "fix the steelblue bars",
  hints = c("Look at the legend of the buggy chart: it has a key called 'steelblue'. Why would a constant need a legend?",
            "aes() maps a VARIABLE to a property (and gets a scale and a legend). A constant goes outside aes(), as an argument of the geom.",
            "geom_col(fill = \"steelblue\")."),
  function(p_fixed) {
    expect(inherits(p_fixed, "ggplot"), "`p_fixed` should be a ggplot (the plot object, before printing).")
    expect("GeomCol" %in% plot_geoms(p_fixed), "Keep the bars: geom_col().")
    expect(.mapped(p_fixed, "fill") == "",
           paste("fill is still inside aes(). Inside aes(), \"steelblue\" is treated as a one-value variable:",
                 "it gets the default palette's first colour and a legend."))
    l <- p_fixed$layers[[which(plot_geoms(p_fixed) == "GeomCol")[1]]]
    expect(identical(l$aes_params$fill, "steelblue"), "Set fill = \"steelblue\" as an argument of geom_col().")
    "Inside aes() you map a variable: it gets a scale and a legend. Outside aes() you set a constant."
  })

exercise("late-share-bars", "plot_late_share(carriers, airlines)",
  hints = c("Join airlines (carrier → name) to get the full names.",
            "Horizontal bars: aes(x = late_share, y = reorder(name, late_share)). reorder() sorts a factor by a number.",
            "Add labs(title = ..., x = ..., y = NULL); a title that states the finding is best (Notebook 05)."),
  function(plot_late_share) {
    cs <- .real()$carriers
    p <- plot_late_share(cs, nycflights13::airlines)
    expect(inherits(p, "ggplot"), "plot_late_share() should return the ggplot object.")
    expect("GeomCol" %in% plot_geoms(p), "Use bars with precomputed heights: geom_col() (geom_bar() counts rows).")
    expect(!inherits(p$coordinates, "CoordFlip"),
           "Don't use coord_flip(): map late_share to x and the name to y, the modern way to draw horizontal bars.")
    b <- plot_built(p, which(plot_geoms(p) == "GeomCol")[1])
    expect(nrow(b) == nrow(cs), sprintf("Expected one bar per carrier (%d), got %d.", nrow(cs), nrow(b)))
    expect(max(abs(b$xmax - b$xmin)) > 0 && max(b$xmax) <= 1,
           "The bars' length should be the late share (between 0 and 1) on the x axis.")
    expect(all(diff(b$xmax[order(b$y)]) >= -1e-12),
           paste("Bars aren't sorted: the longest should be on top. reorder(name, late_share) orders the",
                 "factor levels by the share."))
    labs_y <- .panel(p)$y$get_labels()
    expect(all(labs_y %in% nycflights13::airlines$name),
           "The y axis should show the airlines' full names (join `airlines`), not codes such as EV or 9E.")
    expect(!is.null(p$labels$title) && nzchar(p$labels$title), "Give the chart a title (labs(title = ...)).")
    expect(!is.null(p$labels$x) && nzchar(p$labels$x),
           "Label the x axis with what it measures and its denominator, e.g. \"share of departures > 15 min late\".")
    paste("geom_col() draws given heights, geom_bar() counts rows. reorder() puts the order in the data, so",
          "the chart can't drift from it.")
  })

exercise("delay-facets", "plot_delay_facets(fl)", challenge = TRUE,
  hints = c("Long format first: pivot_longer(c(dep_delay, arr_delay), names_to = \"kind\", values_to = \"minutes\").",
            "geom_histogram(binwidth = 10) + facet_wrap(~ kind, ncol = 1): one panel per kind of delay.",
            "Zoom with coord_cartesian(xlim = c(-60, 180)): xlim() would drop the long tail before counting."),
  function(plot_delay_facets) {
    fl <- nycflights13::flights
    p <- plot_delay_facets(fl)
    expect(inherits(p, "ggplot"), "plot_delay_facets() should return the ggplot object.")
    stat <- class(p$layers[[1]]$stat)[1]
    expect(stat %in% c("StatBin", "StatDensity"), "Draw distributions: geom_histogram() or geom_density().")
    lay <- suppressWarnings(ggplot2::ggplot_build(p))$layout$layout
    expect(nrow(lay) == 2, sprintf(paste("Expected two panels (departure and arrival delay), got %d.",
                                         "pivot_longer() the two columns, then facet_wrap() by their name."), nrow(lay)))
    lim <- p$coordinates$limits$x
    expect(!is.null(lim) && isTRUE(all.equal(as.numeric(lim), c(-60, 180))),
           paste("Zoom with coord_cartesian(xlim = c(-60, 180)). xlim() or scale limits would remove the values",
                 "outside the range before the histogram counts them."))
    if (stat == "StatBin") {
      b <- plot_built(p, 1)
      n_obs <- sum(!is.na(fl$dep_delay)) + sum(!is.na(fl$arr_delay))
      expect(abs(sum(b$count) - n_obs) < 0.5,
             sprintf(paste("The histograms count %s values, but there are %s recorded delays. Did you filter, or",
                           "use xlim()/scale limits? Those drop data; coord_cartesian() only zooms."),
                     format(sum(b$count), big.mark = ","), format(n_obs, big.mark = ",")))
    }
    paste("ggplot wants long data: one row per value, with a column that says which variable it is.",
          "pivot_longer() is pandas' melt().")
  })

exercise("month-origin", "monthly: delays by origin and month",
  hints = c("group_by(origin, month), then the same summarise() as summarise_carriers().",
            "Expect 3 airports × 12 months = 36 rows.",
            "Columns: origin, month, n_flights, n_departed, median_delay, late_share."),
  function(monthly) {
    cols <- c("origin", "month", "n_flights", "n_departed", "median_delay", "late_share")
    expect_cols(monthly, cols, "monthly")
    w <- .real()$monthly
    expect(nrow(monthly) == 36, sprintf("Expected 36 rows (3 origins × 12 months), got %d.", nrow(monthly)))
    g <- monthly |> dplyr::ungroup() |> dplyr::arrange(origin, month)
    expect(all(g$n_flights == w$n_flights) && all(g$n_departed == w$n_departed),
           "n_flights or n_departed is off: n() counts rows, sum(!is.na(dep_delay)) recorded delays.")
    expect(.same_num(g$median_delay, w$median_delay) && .same_num(g$late_share, w$late_share, 1e-6),
           "median_delay or late_share is off: use na.rm = TRUE / your late_share().")
    top <- w[which.max(w$late_share), ]
    low <- w[which.min(w$late_share), ]
    sprintf(paste("The worst month-airport is %s in %s (%.0f%% late), the best %s in %s (%.0f%%). The medians",
                  "barely move (%g to %g min): late flights live in the tail, not the middle."),
            top$origin, month.name[top$month], 100 * top$late_share,
            low$origin, month.name[low$month], 100 * low$late_share,
            min(w$median_delay), max(w$median_delay))
  })

exercise("month-heatmap", "plot_month_heatmap(monthly)", challenge = TRUE,
  hints = c("geom_tile(aes(x = month, y = origin, fill = late_share)).",
            "A share from 0 up is one-directional: use a sequential scale, e.g. scale_fill_viridis_c() (Notebook 05).",
            "Show every month: scale_x_continuous(breaks = 1:12, labels = month.abb)."),
  function(plot_month_heatmap) {
    p <- plot_month_heatmap(.real()$monthly)
    expect(inherits(p, "ggplot"), "plot_month_heatmap() should return the ggplot object.")
    expect("GeomTile" %in% plot_geoms(p) || "GeomRaster" %in% plot_geoms(p), "Use tiles: geom_tile().")
    b <- plot_built(p, 1)
    expect(nrow(b) == 36, sprintf("Expected 36 tiles (3 origins × 12 months), got %d.", nrow(b)))
    expect(grepl("late_share", .mapped(p, "fill")), "Map the fill colour to late_share.")
    expect(length(unique(b$fill)) > 10, "The tiles should take many colours: use a continuous fill scale.")
    xl <- .panel(p)$x$get_labels()
    expect(length(xl[!is.na(xl)]) == 12, sprintf(paste("The x axis shows %d month labels; show all 12",
                                                       "(breaks = 1:12, labels = month.abb)."), length(xl[!is.na(xl)])))
    expect(!is.null(p$labels$title) && nzchar(p$labels$title), "Give the heatmap a title.")
    "A heatmap of a rate needs a sequential scale and a full grid: every month and airport, even the quiet ones."
  })

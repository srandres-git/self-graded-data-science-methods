# ⚠️ SPOILERS — reference solutions for Module I · 08. Run by verify.py; every check must pass.
Sys.setenv(SELFGRADE_NO_LOG = "1")
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(nycflights13)
})
selfgrade::start("m01/r_intro")

late_share <- function(delay, threshold = 15) {
  stopifnot(is.numeric(delay))
  d <- delay[!is.na(delay)]
  if (length(d) == 0) return(NA_real_)
  mean(d > threshold)
}

summarise_carriers <- function(fl) {
  fl |>
    group_by(carrier) |>
    summarise(n_flights = n(), n_departed = sum(!is.na(dep_delay)),
              median_delay = median(dep_delay, na.rm = TRUE),
              late_share = late_share(dep_delay), .groups = "drop") |>
    arrange(desc(late_share))
}

delay_band <- function(delay) {
  band <- case_when(
    is.na(delay) ~ "not departed",
    delay <= 0 ~ "early or on time",
    delay <= 15 ~ "up to 15 min late",
    .default = "more than 15 min late"
  )
  factor(band, levels = c("early or on time", "up to 15 min late", "more than 15 min late", "not departed"))
}

add_weather <- function(fl, wx) {
  fl |> left_join(wx |> select(origin, time_hour, temp, wind_speed),
                  by = c("origin", "time_hour"), relationship = "many-to-one")
}

missing_dest <- flights |> anti_join(airports, by = c("dest" = "faa"))
unknown_dest <- sort(unique(missing_dest$dest))
n_to_unknown <- nrow(missing_dest)

summarise_by <- function(df, group, value) {
  stopifnot(group %in% names(df), value %in% names(df), is.numeric(df[[value]]))
  df |>
    group_by(.data[[group]]) |>
    summarise(n = n(), n_valid = sum(!is.na(.data[[value]])),
              median = median(.data[[value]], na.rm = TRUE), .groups = "drop")
}

carriers <- summarise_carriers(flights)
p_fixed <- ggplot(carriers, aes(x = carrier, y = late_share)) + geom_col(fill = "steelblue")

plot_late_share <- function(carriers, airlines) {
  carriers |>
    left_join(airlines, by = "carrier", relationship = "one-to-one") |>
    ggplot(aes(x = late_share, y = reorder(name, late_share))) +
    geom_col(fill = "steelblue") +
    labs(title = "ExpressJet's departures were late most often in 2013",
         x = "share of departures more than 15 min late", y = NULL)
}

plot_delay_facets <- function(fl) {
  fl |>
    select(dep_delay, arr_delay) |>
    pivot_longer(everything(), names_to = "kind", values_to = "minutes") |>
    filter(!is.na(minutes)) |>
    ggplot(aes(x = minutes)) +
    geom_histogram(binwidth = 10, boundary = 0) +
    facet_wrap(~ kind, ncol = 1) +
    coord_cartesian(xlim = c(-60, 180)) +
    labs(title = "Departure and arrival delays, NYC 2013", x = "minutes (negative = early)", y = "flights")
}

monthly <- flights |>
  group_by(origin, month) |>
  summarise(n_flights = n(), n_departed = sum(!is.na(dep_delay)),
            median_delay = median(dep_delay, na.rm = TRUE),
            late_share = late_share(dep_delay), .groups = "drop")

plot_month_heatmap <- function(monthly) {
  ggplot(monthly, aes(x = month, y = origin, fill = late_share)) +
    geom_tile(colour = "white") +
    scale_x_continuous(breaks = 1:12, labels = month.abb) +
    scale_fill_viridis_c(name = "share late") +
    labs(title = "Summer and December were the worst months to fly", x = NULL, y = NULL)
}

verify_reference(list(
  "late-share" = check("late-share", late_share),
  "carrier-summary" = check("carrier-summary", summarise_carriers),
  "delay-band" = check("delay-band", delay_band),
  "weather-join" = check("weather-join", add_weather),
  "unknown-dest" = check("unknown-dest", unknown_dest, n_to_unknown),
  "summary-by" = check("summary-by", summarise_by),
  "mapping-vs-setting" = check("mapping-vs-setting", p_fixed),
  "late-share-bars" = check("late-share-bars", plot_late_share),
  "delay-facets" = check("delay-facets", plot_delay_facets),
  "month-origin" = check("month-origin", monthly),
  "month-heatmap" = check("month-heatmap", plot_month_heatmap)
))

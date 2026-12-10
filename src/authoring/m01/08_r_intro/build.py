"""Builder: Module I · 08 — R for Python users (an R notebook)."""
from nbbuild import Notebook

COURSE = "https://github.com/chaffrey8/DMEMCD_2026"

nb = Notebook(
    nb_id="m01/08",
    filename="08_r-for-python-users.ipynb",
    title="R for Python users",
    subtitle="The Module I toolkit, translated: vectors, dplyr and ggplot2 on NYC flights",
    grader="m01/r_intro",
    language="R",
    can_do=["read and write everyday R: vectors, `NA`, factors, functions",
            "translate a pandas pipeline into dplyr",
            "join tables in dplyr with checked keys",
            "build an honest ggplot2 chart layer by layer"],
    builds_on="Notebooks 01–05: the same ideas in pandas and matplotlib. No R experience needed: this notebook "
              "only shows how R says what you already know, and where it behaves differently.",
    effort="≈ 1.5–2 h",
    sources=[f"Diplomado *Métodos Estadísticos y Matemáticos para la Ciencia de Datos* (UNAM, 2026), Module I: "
             f"[the R scripts (`estructuras_tipos`, `ciclos_condicionales_r`, `leer_base`, `visualizacion_datos`) "
             f"and the lab `Laboratorio_R_NYCFlights`]({COURSE})",
             "Wickham, Çetinkaya-Rundel & Grolemund, *R for Data Science*, 2nd ed. (r4ds.hadley.nz)"],
    concept_map=["setup and data", "R in 20 minutes", "dplyr is pandas you already know",
                 "ggplot2, the grammar behind your charts", "mini-project: delays by month and airport"],
)

# ---------------------------------------------------------------------------
nb.md(r"""
## 0 · Setup and data

**Running R notebooks.** Once, in a terminal: `python -m selfgrade setup-r`. It installs the R packages this course needs and registers a Jupyter kernel called **R**. Then open this notebook from `workspace/` and pick the **R** kernel (top right in VS Code). Every code cell in this notebook is R. `python -m selfgrade doctor` tells you what's missing if something doesn't run.

**The data: NYC flights 2013**, from the R package `nycflights13`. It holds every flight that left New York City's three airports in 2013: JFK, LGA (LaGuardia) and EWR (Newark).

| Table | One row is | Key |
|---|---|---|
| `flights` | a scheduled flight: date, carrier, origin, destination, delays in minutes | (none needed here) |
| `airlines` | a carrier: two-letter code → full name | `carrier` |
| `airports` | an airport: FAA (Federal Aviation Administration) code → name, location | `faa` |
| `weather` | one hour at one origin airport: temperature (°F), wind speed (mph), … | `origin` + `time_hour` |

Delays are in minutes. **Negative means early**, and `NA` (R's missing value) means no departure was recorded: the flight was cancelled.

`library(pkg)` is R's `from pkg import *`: it puts the package's functions on the search path. `pkg::f()` calls one function without loading the package, like `pkg.f()`.
""")
nb.code(r"""
suppressPackageStartupMessages({
  library(dplyr)    # data manipulation: the pandas of R
  library(tidyr)    # reshaping (pivot_longer = melt)
  library(ggplot2)  # charts
})
library(nycflights13)  # flights, airlines, airports, weather
selfgrade::start("m01/r_intro")  # check(), hint(), predict(), progress() and the toy data

dim(flights)  # rows, columns
glimpse(flights)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 1 · R in 20 minutes

You know what you want to compute; here's how R spells it.

| Python | R | Note |
|---|---|---|
| `x = np.array([1, 2, 3])` | `x <- c(1, 2, 3)` | `<-` assigns. Everything is a vector: a single number is a vector of length 1 |
| `x[0]` | `x[1]` | indexing **starts at 1** |
| `x[-1]` (the last one) | `x[length(x)]` | in R, `x[-1]` means *everything except the first* |
| `x[x > 2]` | `x[x > 2]` | the same |
| `np.nan`, `None` | `NA` | one missing marker for every type |
| `np.nanmean(x)` | `mean(x, na.rm = TRUE)` | without `na.rm = TRUE`, a single `NA` makes the result `NA` |
| `np.isnan(x)` | `is.na(x)` | `x == NA` is `NA`, never `TRUE` |
| `pd.Categorical` | `factor(x, levels = ...)` | integer codes plus a table of labels |
| `dict` | `list(a = 1, b = "x")` | `l$a` or `l[["a"]]` give the element; `l["a"]` is a smaller list |
| `def f(x, k=15): ...` | `f <- function(x, k = 15) { ... }` | the last value is returned; `return()` is optional |
| `assert` / `raise` | `stopifnot(...)` / `stop("...")` | |
| `np.where(cond, a, b)` | `ifelse(cond, a, b)` | `if` takes exactly one `TRUE`/`FALSE` |
| `help(f)` | `?f` | |

> 🧰 **How the code works:** functions never modify their inputs. R copies an object the moment you change it ("copy-on-modify"), so the `.copy()` habit from pandas isn't needed.

🔮 Predict before you run. Write each answer as an R value, e.g. `c(1, 2)` or `"error"`.

**1.1** What is `c(1, 2, 3, 4, 5, 6) + c(10, 20)`?
""")
nb.learner("recycle-result", r"""
predict("recycle-result", todo)
""")
nb.md(r"""
**1.2** With `x <- c(10, 20, 30, 40)`, what is `x[-1]`?
""")
nb.learner("index-from-one", r"""
predict("index-from-one", todo)
""")
nb.md(r"""
**1.3** `f <- factor(c("10", "5", "20"))`. What does `as.numeric(f)` return?
""")
nb.learner("factor-codes", r"""
predict("factor-codes", todo)
""")
nb.md(r"""
**1.4** What does `if (c(TRUE, FALSE)) "yes"` do: `"yes"`, `"nothing"` or `"error"`?
""")
nb.learner("if-length-two", r"""
predict("if-length-two", todo)
""")
nb.code(r"""
c(1, 2, 3, 4, 5, 6) + c(10, 20)
x <- c(10, 20, 30, 40); x[-1]
f <- factor(c("10", "5", "20")); levels(f); as.numeric(f); as.numeric(as.character(f))
tryCatch(if (c(TRUE, FALSE)) "yes", error = function(e) conditionMessage(e))
""")
nb.md(r"""
### Vectors do the looping

In Python you might loop over a list to test each value. In R, as in NumPy, operations apply to **every element at once**: `x > 15` compares each entry and returns one `TRUE`/`FALSE` per entry. Most "for each value" questions become one line.

With `x <- c(0, 20, NA, 16, 15)`:

| You want | R | Result |
|---|---|---|
| test each entry | `x > 15` | `FALSE TRUE NA TRUE FALSE` |
| which entries are missing | `is.na(x)` | `FALSE FALSE TRUE FALSE FALSE` |
| keep the recorded ones | `x[!is.na(x)]` | `0 20 16 15` |
| how many values | `length(x)` | `5` |
| count the `TRUE`s | `sum(x > 15, na.rm = TRUE)` | `2` |
| share of `TRUE`s | `mean(x > 15, na.rm = TRUE)` | `0.5` |
| the type of the whole vector | `is.numeric(x)`, `class(x)` | `TRUE`, `"numeric"` |

`sum()` and `mean()` treat `TRUE` as 1 and `FALSE` as 0, so `mean(condition)` is **the share of entries where the condition holds**.

> 🧰 **How the code works:**
> - A vector holds **one type**. Mix types and R silently converts everything to the most general one (number → text), so one call, `is.numeric(x)`, checks every entry at once.
> - A lone `NA` is *logical*: `is.numeric(c(NA, NA))` is `FALSE`. A missing number is `NA_real_`.
> - `if (cond) return(value)` leaves a function early, like in Python.
> - Loops exist when you need them: `for (v in x) { ... }`, or `for (i in seq_along(x))` for the positions 1, 2, …, `length(x)`. Whole-vector code is shorter and faster, so it's the R habit.

> ⚠️ `x[x > 15]` keeps an `NA` for every missing entry, because the condition is `NA` there. Drop the missing values first, or filter on `!is.na(x) & x > 15`.
""")
nb.code(r"""
x <- c(0, 20, NA, 16, 15)
x > 15
x[x > 15]                    # the NA sneaks in
x[!is.na(x)]
sum(x > 15, na.rm = TRUE); mean(x > 15, na.rm = TRUE)
is.numeric(x); class(x)
for (v in x[1:2]) print(v * 2)  # a loop, for comparison
""")
nb.md(r"""
🔮 **1.5** What is `class(c(1, "2", 3))`? Answer with a string, e.g. `"numeric"`.
""")
nb.learner("mixed-types", r"""
predict("mixed-types", todo)
""")
nb.md(r"""
🔮 **1.6** `numeric(0)` is a numeric vector with no values, what you get after filtering out everything. What is `mean(numeric(0))`: `NA`, `NaN`, `0` or `"error"`?
""")
nb.learner("empty-mean", r"""
predict("empty-mean", todo)
""")
nb.code(r"""
c(1, "2", 3); class(c(1, "2", 3))
mean(numeric(0))
""")
nb.md(r"""
✍️ **1.7** Write `late_share(delay, threshold = 15)`: the share of delays **strictly above** `threshold`, among the delays that are **not missing**. It should:
- return `NA_real_` (a missing number) when there are no recorded delays
- stop with an error when `delay` isn't numeric

Every piece is in the table above; the comments in the stub give the order.

> ⚠️ Text compares alphabetically in R: `"5" > "15"` is `TRUE`. That's why the type check matters.
""")
nb.learner("late-share", r"""
late_share <- function(delay, threshold = 15) {
  # 1. stop unless delay is numeric
  # 2. keep only the recorded (non-missing) delays
  # 3. none left? return NA_real_ (why not just mean()? see 1.6)
  # 4. the share above threshold
  todo()
}

check("late-share", late_share)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 2 · dplyr is pandas you already know

dplyr gives each operation its own verb. The pipe `|>` passes the table on its left as the first argument of the function on its right, so `df |> filter(a > 1) |> count(b)` reads like method chaining in pandas. Inside a verb, **bare column names** refer to columns: `filter(flights, dep_delay > 60)`, not `flights["dep_delay"]`.

| pandas | dplyr |
|---|---|
| `df[(df.a > 1) & (df.b == "x")]` | `filter(df, a > 1, b == "x")`: commas mean AND; rows where the condition is `NA` are dropped |
| `df[["a", "b"]]` | `select(df, a, b)` |
| `df.assign(c=df.a * 2)` | `mutate(df, c = a * 2)` |
| `df.sort_values("a", ascending=False)` | `arrange(df, desc(a))` |
| `df.groupby("g").agg(n=("x", "size"), m=("x", "median"))` | `df \|> group_by(g) \|> summarise(n = n(), m = median(x, na.rm = TRUE))` |
| `df["g"].value_counts()` | `count(df, g, sort = TRUE)` |
| `df.groupby("g")["x"].transform("mean")` | `df \|> group_by(g) \|> mutate(m = mean(x))` |
| `np.select(conditions, choices, default)` | `case_when(cond1 ~ value1, cond2 ~ value2, .default = value)` |
| `merge(how="left", on=k, validate="many_to_one")` | `left_join(x, y, by = k, relationship = "many-to-one")` |
| `merge(indicator=True)`, keep `left_only` | `anti_join(x, y, by = k)` |
| `pd.melt` | `pivot_longer()` |

A *tibble* is dplyr's data frame: the same thing, but it prints only the first rows and shows each column's type.

> 🧰 **How the code works:**
> - `case_when()` tries the conditions in order, and the first `TRUE` wins. A condition that is `NA` (any comparison with a missing value) counts as not `TRUE`, so a missing value falls through to `.default` unless an earlier `is.na(x) ~ ...` catches it.
> - `by = c("a", "b")` joins on a key of two columns. When the key has a different name in each table, use `by = c("name_in_x" = "name_in_y")`.
""")
nb.code(r"""
flights |>
  filter(origin == "JFK", !is.na(dep_delay)) |>
  mutate(gain = dep_delay - arr_delay) |>        # minutes made up in the air
  group_by(carrier) |>
  summarise(flights = n(), median_gain = median(gain, na.rm = TRUE)) |>
  arrange(desc(flights)) |>
  head(5)
""")
nb.md(r"""
✍️ **2.1** Write `summarise_carriers(fl)`: one row per carrier, with these columns:

| Column | Meaning |
|---|---|
| `carrier` | the carrier's code |
| `n_flights` | all its flights |
| `n_departed` | flights with a recorded `dep_delay` |
| `median_delay` | median departure delay |
| `late_share` | your `late_share()` of `dep_delay` |

Sort the rows by `late_share`, largest first. `toy_flights()` is small enough to check by hand.
""")
nb.code(r"""
toy_flights()
""")
nb.learner("carrier-summary", r"""
summarise_carriers <- function(fl) {
  # your code here
  todo()
}

check("carrier-summary", summarise_carriers)
""")
nb.code(r"""
summarise_carriers(flights)
""")
nb.md(r"""
✍️ **2.2** Write `delay_band(delay)`, which returns a **factor** with these levels, in this order:
- `"early or on time"`: 0 or less
- `"up to 15 min late"`
- `"more than 15 min late"`
- `"not departed"`: `NA`

Use `case_when()`. Then the `count()` below is your delay profile.
""")
nb.learner("delay-band", r"""
delay_band <- function(delay) {
  # your code here
  todo()
}

check("delay-band", delay_band)
""")
nb.code(r"""
flights |> count(band = delay_band(dep_delay)) |> mutate(share = n / sum(n))
""")
nb.md(r"""
✍️ **2.3** Write `add_weather(fl, wx)`, which adds the departure weather to each flight:
- the weather row of the flight's **origin airport at its scheduled hour** (`time_hour`)
- add only `temp` and `wind_speed`
- keep every flight, in its original order
- stop with an error if the weather table's key isn't unique

This is Notebook 01's checked join, in dplyr.
""")
nb.code(r"""
toy_weather()
""")
nb.learner("weather-join", r"""
add_weather <- function(fl, wx) {
  # your code here
  todo()
}

check("weather-join", add_weather)
""")
nb.md(r"""
★ **2.4** Which destinations in `flights` have **no row** in `airports`? Use `anti_join()`; the key is called `dest` in one table and `faa` in the other. Store:
- `unknown_dest`: the codes, sorted
- `n_to_unknown`: how many flights go there
""")
nb.learner("unknown-dest", r"""
unknown_dest <- todo
n_to_unknown <- todo

check("unknown-dest", unknown_dest, n_to_unknown)
""")
nb.md(r"""
★ **2.5** A function that takes **column names as strings**: `summarise_by(df, group, value)` groups `df` by the column named in `group` and returns:
- a first column named after `group`
- `n`: rows
- `n_valid`: non-missing values of `value`
- `median`: the median of `value`

It should stop with an error if either column is missing, or if `value` isn't numeric.

> 🧰 Inside dplyr verbs, `.data[[group]]` refers to the column whose name is stored in `group`.
""")
nb.learner("summary-by", r"""
summarise_by <- function(df, group, value) {
  # your code here
  todo()
}

check("summary-by", summarise_by)
""")
nb.code(r"""
summarise_by(flights, "origin", "arr_delay")
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 3 · ggplot2, the grammar behind your charts

In matplotlib you give drawing commands one by one. In ggplot2 you **describe** the chart, adding one component at a time with `+`:

`ggplot(data, aes(x = ..., y = ..., colour = ...))` + a geometry (`geom_*`) + optional scales, coordinates, facets and labels.

`aes()` (for *aesthetics*) **maps variables** to visual properties: position, colour, fill, size. Every mapped property gets a scale and, if needed, a legend, automatically. A ggplot is an object, drawn when it's printed. A function that returns one is the counterpart of Notebook 05's functions that return an `Axes`.

| matplotlib | ggplot2 |
|---|---|
| `fig, ax = plt.subplots()` | `ggplot(df, aes(x, y))` |
| `ax.bar(x, heights)` | `geom_col()` for given heights; `geom_bar()` *counts rows* |
| `ax.barh(...)` | map the category to `y` |
| `ax.hist(x, bins=...)` | `geom_histogram(binwidth = ...)` |
| `ax.boxplot(...)` | `geom_boxplot()` |
| `ax.scatter(x, y, alpha=0.1)` | `geom_point(alpha = 0.1)` |
| one subplot per group | `facet_wrap(~ group)` |
| `ax.set_ylim(a, b)` | `coord_cartesian(ylim = c(a, b))` (see 3.2) |
| `ax.set_title(...)`, `ax.set_xlabel(...)` | `labs(title = ..., x = ...)` |
| `ax.imshow(...)` heatmap | `geom_tile()` + `scale_fill_viridis_c()` |

> 🧰 **How the code works:** a categorical axis is drawn in the order of the **factor levels** (alphabetical for text), not in the order of the rows, so sorting the table doesn't sort the bars. `reorder(f, x)` returns `f` as a factor whose levels are sorted by `x`, increasing. On a `y` axis the first level sits at the bottom.
""")
nb.md(r"""
🐞 **3.1** A colleague wants steelblue bars of each carrier's late share. Run their code: the bars aren't blue, and there's a legend that says "steelblue".
""")
nb.code(r"""
carriers <- flights |>
  group_by(carrier) |>
  summarise(late_share = mean(dep_delay > 15, na.rm = TRUE))

ggplot(carriers, aes(x = carrier, y = late_share, fill = "steelblue")) +
  geom_col()
""")
nb.md(r"""
Fix it: store the corrected plot in `p_fixed`, then print it in a cell of your own.
""")
nb.learner("mapping-vs-setting", r"""
p_fixed <- todo

check("mapping-vs-setting", p_fixed)
""")
nb.md(r"""
🔮 **3.2** Two ways to "zoom" a box plot of departure delays to the range −30 to 60 minutes:
- `+ ylim(-30, 60)`
- `+ coord_cartesian(ylim = c(-30, 60))`

JFK's true median delay is −1 minute. In the `ylim()` version, is the median line JFK *draws* `"lower"`, `"same"` or `"higher"`?
""")
nb.learner("zoom-boxplot", r"""
predict("zoom-boxplot", todo)
""")
nb.code(r"""
departed <- filter(flights, !is.na(dep_delay))
by_limits <- ggplot(departed, aes(origin, dep_delay)) + geom_boxplot() + ylim(-30, 60)
by_coords <- ggplot(departed, aes(origin, dep_delay)) + geom_boxplot() + coord_cartesian(ylim = c(-30, 60))

medians <- function(p) suppressWarnings(ggplot_build(p))$data[[1]]$middle
data.frame(origin = c("EWR", "JFK", "LGA"), drawn_with_ylim = medians(by_limits),
           drawn_with_coord = medians(by_coords),
           true = tapply(departed$dep_delay, departed$origin, median))
""")
nb.md(r"""
> ✅ **Good practice:** zoom with `coord_cartesian()`. `ylim()`, `xlim()` and `scale_*(limits = ...)` filter the data before any statistic is computed. Read the warning "Removed … rows" as "your chart is computed on less data than you think".

✍️ **3.3** Write `plot_late_share(carriers, airlines)`. Given the output of `summarise_carriers()` and the `airlines` table, it returns horizontal bars of `late_share`:
- one per airline, labelled with its **full name**
- sorted with the largest on top
- with a title and an x-axis label that names the denominator

It's Notebook 05's sorted bar chart, in ggplot2.
""")
nb.learner("late-share-bars", r"""
plot_late_share <- function(carriers, airlines) {
  # your code here
  todo()
}

check("late-share-bars", plot_late_share)
""")
nb.code(r"""
plot_late_share(summarise_carriers(flights), airlines)
""")
nb.md(r"""
★ **3.4** Write `plot_delay_facets(fl)`: histograms of `dep_delay` and `arr_delay`, one panel each, zoomed to −60…180 minutes **without dropping any data**.

ggplot wants **long** data: reshape the two columns into one with `pivot_longer()`, then facet by the column that says which delay it is.
""")
nb.learner("delay-facets", r"""
plot_delay_facets <- function(fl) {
  # your code here
  todo()
}

check("delay-facets", plot_delay_facets)
""")
nb.code(r"""
plot_delay_facets(flights)
""")

# ---------------------------------------------------------------------------
nb.md(r"""
## 4 · Mini-project: delays by month and airport

Does the airport matter, or the season? Build the table, draw it, and read it.

✍️ **4.1** Build `monthly`: one row per origin and month, with:
- `origin`, `month`
- `n_flights`, `n_departed`
- `median_delay`, `late_share`

The definitions are the same as in 2.1.
""")
nb.learner("month-origin", r"""
monthly <- todo

check("month-origin", monthly)
""")
nb.md(r"""
★ **4.2** Write `plot_month_heatmap(monthly)`, a heatmap of `late_share`:
- months on x (all 12 labelled) and airports on y
- a sequential colour scale
- a title that states the finding

Notebook 05 covers why the scale should be sequential.
""")
nb.learner("month-heatmap", r"""
plot_month_heatmap <- function(monthly) {
  # your code here
  todo()
}

check("month-heatmap", plot_month_heatmap)
""")
nb.code(r"""
flights |>
  group_by(origin, month) |>
  summarise(late_share = late_share(dep_delay), .groups = "drop") |>
  plot_month_heatmap()
""")
nb.md(r"""
💬 **4.3** In three or four sentences:
- Which matters more for the chance of a late departure, the airport or the month?
- Why does `median_delay` barely change while `late_share` does?
- What would you check before blaming EWR? (Think of Notebook 04's confounders.)
""")
nb.answer("month-origin-read")

# ---------------------------------------------------------------------------
nb.md(r"""
## Wrap-up

💬 Answer briefly, in your own words.

1. Name two things R does *silently* that Python would refuse or do differently, and the habit that protects you from each.
2. In ggplot2, what's the difference between **mapping** and **setting** a colour, and between **zooming** and **filtering** an axis?
""")
nb.answer("wrap-up", "> Your answers:")
nb.code(r"""
progress()
""")
nb.md(r"""
**Next:** Module II, unsupervised learning, in R: the methods are new, and this notebook's toolkit is all you need to start. If you use Claude Code with this repository, `/tutor review m01/08` reads your notebook and gives you feedback.
""")

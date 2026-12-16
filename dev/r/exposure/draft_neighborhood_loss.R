## DRAFT / EXPERIMENTAL. Share of buildings lost per neighbourhood (grid cell) vs
## average density and separation: a binomial-type model instead of one row per house.
##   Rscript dev/r/exposure/draft_neighborhood_loss.R  (after 01_build_table.R)
##
## Neighbours' outcomes are not predictors here; spread between houses is part of
## the response. "Fire present" = cells with at least one loss.
##
## Open issues:
##  - Losses within a cell are not independent, hence quasi-binomial fits and
##    block-resampled intervals.
##  - Cell averages of SD and SS can be strongly correlated; check cor_SD_SS
##    before reading their effects separately.
##  - Location confounding remains. Wind and weather could help at this scale.

source("dev/r/exposure/functions.R")

# ── Settings ─────────────────────────────────────────────────────────────────

OUTCOME   <- 4                    # lowest DINS severity counted as a loss (1-4)
CELLS     <- c(150, 300, 500)     # cell size (m); must divide 1500 so cells nest in blocks
MIN_N     <- 5                    # fewest labelled buildings per cell
LOSS_ONLY <- TRUE                 # TRUE = only cells with at least one loss
SD_VARS   <- c("SD_50", "SD_100") # each is fitted in turn
TERRAIN   <- c("elevation", "I(elevation^2)", "slope", "north", "east")
EXTRA     <- c()                  # e.g. "mean_wind_vel": cell averages added to every model

# ── Run ──────────────────────────────────────────────────────────────────────

BLOCK <- 1500
stopifnot(all(BLOCK %% CELLS == 0))
OUT <- "dev/r/_out/exposure"; dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
dat <- read_csv(TABLE, show_col_types = FALSE) |> mutate(y = severity >= OUTCOME)
vars <- c(SD_VARS, "log_SS", "elevation", "slope", "north", "east", EXTRA)
dat  <- dat[complete.cases(dat[, vars]), ]

## Folds of whole blocks, per fire.
set.seed(SEED)
blocks <- distinct(dat, fire, block) |> group_by(fire) |>
  mutate(cell_fold = sample(rep_len(1:8, n()))) |> ungroup()

fit <- function(x, d) suppressWarnings(
  glm(reformulate(x, "cbind(lost, n - lost)"), quasibinomial(), d))

## Held-out R2 for the share lost, weighted by buildings, relative to predicting
## the training folds' overall loss rate.
heldout_r2 <- function(x, d) {
  p <- p0 <- numeric(nrow(d))
  for (k in unique(d$cell_fold)) {
    i <- d$cell_fold == k
    p[i]  <- predict(fit(x, d[!i, ]), d[i, ], type = "response")
    p0[i] <- sum(d$lost[!i]) / sum(d$n[!i])
  }
  s <- d$lost / d$n
  1 - sum(d$n * (s - p)^2) / sum(d$n * (s - p0)^2)
}

grid <- expand.grid(sd_var = SD_VARS, cell_m = CELLS, fire = unique(dat$fire), stringsAsFactors = FALSE)
res <- bind_rows(lapply(seq_len(nrow(grid)), function(i) {
  G <- grid[i, ]
  d <- dat |> filter(fire == G$fire) |>
    group_by(fire, block, gx = cent_x %/% G$cell_m, gy = cent_y %/% G$cell_m) |>
    summarise(n = n(), lost = sum(y), across(all_of(vars), mean), .groups = "drop") |>
    filter(n >= MIN_N, !LOSS_ONLY | lost > 0) |>
    mutate(across(all_of(setdiff(vars, c("north", "east"))), \(v) (v - mean(v)) / sd(v))) |>
    left_join(blocks, by = c("fire", "block"))
  base <- c(TERRAIN, EXTRA); full <- c(G$sd_var, "log_SS", base)
  m <- fit(full, d); t <- c(G$sd_var, "log_SS")
  g <- split(seq_len(nrow(d)), d$block); set.seed(SEED)
  b <- replicate(300, coef(fit(full, d[unlist(g[sample(length(g), replace = TRUE)]), ]))[t])
  q <- apply(b, 1, quantile, c(.025, .975), na.rm = TRUE)
  tibble(G, cells = nrow(d), dispersion = summary(m)$dispersion, cor_SD_SS = cor(d[[t[1]]], d$log_SS),
         SD = coef(m)[[t[1]]], SD_lo = q[1, 1], SD_hi = q[2, 1],
         SS = coef(m)[[t[2]]], SS_lo = q[1, 2], SS_hi = q[2, 2],
         r2_terrain = heldout_r2(base, d), r2_with_ssdd = heldout_r2(full, d))
}))
write_csv(res, file.path(OUT, "neighborhood_loss.csv"))
print(as.data.frame(mutate(res, across(where(is.double), \(v) round(v, 2)))), row.names = FALSE)

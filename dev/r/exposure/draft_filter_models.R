## DRAFT / EXPERIMENTAL. Building-level loss vs density (SD) and separation (SS),
## keeping only buildings with another loss nearby.
##   Rscript dev/r/exposure/draft_filter_models.R      (after 01_build_table.R)
##
## Each fire is fitted separately. FILTERS is how near another loss must be; it is
## separate from the 50 / 100 m density radius.
##
## Open issues:
##  - The filter uses outcomes, and dense areas are likelier to have a loss nearby,
##    so tight filters also select on density. Not yet checked by simulation.
##  - Rows missing any variable in MODELS are dropped from every model.
##  - Associations only: dense areas may also have been in the fire's path.

source("dev/r/exposure/functions.R")
suppressPackageStartupMessages({library(ranger); library(splines); library(parallel)})
CORES <- as.integer(Sys.getenv("SSDD_CORES", detectCores()))

# ── Settings ─────────────────────────────────────────────────────────────────

OUTCOME  <- 4                  # lowest DINS severity counted as a loss: 1 any damage ... 4 destroyed
EXPOSURE <- "dist_destroyed_m" # or "dist_damaged_m"
FILTERS  <- c(Inf, 100, 50)    # filter radius (m); Inf = no filter

TERRAIN <- c("elevation", "slope", "north", "east")
MODELS  <- list(
  terrain = TERRAIN,
  ssdd_50  = c(TERRAIN, "SD_50",  "log_SS"),
  ssdd_100 = c(TERRAIN, "SD_100", "log_SS")
  ## e.g. ssdd_50_wind = c(TERRAIN, "SD_50", "log_SS", "mean_wind_vel")
)
REPORT <- c("SD_50", "SD_100", "log_SS", "mean_wind_vel")  # terms to report effects for

# ── Helpers ──────────────────────────────────────────────────────────────────

## Logistic formula: elevation and slope are curved, everything else linear.
logit_formula <- function(x) {
  curved <- c(elevation = "ns(elevation, 3)", slope = "ns(slope, 2)")
  reformulate(ifelse(x %in% names(curved), curved[x], x), "y")
}
logit <- function(x, d) suppressWarnings(glm(logit_formula(x), binomial(), d))

auc <- function(truth, pred) {
  r <- rank(pred); p <- sum(truth == 1); q <- sum(truth == 0)
  if (p == 0 || q == 0) return(NA_real_)
  (sum(r[truth == 1]) - p * (p + 1) / 2) / p / q
}

## Log odds ratio per 1 SD of each term, with a 95% interval from resampling
## whole spatial blocks. `d` is one fire, already filtered.
effects <- function(d, x, terms, B = 200) {
  b0 <- coef(logit(x, d))[terms]
  g  <- split(seq_len(nrow(d)), d$block); set.seed(SEED)
  draws <- lapply(seq_len(B), \(i) unlist(g[sample(length(g), replace = TRUE)], use.names = FALSE))
  b <- matrix(unlist(mclapply(draws, \(i) coef(logit(x, d[i, ]))[terms], mc.cores = CORES)),
              nrow = length(terms))
  tibble(term = terms, log_or = b0, lo = apply(b, 1, quantile, .025, na.rm = TRUE),
         hi = apply(b, 1, quantile, .975, na.rm = TRUE), odds_ratio = exp(b0))
}

## Held-out AUC, averaged over spatial folds, for logistic regression and a
## random forest on the same predictors. `d` is one fire, already filtered.
heldout_auc <- function(d, x) {
  a <- mclapply(sort(unique(d$fold)), function(k) {
    tr <- d[d$fold != k, ]; te <- d[d$fold == k, ]
    rf <- ranger(x = tr[, x], y = factor(tr$y, levels = 0:1), probability = TRUE,
                 num.trees = 300, min.node.size = 50, seed = SEED, num.threads = 1,
                 oob.error = FALSE, verbose = FALSE)
    c(auc(te$y, suppressWarnings(predict(logit(x, tr), te))),
      auc(te$y, predict(rf, te[, x], num.threads = 1)$predictions[, "1"]))
  }, mc.cores = CORES)
  m <- rowMeans(do.call(cbind, a), na.rm = TRUE)
  tibble(auc_logistic = m[1], auc_rf = m[2])
}

# ── Run ──────────────────────────────────────────────────────────────────────

OUT <- "dev/r/_out/exposure"; dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

dat <- read_csv(TABLE, show_col_types = FALSE)
dat$y <- as.integer(dat$severity >= OUTCOME)
use <- complete.cases(dat[, unique(unlist(MODELS))])
message(sprintf("using %d of %d buildings (complete for every model)", sum(use), nrow(dat)))
dat <- dat[use, ]

## Standardise within fire, before filtering, so effects compare across filters.
for (v in intersect(REPORT, unlist(MODELS)))
  dat[[v]] <- ave(dat[[v]], dat$fire, FUN = \(z) (z - mean(z)) / sd(z))

grid <- expand.grid(model = names(MODELS), filter_m = FILTERS, fire = unique(dat$fire),
                    stringsAsFactors = FALSE)
run <- lapply(seq_len(nrow(grid)), function(i) {
  G <- grid[i, ]; x <- MODELS[[G$model]]
  d <- dat[dat$fire == G$fire & dat[[EXPOSURE]] <= G$filter_m, ]
  id <- tibble(fire = G$fire, filter_m = G$filter_m, model = G$model, n = nrow(d), loss_rate = mean(d$y))
  terms <- intersect(x, REPORT)
  list(auc = bind_cols(id, heldout_auc(d, x)),
       eff = if (length(terms)) bind_cols(id, effects(d, x, terms)))
})
for (part in c("eff", "auc")) {
  tab <- bind_rows(lapply(run, `[[`, part))
  write_csv(tab, file.path(OUT, c(eff = "effects.csv", auc = "heldout_auc.csv")[[part]]))
  print(as.data.frame(mutate(tab, across(where(is.double) & !filter_m, \(v) round(v, 3)))), row.names = FALSE)
}

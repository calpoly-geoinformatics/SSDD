## Helpers for building the LA analysis table (01_build_table.R).

suppressPackageStartupMessages({
  library(dplyr); library(readr); library(sf); library(blockCV); library(FNN)
})

PROCESSED <- "_data/processed"
TABLE     <- file.path(PROCESSED, "exposure", "la_analysis_table.csv")
EPSG      <- 32611L
SEED      <- 7291L

## DINS damage as an ordered score.
SEVERITY <- c("No Damage" = 0, "Affected (1-9%)" = 1, "Minor (10-25%)" = 2,
              "Major (26-50%)" = 3, "Destroyed (>50%)" = 4)

sweep_metrics <- function(fire, r_D) {
  run <- sprintf("%s_rD%d", fire, r_D)
  read_csv(file.path(PROCESSED, "sweep", run, paste0(run, "_metrics.csv")),
           show_col_types = FALSE)
}

## Centroid distance (m) from each building to the nearest OTHER flagged one.
nearest_other <- function(xy, flag) {
  nn <- get.knnx(xy[flag, ], xy, k = 2)$nn.dist
  ifelse(flag, nn[, 2], nn[, 1])
}

## Left-join covariates from a CSV keyed by `key` ("ssdd_id" or "UID").
add_covariates <- function(d, path, cols, key = "ssdd_id") {
  x <- read_csv(path, show_col_types = FALSE)[, c(key, cols)]
  if (anyDuplicated(x[[key]])) stop("duplicate ", key, " in ", path)
  clash <- intersect(cols, names(d))
  if (length(clash)) stop("column(s) already present: ", paste(clash, collapse = ", "))
  out <- left_join(d, x, by = key, na_matches = "never")
  message(sprintf("  + %s: %.0f%% of buildings covered", paste(cols, collapse = ", "),
                  100 * mean(complete.cases(out[, cols]))))
  out
}

## Spatial-block folds, built separately within each fire.
add_folds <- function(d, k = 10, block_m = 1500) {
  d$fold <- NA_integer_
  for (f in unique(d$fire)) {
    i <- which(d$fire == f)
    s <- st_as_sf(d[i, ], coords = c("cent_x", "cent_y"), crs = EPSG)
    d$fold[i] <- cv_spatial(s, k = k, size = block_m, selection = "random",
                            iteration = 50, seed = SEED, progress = FALSE,
                            plot = FALSE, report = FALSE)$folds_ids
  }
  d$block <- paste(d$fire, d$cent_x %/% block_m, d$cent_y %/% block_m)
  d
}

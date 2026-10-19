## 05_ssdd_lofo_fixed_rD50.R
##
## Fixed-choice leave-one-fire-out SSDD random forest:
##   Eaton -> Palisades
##   Palisades -> Eaton


# rD50 SSDD metrics + terrain + observed damage
# -> train random forest on one fire
# -> predict damage in the other fire
# -> calculate AUC
suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(sf)
  library(ranger)
  library(yardstick)
  library(ggplot2)
})

# ── Configuration ─────────────────────────────────────────────────────────────

PROCESSED <- "_data/processed"
OUT_DIR   <- "dev/r/_out"
FIRES     <- c("eaton", "palisades")
# coordinate system so distance measured in meters
EPSG      <- 32611L
SEED      <- 7291L

# predicting from SD, SS, elevation, slope, aspect
SD_COL  <- "SD_uniform_root_area"
SS_COL  <- "SS_flat"
TERRAIN <- c("elevation", "slope", "aspect")
FEATS   <- c("SD", "SS", TERRAIN)

# output folder creation
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# ── Read fixed rD50 SSDD metrics ──────────────────────────────────────────────

# example for eaton _data/processed/sweep/eaton_rD50_metrics.csv
read_metrics <- function(fire_name) {
  path <- file.path(
    PROCESSED, "sweep",
    sprintf("%s_rD50", fire_name),
    sprintf("%s_rD50_metrics.csv", fire_name)
  )

  read_csv(path, show_col_types = FALSE) |>
    filter(!is.na(DAMAGE)) |>
    transmute(
      fire = fire_name, ssdd_id, cent_x, cent_y, DAMAGE,
      SD = .data[[SD_COL]],
      SS = .data[[SS_COL]]
    )
}

ssdd <- bind_rows(lapply(FIRES, read_metrics))

# ── Join terrain controls ─────────────────────────────────────────────────────

join_terrain <- function(fire_name) {
  cov_path <- file.path(
    PROCESSED, fire_name, "covariates",
    sprintf("%s_burned_struc_model_inputs.csv", fire_name)
  )
# covariate table including terrain
  cov <- read_csv(cov_path, show_col_types = FALSE)
# SSDD buildings for th eone fire currently being processed 
   ref <- ssdd |> filter(fire == fire_name)

  ref_sf <- st_as_sf(ref, coords = c("cent_x", "cent_y"),
                     crs = EPSG, remove = FALSE)
  cov_sf <- st_as_sf(cov, coords = c("utm_x", "utm_y"), crs = EPSG)

  nn <- st_nearest_feature(ref_sf, cov_sf)
  dst <- as.numeric(st_distance(ref_sf, cov_sf[nn, ], by_element = TRUE))
  # quality check to prevent accidentally attaching terrain from a nearby but different building
  keep <- dst <= 5

# adds three terrain columns to SSDD data
  bind_cols(ref[keep, ], cov[nn[keep], TERRAIN]) |>
    mutate(destroyed = as.integer(DAMAGE == "Destroyed (>50%)"))
}

dat <- bind_rows(lapply(FIRES, join_terrain)) |>
  filter(if_all(all_of(c("destroyed", FEATS)), \(x) !is.na(x)))

message(sprintf(
  "[lofo] %d matched structures: Eaton=%d, Palisades=%d",
  nrow(dat),
  sum(dat$fire == "eaton"),
  sum(dat$fire == "palisades")
))

# ── Fit on one fire, predict the other ─────────────────────────────────────────

fit_lofo <- function(train_fire, test_fire) {
  train <- dat |> filter(fire == train_fire)
  test  <- dat |> filter(fire == test_fire)

  rf <- ranger(
    x = train[, FEATS, drop = FALSE],
    y = factor(train$destroyed, levels = c(0L, 1L)),
    probability = TRUE,
    num.trees = 500,
    seed = SEED
  )

  test |>
    transmute(
      train_fire,
      test_fire,
      ssdd_id,
      truth = destroyed,
      p_destroyed = predict(rf, test[, FEATS, drop = FALSE])$predictions[, "1"]
    )
}

predictions <- bind_rows(
  fit_lofo("eaton", "palisades"),
  fit_lofo("palisades", "eaton")
)

auc_of <- function(truth, probability) {
  roc_auc_vec(
    factor(truth, levels = c(0L, 1L)),
    probability,
    event_level = "second"
  )
}

results <- predictions |>
  group_by(train_fire, test_fire) |>
  summarise(
    n = n(),
    destroyed = sum(truth),
    auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  )

write_csv(predictions, file.path(OUT_DIR, "lofo_ssdd_predictions.csv"))
write_csv(results, file.path(OUT_DIR, "lofo_ssdd_results.csv"))

print(results)

# ── ROC figure ────────────────────────────────────────────────────────────────

roc_df <- predictions |>
  mutate(truth_f = factor(truth, levels = c(0L, 1L))) |>
  group_by(train_fire, test_fire) |>
  roc_curve(truth_f, p_destroyed, event_level = "second") |>
  ungroup() |>
  mutate(direction = paste0("Train ", tools::toTitleCase(train_fire),
                            " → Predict ", tools::toTitleCase(test_fire)))

p <- ggplot(roc_df, aes(1 - specificity, sensitivity, color = direction)) +
  geom_abline(linetype = "dashed", color = "grey60") +
  geom_path(linewidth = 1) +
  coord_equal() +
  labs(
    title = "Cross-fire SSDD prediction",
    subtitle = "Fixed rD = 50 m; SSDD + terrain random forest",
    x = "1 - specificity",
    y = "sensitivity",
    color = NULL
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(OUT_DIR, "fig_lofo_ssdd_roc.png"),
  p, width = 7, height = 6, dpi = 150
)

message(sprintf("\nWrote LOFO results to %s/\n", OUT_DIR))

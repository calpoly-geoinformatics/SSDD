## 09_ssdd_only_pooled_spatial_cv_3fold.R
##
## Pooled SSDD-only spatial cross-validation across all fires.
##
## For each fold:
##   - Test data = one spatial block from every fire.
##   - Training data = all remaining blocks from every fire.
##
## The model therefore sees each fire during training, unlike LOFO.

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(sf)
  library(blockCV)
  library(ranger)
  library(yardstick)
  library(ggplot2)
})

# ── Configuration ─────────────────────────────────────────────────────────────

PROCESSED <- "_data/processed"
OUT_DIR   <- "dev/r/_out"

FIRES <- c(
  "eaton", "palisades", "mountain",
  "airport", "bobcat", "borel", "mckinney", "mill", "park", "river"
)

EPSG     <- 32611L
N_FOLDS  <- 3L
CV_BLOCK <- 1500
SEED     <- 7291L

SD_COL <- "SD_uniform_root_area"
SS_COL <- "SS_flat"
FEATS  <- c("SD", "SS")

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
set.seed(SEED)

# ── Read fixed-rD50 SSDD data ─────────────────────────────────────────────────

read_metrics <- function(fire_name) {
  path <- file.path(
    PROCESSED, "sweep",
    sprintf("%s_rD50", fire_name),
    sprintf("%s_rD50_metrics.csv", fire_name)
  )

  read_csv(path, show_col_types = FALSE) |>
    filter(!is.na(DAMAGE)) |>
    transmute(
      fire = fire_name,
      ssdd_id,
      cent_x,
      cent_y,
      DAMAGE,
      SD = .data[[SD_COL]],
      SS = .data[[SS_COL]],
      destroyed = as.integer(DAMAGE == "Destroyed (>50%)")
    ) |>
    filter(if_all(all_of(c("destroyed", FEATS)), \(x) !is.na(x)))
}

dat <- bind_rows(lapply(FIRES, read_metrics))

# ── Create spatial folds separately within each fire ──────────────────────────

assign_spatial_folds <- function(fire_name) {
  df <- dat |> filter(fire == fire_name)

  df_sf <- st_as_sf(
    df,
    coords = c("cent_x", "cent_y"),
    crs = EPSG,
    remove = FALSE
  )

  folds <- cv_spatial(
    x = df_sf,
    k = N_FOLDS,
    size = CV_BLOCK,
    selection = "random",
    iteration = 50,
    seed = SEED,
    progress = FALSE,
    plot = FALSE,
    report = FALSE
  )

  df$fold <- folds$folds_ids

  message(sprintf(
    "[pooled CV] %s: %d structures across %d spatial folds",
    fire_name, nrow(df), length(unique(df$fold))
  ))

  df
}

# This keeps all fires in one modeling table,
# but ensures each fire contributes spatially held-out blocks.
pooled_dat <- bind_rows(lapply(FIRES, assign_spatial_folds))

# ── Helpers ───────────────────────────────────────────────────────────────────

auc_of <- function(truth, probability) {
  if (length(unique(truth)) < 2L) return(NA_real_)

  roc_auc_vec(
    factor(truth, levels = c(0L, 1L)),
    probability,
    event_level = "second"
  )
}

# ── Fit one pooled RF per spatial fold ─────────────────────────────────────────

fit_pooled_fold <- function(k) {
  # Training contains the other two spatial folds from every fire.
  train <- pooled_dat |> filter(fold != k)

  # Test contains one held-out block from every fire.
  test <- pooled_dat |> filter(fold == k)

  rf <- ranger(
    x = train[, FEATS, drop = FALSE],
    y = factor(train$destroyed, levels = c(0L, 1L)),
    probability = TRUE,
    num.trees = 500,
    seed = SEED
  )

  test |>
    transmute(
      fire,
      fold = k,
      ssdd_id,
      truth = destroyed,
      p_destroyed = predict(
        rf,
        test[, FEATS, drop = FALSE]
      )$predictions[, "1"]
    )
}

predictions <- bind_rows(
  lapply(sort(unique(pooled_dat$fold)), fit_pooled_fold)
)

# ── Summarise pooled and per-fire performance ─────────────────────────────────

overall_result <- tibble(
  evaluation = "Pooled spatial CV across all fires",
  n = nrow(predictions),
  destroyed = sum(predictions$truth),
  auc = auc_of(predictions$truth, predictions$p_destroyed)
)

per_fold <- predictions |>
  group_by(fold) |>
  summarise(
    n = n(),
    destroyed = sum(truth),
    auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  )

per_fire <- predictions |>
  group_by(fire) |>
  summarise(
    n = n(),
    destroyed = sum(truth),
    pooled_spatial_cv_auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  )

print(overall_result)
print(per_fire)

# ── Compare pooled spatial CV with LOFO ───────────────────────────────────────

lofo_path <- file.path(OUT_DIR, "ssdd_only_lofo_results.csv")

if (!file.exists(lofo_path)) {
  stop("Missing LOFO results. Run 06_ssdd_only_lofo_rD50.R first.")
}

lofo_results <- read_csv(lofo_path, show_col_types = FALSE) |>
  select(fire = test_fire, lofo_auc = auc)

comparison <- per_fire |>
  left_join(lofo_results, by = "fire") |>
  mutate(
    auc_difference = pooled_spatial_cv_auc - lofo_auc
  ) |>
  arrange(desc(auc_difference))

print(comparison)

# ── Save results ──────────────────────────────────────────────────────────────

write_csv(
  predictions,
  file.path(OUT_DIR, "pooled_spatial_cv_3fold_predictions.csv")
)

write_csv(
  overall_result,
  file.path(OUT_DIR, "pooled_spatial_cv_3fold_overall_result.csv")
)

write_csv(
  per_fold,
  file.path(OUT_DIR, "pooled_spatial_cv_3fold_fold_results.csv")
)

write_csv(
  per_fire,
  file.path(OUT_DIR, "pooled_spatial_cv_3fold_per_fire_results.csv")
)

write_csv(
  comparison,
  file.path(OUT_DIR, "pooled_spatial_cv_3fold_vs_lofo.csv")
)

# ── Figures ───────────────────────────────────────────────────────────────────

# Per-fire ROC curves: all are predicted by pooled models.
roc_df <- predictions |>
  mutate(truth_f = factor(truth, levels = c(0L, 1L))) |>
  group_by(fire) |>
  roc_curve(truth_f, p_destroyed, event_level = "second") |>
  ungroup()

p_roc <- ggplot(roc_df, aes(1 - specificity, sensitivity)) +
  geom_abline(linetype = "dashed", color = "grey60") +
  geom_path(color = "#2166ac", linewidth = 0.8) +
  coord_equal() +
  facet_wrap(~ fire) +
  labs(
    title = "Pooled spatial cross-validation: SSDD only",
    subtitle = "All fires pooled for training; one spatial block per fire held out",
    x = "1 - specificity",
    y = "sensitivity"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(OUT_DIR, "fig_pooled_spatial_cv_3fold_roc.png"),
  p_roc,
  width = 10,
  height = 7,
  dpi = 150
)

# Per-fire comparison: pooled spatial CV versus LOFO.
p_compare <- ggplot(
  comparison,
  aes(y = reorder(fire, auc_difference))
) +
  geom_segment(
    aes(
      x = lofo_auc,
      xend = pooled_spatial_cv_auc,
      yend = reorder(fire, auc_difference)
    ),
    color = "grey70",
    linewidth = 0.8
  ) +
  geom_point(aes(x = lofo_auc, color = "LOFO"), size = 2.5) +
  geom_point(
    aes(x = pooled_spatial_cv_auc, color = "Pooled spatial CV"),
    size = 2.5
  ) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "grey50") +
  scale_color_manual(
    values = c(
      "LOFO" = "#b2182b",
      "Pooled spatial CV" = "#2166ac"
    ),
    name = NULL
  ) +
  labs(
    title = "Pooled spatial CV versus LOFO",
    subtitle = "Blue = held-out spatial blocks within known fires; red = entirely unseen fire",
    x = "AUC",
    y = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

ggsave(
  file.path(OUT_DIR, "fig_pooled_spatial_cv_3fold_vs_lofo.png"),
  p_compare,
  width = 8,
  height = 6,
  dpi = 150
)

message(sprintf(
  "\nWrote pooled spatial-CV outputs to %s/\n",
  OUT_DIR
))
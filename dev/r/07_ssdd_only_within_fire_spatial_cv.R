## 07_ssdd_only_within_fire_spatial_cv.R
##
## SSDD-only within-fire spatial cross-validation.
##
## For each fire separately:
##   1. Divide its structures into 5 spatially separated folds.
##   2. Train on 4 folds from that same fire.
##   3. Predict the held-out fold.
##   4. Repeat until every structure has an out-of-fold prediction.
##
## This is the within-fire counterpart to 06_ssdd_only_lofo_rD50.R.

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
  "eaton", "palisades", "mountain", "airport", "bobcat", "borel", "mckinney", "mill", "park", "river"
)

EPSG     <- 32611L
N_FOLDS  <- 5L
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

# ── Helpers ───────────────────────────────────────────────────────────────────
auc_of <- function(truth, probability) {
  if (length(unique(truth)) < 2L) return(NA_real_)

  roc_auc_vec(
    factor(truth, levels = c(0L, 1L)),
    probability,
    event_level = "second"
  )
}

# ── Spatial CV within one fire ────────────────────────────────────────────────

cv_one_fire <- function(fire_name) {
  df <- dat |> filter(fire == fire_name)

  # Make spatial blocks using building centroid coordinates.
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
    "[within-fire CV] %s: %d structures across %d spatial folds",
    fire_name, nrow(df), length(unique(df$fold))
  ))

  # Fit one RF per held-out spatial fold.
  bind_rows(lapply(sort(unique(df$fold)), function(k) {
    train <- df |> filter(fold != k)
    test  <- df |> filter(fold == k)

    # A classification RF requires both outcome classes in training data.
    if (length(unique(train$destroyed)) < 2L) {
      stop(sprintf(
        "%s fold %d has only one damage class in training data.",
        fire_name, k
      ))
    }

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
  }))
}

# Run spatial CV separately for every fire.
predictions <- bind_rows(lapply(FIRES, cv_one_fire))

# ── Summarise within-fire spatial CV ──────────────────────────────────────────

per_fold <- predictions |>
  group_by(fire, fold) |>
  summarise(
    n = n(),
    auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  )
# creates one AUC per fold per fire
within_results <- predictions |>
  group_by(fire) |>
  summarise(
    n = n(),
    destroyed = sum(truth),
    # pools all out of fold predictions for that fire and calculates overall AUC
    spatial_cv_auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  ) |>
  left_join(
    per_fold |>
      group_by(fire) |>
      summarise(
        # average across 5 folds
        fold_auc_mean = mean(auc, na.rm = TRUE),
        fold_auc_sd = sd(auc, na.rm = TRUE),
        .groups = "drop"
      ),
    by = "fire"
  )

# ── Compare directly with LOFO results ────────────────────────────────────────

lofo_path <- file.path(OUT_DIR, "ssdd_only_lofo_results.csv")

if (!file.exists(lofo_path)) {
  stop("Missing LOFO results. Run 06_ssdd_only_lofo_rD50.R first.")
}

lofo_results <- read_csv(lofo_path, show_col_types = FALSE) |>
  select(fire = test_fire, lofo_auc = auc)

comparison <- within_results |>
  left_join(lofo_results, by = "fire") |>
  mutate(
    # Difference metric
    auc_difference = spatial_cv_auc - lofo_auc
  ) |>
  arrange(desc(auc_difference))

print(comparison)

write_csv(
  predictions,
  file.path(OUT_DIR, "within_fire_spatial_cv_predictions.csv")
)

write_csv(
  per_fold,
  file.path(OUT_DIR, "within_fire_spatial_cv_fold_results.csv")
)

write_csv(
  comparison,
  file.path(OUT_DIR, "within_fire_spatial_cv_vs_lofo.csv")
)

# saved files: 
# within_fire_spatial_cv_predictions.csv
# within_fire_spatial_cv_fold_results.csv
# within_fire_spatial_cv_vs_lofo.csv

# ── Figures ───────────────────────────────────────────────────────────────────

# Per-fire ROC curves from spatial CV predictions.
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
    title = "Within-fire spatial cross-validation: SSDD only",
    subtitle = "Five spatial folds per fire; fixed rD = 50 m",
    x = "1 - specificity",
    y = "sensitivity"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(OUT_DIR, "fig_within_fire_spatial_cv_roc.png"),
  p_roc,
  width = 10,
  height = 7,
  dpi = 150
)

# Direct AUC comparison: within-fire spatial CV versus LOFO.
p_compare <- ggplot(
  comparison,
  aes(y = reorder(fire, auc_difference))
) +
  geom_segment(
    aes(x = lofo_auc, xend = spatial_cv_auc,
        yend = reorder(fire, auc_difference)),
    color = "grey70",
    linewidth = 0.8
  ) +
  geom_point(aes(x = lofo_auc, color = "LOFO"), size = 2.5) +
  geom_point(aes(x = spatial_cv_auc, color = "Within-fire spatial CV"), size = 2.5) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "grey50") +
  scale_color_manual(
    values = c(
      "LOFO" = "#b2182b",
      "Within-fire spatial CV" = "#2166ac"
    ),
    name = NULL
  ) +
  labs(
    title = "Does spatial CV outperform cross-fire transfer?",
    subtitle = "Blue = spatially held-out blocks within the same fire; red = held-out whole fire",
    x = "AUC",
    y = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

ggsave(
  file.path(OUT_DIR, "fig_within_fire_vs_lofo_auc.png"),
  p_compare,
  width = 8,
  height = 6,
  dpi = 150
)

message(sprintf(
  "\nWrote within-fire spatial CV outputs to %s/\n",
  OUT_DIR
))
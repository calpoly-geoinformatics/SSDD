## 06_ssdd_only_lofo_rD50.R
##
## SSDD-only leave-one-fire-out random forest.
## For each fire: train on every other fire, then predict the held-out fire.

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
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

SEED   <- 7291L
SD_COL <- "SD_uniform_root_area"
SS_COL <- "SS_flat"
# only predicting on SD_uniform_root_area and SS flat
FEATS  <- c("SD", "SS")

# creating output folder
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# ── Read one fixed-rD50 SSDD file per fire ─────────────────────────────────────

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
      DAMAGE,
      SD = .data[[SD_COL]],
      SS = .data[[SS_COL]],
      destroyed = as.integer(DAMAGE == "Destroyed (>50%)")
    ) |>
    filter(if_all(all_of(c("destroyed", FEATS)), \(x) !is.na(x)))
}

dat <- bind_rows(lapply(FIRES, read_metrics))

message(sprintf(
  "[SSDD-only LOFO] %d labeled structures across %d fires",
  nrow(dat), # total number of usable building records
  length(FIRES) # numeber of fires included
))

print(
  dat |>
    group_by(fire) |>
    summarise(n = n(), destroyed = sum(destroyed), .groups = "drop")
)

# ── Train on all other fires; predict one held-out fire ────────────────────────

fit_lofo <- function(test_fire_name) {
  train <- dat |> filter(fire != test_fire_name)
  test  <- dat |> filter(fire == test_fire_name)

  rf <- ranger(
    x = train[, FEATS, drop = FALSE],
    y = factor(train$destroyed, levels = c(0L, 1L)),
    probability = TRUE,
    num.trees = 500,
    seed = SEED
  )

  test |>
    transmute(
      test_fire = test_fire_name,
      n_train = nrow(train),
      ssdd_id,
      truth = destroyed,
      p_destroyed = predict(rf, test[, FEATS, drop = FALSE])$predictions[, "1"]
    )
}

predictions <- bind_rows(lapply(FIRES, fit_lofo))

auc_of <- function(truth, probability) {
  roc_auc_vec(
    factor(truth, levels = c(0L, 1L)),
    probability,
    event_level = "second"
  )
}

results <- predictions |>
  group_by(test_fire) |>
  summarise(
    n_train = first(n_train),
    n_test = n(),
    destroyed = sum(truth),
    auc = auc_of(truth, p_destroyed),
    .groups = "drop"
  ) |>
  arrange(desc(auc))

print(results)

write_csv(predictions, file.path(OUT_DIR, "ssdd_only_lofo_predictions.csv"))
write_csv(results, file.path(OUT_DIR, "ssdd_only_lofo_results.csv"))

# ── Per-fire ROC curves ───────────────────────────────────────────────────────
# convert predictions into ROC curve coordinates seperately for each held out fire
roc_df <- predictions |>
  mutate(truth_f = factor(truth, levels = c(0L, 1L))) |>
  group_by(test_fire) |>
  # calculate sensitivity and specificity at many probability thresholds
  roc_curve(truth_f, p_destroyed, event_level = "second") |>
  ungroup()

# one ROC curve per held out fire
p <- ggplot(roc_df, aes(1 - specificity, sensitivity)) +
  geom_abline(linetype = "dashed", color = "grey60") +
  geom_path(color = "#2166ac", linewidth = 0.8) +
  coord_equal() +
  facet_wrap(~ test_fire) +
  labs(
    title = "SSDD-only leave-one-fire-out prediction",
    subtitle = "Train on all remaining fires; fixed rD = 50 m",
    x = "1 - specificity",
    y = "sensitivity"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(OUT_DIR, "fig_ssdd_only_lofo_roc.png"),
  p, width = 10, height = 7, dpi = 150
)

# console confirmation
message(sprintf("\nWrote SSDD-only LOFO outputs to %s/\n", OUT_DIR))
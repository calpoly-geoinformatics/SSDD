# 13_defensible_space.R
#
# Reusable descriptives for SSDD predicted risk by defensible-space zone.
#
# Required columns in any scored GeoPackage:
#   SS
#   p_destroyed
#
# Use core_only = TRUE for Overture outputs that contain a halo/in_core field.
# Use core_only = FALSE for fire datasets such as held-out Eaton.

library(sf)
library(dplyr)
library(ggplot2)
library(readr)

run_defensible_space <- function(
    scored_file,
    core_only = FALSE,
    output_root = "dev/r/_out/defensible_space"
) {
  
  # --------------------------------------------------------------------------
  # Check input and create dataset-specific output folder
  # --------------------------------------------------------------------------
  
  if (!file.exists(scored_file)) {
    stop("Cannot find scored GeoPackage: ", scored_file)
  }
  
  dataset_name <- tools::file_path_sans_ext(basename(scored_file))
  
  output_dir <- file.path(output_root, dataset_name)
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  scored_data <- sf::st_read(scored_file, quiet = TRUE)
  
  required_columns <- c("SS", "p_destroyed")
  missing_columns <- setdiff(required_columns, names(scored_data))
  
  if (length(missing_columns) > 0) {
    stop(
      "This GeoPackage is missing: ",
      paste(missing_columns, collapse = ", ")
    )
  }
  
  # --------------------------------------------------------------------------
  # Keep only the core area when analyzing an Overture dataset with a halo
  # --------------------------------------------------------------------------
  
  if (core_only) {
    
    if (!"in_core" %in% names(scored_data)) {
      stop(
        "core_only = TRUE, but this GeoPackage has no in_core column. ",
        "Use core_only = FALSE or provide a scored Overture output with in_core."
      )
    }
    
    scored_data <- scored_data |>
      mutate(
        in_core = tolower(trimws(as.character(in_core))) %in%
          c("true", "t", "1", "yes", "y")
      ) |>
      filter(in_core)
  }
  
  # --------------------------------------------------------------------------
  # Create separation values and defensible-space zones
  # --------------------------------------------------------------------------
  
  zone_data <- scored_data |>
    sf::st_drop_geometry() |>
    filter(
      !is.na(SS),
      SS > 0,
      !is.na(p_destroyed)
    ) |>
    mutate(
      separation_m = (1 / SS) - 0.5,
      separation_ft = separation_m / 0.3048,
      
      defensible_zone = case_when(
        separation_ft <= 5   ~ "Zone 1: 0–5 ft",
        separation_ft <= 30  ~ "Zone 2: >5–30 ft",
        separation_ft <= 100 ~ "Zone 3: >30–100 ft",
        TRUE ~ NA_character_
      ),
      
      defensible_zone = factor(
        defensible_zone,
        levels = c(
          "Zone 1: 0–5 ft",
          "Zone 2: >5–30 ft",
          "Zone 3: >30–100 ft"
        )
      )
    ) |>
    filter(!is.na(defensible_zone))
  
  # --------------------------------------------------------------------------
  # Summary table
  # --------------------------------------------------------------------------
  
  zone_summary <- zone_data |>
    group_by(defensible_zone) |>
    summarise(
      n_buildings = n(),
      mean_predicted_risk = mean(p_destroyed),
      median_predicted_risk = median(p_destroyed),
      sd_predicted_risk = sd(p_destroyed),
      q25_predicted_risk = quantile(p_destroyed, 0.25),
      q75_predicted_risk = quantile(p_destroyed, 0.75),
      .groups = "drop"
    )
  
  print(zone_summary)
  
  readr::write_csv(
    zone_summary,
    file.path(
      output_dir,
      paste0(dataset_name, "_predicted_risk_by_defensible_zone.csv")
    )
  )
  
  # --------------------------------------------------------------------------
  # Plots
  # --------------------------------------------------------------------------
  
  zone_colors <- c(
    "Zone 1: 0–5 ft" = "#d73027",
    "Zone 2: >5–30 ft" = "lightgreen",
    "Zone 3: >30–100 ft" = "darkgreen"
  )
  
  p_distribution <- ggplot(
    zone_data,
    aes(x = defensible_zone, y = p_destroyed, fill = defensible_zone)
  ) +
    geom_boxplot(outlier.alpha = 0.08, width = 0.7) +
    scale_fill_manual(values = zone_colors, guide = "none") +
    scale_y_continuous(
      limits = c(0, 1),
      labels = function(x) paste0(round(x * 100), "%")
    ) +
    labs(
      title = "Predicted destruction risk by separation zone",
      subtitle = dataset_name,
      x = "Nearest-structure separation zone",
      y = "Predicted destruction risk"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 20, hjust = 1)
    )
  
  p_means <- ggplot(
    zone_summary,
    aes(
      x = defensible_zone,
      y = mean_predicted_risk,
      fill = defensible_zone
    )
  ) +
    geom_col(width = 0.7) +
    geom_text(
      aes(label = paste0(
        round(mean_predicted_risk * 100, 1), "%\n",
        "n = ", format(n_buildings, big.mark = ",")
      )),
      vjust = -0.25,
      size = 3.5
    ) +
    scale_fill_manual(values = zone_colors, guide = "none") +
    scale_y_continuous(
      limits = c(0, 1),
      expand = expansion(mult = c(0, 0.12)),
      labels = function(x) paste0(round(x * 100), "%")
    ) +
    labs(
      title = "Mean predicted destruction risk by separation zone",
      subtitle = dataset_name,
      x = "Nearest-structure separation zone",
      y = "Mean predicted destruction risk"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 20, hjust = 1)
    )
  
  print(p_distribution)
  print(p_means)
  
  ggsave(
    file.path(output_dir, paste0(dataset_name, "_zone_boxplot.png")),
    p_distribution,
    width = 10, height = 6, dpi = 300
  )
  
  ggsave(
    file.path(output_dir, paste0(dataset_name, "_zone_means.png")),
    p_means,
    width = 10, height = 6, dpi = 300
  )
  
  invisible(list(
    data = zone_data,
    summary = zone_summary,
    distribution_plot = p_distribution,
    means_plot = p_means,
    output_dir = output_dir
  ))
}

# ==============================================================================
# DATASET TO ANALYZE: change only this block for each run
# ==============================================================================


# ==============================================================================
# POOLED SPATIAL-CV DEFENSIBLE-SPACE ANALYSIS
#
# Uses out-of-fold predictions across all fires, then joins SS_flat from each
# fire's metrics file to assign defensible-space zones.
# ==============================================================================

run_pooled_cv_defensible_space <- function(
    prediction_file = "dev/r/_out/pooled_spatial_cv_3fold_predictions.csv",
    metrics_root = "_data/processed/sweep",
    output_root = "dev/r/_out/defensible_space"
) {
  
  stopifnot(file.exists(prediction_file))
  
  # --------------------------------------------------------------------------
  # Read pooled spatial-CV out-of-fold predictions
  # --------------------------------------------------------------------------
  
  pooled_predictions <- readr::read_csv(
    prediction_file,
    show_col_types = FALSE
  )
  
  required_prediction_columns <- c(
    "fire", "ssdd_id", "truth", "p_destroyed"
  )
  
  missing_prediction_columns <- setdiff(
    required_prediction_columns,
    names(pooled_predictions)
  )
  
  if (length(missing_prediction_columns) > 0) {
    stop(
      "The pooled prediction file is missing: ",
      paste(missing_prediction_columns, collapse = ", ")
    )
  }
  
  if (!all(pooled_predictions$truth %in% c(0, 1))) {
    stop("truth must contain only 0 (not destroyed) and 1 (destroyed).")
  }
  
  # --------------------------------------------------------------------------
  # Read SS_flat from every fire's rD50 metrics file
  # --------------------------------------------------------------------------
  
  metrics_files <- list.files(
    metrics_root,
    pattern = "_rD50_metrics\\.csv$",
    recursive = TRUE,
    full.names = TRUE
  )
  
  if (length(metrics_files) == 0) {
    stop("No rD50 metric files were found under: ", metrics_root)
  }
  
  metrics_ss <- lapply(metrics_files, function(path) {
    
    fire_name <- sub(
      "_rD50_metrics\\.csv$",
      "",
      basename(path)
    )
    
    readr::read_csv(path, show_col_types = FALSE) |>
      transmute(
        fire = fire_name,
        ssdd_id,
        SS_flat
      )
  }) |>
    bind_rows()
  
  missing_metric_fires <- setdiff(
    unique(pooled_predictions$fire),
    unique(metrics_ss$fire)
  )
  
  if (length(missing_metric_fires) > 0) {
    stop(
      "No metrics file was found for: ",
      paste(missing_metric_fires, collapse = ", ")
    )
  }
  
  duplicate_ids <- metrics_ss |>
    count(fire, ssdd_id) |>
    filter(n > 1)
  
  if (nrow(duplicate_ids) > 0) {
    stop("Duplicate fire/ssdd_id combinations found in the metrics files.")
  }
  
  unmatched_predictions <- pooled_predictions |>
    anti_join(metrics_ss, by = c("fire", "ssdd_id"))
  
  if (nrow(unmatched_predictions) > 0) {
    stop(
      nrow(unmatched_predictions),
      " pooled-CV predictions could not be matched to SS_flat."
    )
  }
  
  # --------------------------------------------------------------------------
  # Create separation values and defensible-space zones
  # --------------------------------------------------------------------------
  
  zone_data <- pooled_predictions |>
    left_join(
      metrics_ss,
      by = c("fire", "ssdd_id")
    ) |>
    filter(
      !is.na(SS_flat),
      SS_flat > 0,
      !is.na(p_destroyed)
    ) |>
    mutate(
      # SS_flat = 1 / (nearest separation in meters + 0.5)
      separation_m = (1 / SS_flat) - 0.5,
      separation_ft = separation_m / 0.3048,
      
      defensible_zone = case_when(
        separation_ft <= 5   ~ "Zone 1: 0–5 ft",
        separation_ft <= 30  ~ "Zone 2: >5–30 ft",
        separation_ft <= 100 ~ "Zone 3: >30–100 ft",
        TRUE ~ NA_character_
      ),
      
      defensible_zone = factor(
        defensible_zone,
        levels = c(
          "Zone 1: 0–5 ft",
          "Zone 2: >5–30 ft",
          "Zone 3: >30–100 ft"
        )
      )
    ) |>
    filter(!is.na(defensible_zone))
  
  # --------------------------------------------------------------------------
  # Summaries
  # --------------------------------------------------------------------------
  
  zone_summary <- zone_data |>
    group_by(defensible_zone) |>
    summarise(
      n_DINS_labeled_buildings = n(),
      mean_oof_predicted_risk = mean(p_destroyed),
      median_oof_predicted_risk = median(p_destroyed),
      n_destroyed = sum(truth),
      observed_destroyed_proportion = mean(truth),
      .groups = "drop"
    )
  
  fire_zone_summary <- zone_data |>
    group_by(fire, defensible_zone) |>
    summarise(
      n_DINS_labeled_buildings = n(),
      mean_oof_predicted_risk = mean(p_destroyed),
      observed_destroyed_proportion = mean(truth),
      .groups = "drop"
    )
  
  print(zone_summary)
  
  # --------------------------------------------------------------------------
  # Save outputs
  # --------------------------------------------------------------------------
  
  output_dir <- file.path(output_root, "pooled_spatial_cv_3fold")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  readr::write_csv(
    zone_summary,
    file.path(
      output_dir,
      "pooled_spatial_cv_defensible_space_summary.csv"
    )
  )
  
  readr::write_csv(
    fire_zone_summary,
    file.path(
      output_dir,
      "pooled_spatial_cv_defensible_space_by_fire.csv"
    )
  )
  
  # --------------------------------------------------------------------------
  # Plots
  # --------------------------------------------------------------------------
  
  zone_colors <- c(
    "Zone 1: 0–5 ft" = "#d73027",
    "Zone 2: >5–30 ft" = "lightgreen",
    "Zone 3: >30–100 ft" = "darkgreen"
  )
  
  p_predicted <- ggplot(
    zone_summary,
    aes(
      x = defensible_zone,
      y = mean_oof_predicted_risk,
      fill = defensible_zone
    )
  ) +
    geom_col(width = 0.7) +
    geom_text(
      aes(label = paste0(
        round(mean_oof_predicted_risk * 100, 1), "%\n",
        "n = ", format(n_DINS_labeled_buildings, big.mark = ",")
      )),
      vjust = -0.25,
      size = 3.5
    ) +
    scale_fill_manual(values = zone_colors, guide = "none") +
    scale_y_continuous(
      limits = c(0, 1),
      expand = expansion(mult = c(0, 0.12)),
      labels = function(x) paste0(round(x * 100), "%")
    ) +
    labs(
      title = "Pooled spatial-CV predicted destruction risk",
      subtitle = "Out-of-fold predictions across all fires",
      x = "Nearest-structure separation zone",
      y = "Mean predicted destruction risk"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 20, hjust = 1)
    )
  
  p_observed <- ggplot(
    zone_summary,
    aes(
      x = defensible_zone,
      y = observed_destroyed_proportion,
      fill = defensible_zone
    )
  ) +
    geom_col(width = 0.7) +
    geom_text(
      aes(label = paste0(
        round(observed_destroyed_proportion * 100, 1), "%\n",
        "n = ", format(n_DINS_labeled_buildings, big.mark = ",")
      )),
      vjust = -0.25,
      size = 3.5
    ) +
    scale_fill_manual(values = zone_colors, guide = "none") +
    scale_y_continuous(
      limits = c(0, 1),
      expand = expansion(mult = c(0, 0.12)),
      labels = function(x) paste0(round(x * 100), "%")
    ) +
    labs(
      title = "Observed destruction",
      subtitle = "Known DINS outcomes across all fires",
      x = "Nearest-structure separation zone",
      y = "Observed proportion destroyed"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 20, hjust = 1)
    )
  
  p_comparison <- patchwork::wrap_plots(
    p_predicted,
    p_observed,
    ncol = 2
  ) +
    patchwork::plot_annotation(
      title = "Defensible-space zones across pooled spatial cross-validation"
    )
  
  print(p_comparison)
  
  ggsave(
    file.path(
      output_dir,
      "pooled_spatial_cv_predicted_vs_observed_by_zone.png"
    ),
    p_comparison,
    width = 13,
    height = 6,
    dpi = 300
  )
  
  invisible(list(
    data = zone_data,
    summary = zone_summary,
    by_fire = fire_zone_summary,
    predicted_plot = p_predicted,
    observed_plot = p_observed,
    comparison_plot = p_comparison,
    output_dir = output_dir
  ))
}

# ==============================================================================
# RUN THE POOLED SPATIAL-CV ANALYSIS
# ==============================================================================

pooled_cv_results <- run_pooled_cv_defensible_space()

## 12_train_and_score_ssdd_pipeline.R
##
## 
#  This script has 2 jobs 
# 1. Train RF model using labeled fire data
# the model learned the relationship: SD + SS -> probability of Destroyed (>50%) damage 
# 2. Score a processed building GeoPackage
# this calculates SD and SS for every building, then uses the model to 
# add a predicted risk score to each footprint
#
##
##   Scoring:
##   processed building GeoPackage -> SD + SS -> predicted destruction risk
##   -> scored GeoPackage
##
## The scoring input must follow the current processed-data convention:
##   _data/processed/<dataset>/<dataset>_buildings.gpkg
##

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(sf)
  library(ranger)
})

# ── Configuration ────────────────────────────────────────────────────────────
# TRUE = fit a new all fire model before scoring/if adding new data 
# FLASE = reuse the saved model already in MODEL_DIR
RUN_TRAIN <- FALSE
# TRUE = calculate SD/SS and score SCORE_DATASET
# FALSE = skip the building-scoring part of this run
RUN_SCORE <- TRUE

# Use one existing processed fire.
# Example for mountain script expects: _data/processed/mountain/mountain_buildings.gpkg
SCORE_DATASET <- "mckinney"

PROCESSED <- "_data/processed" #input fire/building data
OUT_DIR <- "dev/r/_out" # generated tables/results
MODEL_DIR <- "models" #saved model objects
EXTRA_MANIFEST <- "data/training/extra_fires_manifest.csv"

# Python interpreter with geopandas, shapely, and the ssdd package
# geoPandas opens building geopackages and works with geographic spacial data
# shapely performs geometry operations such as building centroids, areas, nearest enghtbors and distances
#  ssdd package using compute.py to calculate the SS 

# Name of the conda environment that runs the SSDD Python calculation.
PYTHON_ENV <- "ssdd"

# Conda executable used to run Python in the SSDD environment.
# Most users only need Conda installed and available on their system PATH.
# If R cannot find it, set SSDD_CONDA_BIN in ~/.Renviron or before running:
# Sys.setenv(SSDD_CONDA_BIN = "/full/path/to/conda")
CONDA_BIN <- Sys.getenv("SSDD_CONDA_BIN", unset = Sys.which("conda"))

if (!nzchar(CONDA_BIN) || !file.exists(CONDA_BIN)) {
  stop(
    "Could not find Conda. Install Conda and make it available on PATH, ",
    "or set SSDD_CONDA_BIN to the full path of the conda executable."
  )
}
#  existing python script that calculates SD and SS from buildings
COMPUTE_SCRIPT <- "scripts/tide/sweep_process/compute.py"
MODEL_VERSION <- "ssdd_rf_v0.1_rD50_lofo_mckinney"
SEED <- 7291L
# fixed density radius in meters
R_D <- 50L
# Projected coordinate reference system for the current California data.
# Note: May need to change for Statewide version.
EPSG <- 32611L

CURRENT_FIRES <- c(
  "eaton", "palisades", "airport", "bobcat",
  "borel", "mountain", "mill", "park", "river"
)

SD_COL <- "SD_uniform_root_area"
SS_COL <- "SS_flat"
FEATURES <- c("SD", "SS")
OUTCOME_DESCRIPTION <- "DINS Destroyed (>50%) versus all other known categories"
# seperate folders for newly calculated metric CSVs and Final scored maps
METRIC_OUT_DIR <- file.path(OUT_DIR, "pipeline_metrics")
SCORED_OUT_DIR <- file.path(OUT_DIR, "scored_buildings")

# creating output folders if they don't exist already
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(MODEL_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(EXTRA_MANIFEST), recursive = TRUE, showWarnings = FALSE)
dir.create(METRIC_OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(SCORED_OUT_DIR, recursive = TRUE, showWarnings = FALSE)

set.seed(SEED)

# ── Helpers ───────────────────────────────────────────────────────────────────
# Builds the path for one fires existing SSDD metrics CSV 
# Returns the existing rD50 metric CSV path for one named fire.
current_metrics_path <- function(fire_name) {
  file.path(
    PROCESSED,
    "sweep",
    sprintf("%s_rD50", fire_name),
    sprintf("%s_rD50_metrics.csv", fire_name)
  )
}

# # Read one fire's metric CSV and standardize it into the columns needed for
# all-fire model training.
read_labeled_metrics <- function(fire_name, metrics_path) {
  raw <- read_csv(metrics_path, show_col_types = FALSE)
  
  required <- c("ssdd_id", "DAMAGE", SD_COL, SS_COL)
  missing_columns <- setdiff(required, names(raw))
  # Verify that this input contains an ID, a DINS label, and both selected SSDD
  # feature columns before trying to train a model with it.
  if (length(missing_columns) > 0L) {
    stop(
      sprintf(
        "%s is missing required column(s): %s",
        metrics_path,
        paste(missing_columns, collapse = ", ")
      )
    )
  }
  
  raw |>
    # building with no DINS damage label can not be used to train
    filter(!is.na(DAMAGE)) |>
    transmute(
      fire = fire_name,
      ssdd_id,
      SD = .data[[SD_COL]],
      SS = .data[[SS_COL]],
      destroyed = as.integer(DAMAGE == "Destroyed (>50%)")
    ) |>
    # Exclude rows missing SD, SS, or the outcome before model fitting.
    filter(if_all(all_of(c("destroyed", FEATURES)), \(x) !is.na(x)))
}

# ── 1. Train or load the approved all-fire model ──────────────────────────────
# Inputs: SD and SS
# Outcome: destroyed (1) or not destroyed (0)
# Model: 500-tree rf
# Output: predicted probability of destruction

model_path <- file.path(MODEL_DIR, paste0(MODEL_VERSION, ".rds"))

if (RUN_TRAIN) {
  
  # This file is where future processed DINS fires are added.
  if (!file.exists(EXTRA_MANIFEST)) {
    write_csv(
      tibble(fire = character(), metrics_path = character()),
      EXTRA_MANIFEST
    )
    
    message("Created future-DINS manifest: ", EXTRA_MANIFEST)
  }
  
  extra_fires <- read_csv(EXTRA_MANIFEST, show_col_types = FALSE) |>
    select(fire, metrics_path) |>
    filter(
      !is.na(fire),
      !is.na(metrics_path),
      nzchar(fire),
      nzchar(metrics_path)
    )
  # combining the ten current fires with future entries keeping only one row per fire. 
  training_sources <- bind_rows(
    tibble(
      fire = CURRENT_FIRES,
      metrics_path = vapply(
        CURRENT_FIRES,
        current_metrics_path,
        character(1)
      )
    ),
    extra_fires
  ) |>
    distinct(fire, .keep_all = TRUE)
  # stop before reading if any expected training-metric file does not exist.
  if (any(!file.exists(training_sources$metrics_path))) {
    missing_paths <- training_sources$metrics_path[
      !file.exists(training_sources$metrics_path)
    ]
    stop(
      "Missing metrics file(s):\n",
      paste(missing_paths, collapse = "\n")
    )
  }
  # builds the all-fire training table
  training_data <- bind_rows(Map(
    read_labeled_metrics,
    training_sources$fire,
    training_sources$metrics_path
  ))
  
  if (nrow(training_data) == 0L) {
    stop("No labeled structures remain after filtering missing values.")
  }
  
  if (length(unique(training_data$destroyed)) < 2L) {
    stop("Training data contain only one outcome class.")
  }
  
  if (anyDuplicated(training_data[c("fire", "ssdd_id")])) {
    stop("Duplicate fire + ssdd_id rows found in the combined training data.")
  }
  # summarize how much labeled information each fire contributes.
  training_summary <- training_data |>
    group_by(fire) |>
    summarise(
      labeled_structures = n(),
      destroyed_structures = sum(destroyed),
      destroyed_rate = mean(destroyed),
      .groups = "drop"
    ) |>
    arrange(fire)
  
  print(training_summary)
  
  # uses all available labeled data.
  # fits final prdiction classifier
  # uses every available labeled row because it will score new unlabeled building footprints
  final_model <- ranger(
    x = training_data[, FEATURES, drop = FALSE],
    y = factor(training_data$destroyed, levels = c(0L, 1L)),
    probability = TRUE,
    num.trees = 500,
    seed = SEED
  )
  
  # store the model together with the choises needed to interpret or reproduce
  # its scores later
  model_bundle <- list(
    model = final_model,
    model_version = MODEL_VERSION,
    created_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
    seed = SEED,
    features = FEATURES,
    source_columns = c(SD = SD_COL, SS = SS_COL),
    density_radius_m = R_D,
    outcome = OUTCOME_DESCRIPTION,
    training_sources = training_sources,
    training_summary = training_summary
  )
  
  # Save the model bundle as an R object that later scoring runs can load
  saveRDS(model_bundle, model_path)
  
  # save tables documenting the training data used in this run
  write_csv(
    training_summary,
    file.path(OUT_DIR, paste0(MODEL_VERSION, "_training_summary.csv"))
  )
  write_csv(
    training_sources,
    file.path(OUT_DIR, paste0(MODEL_VERSION, "_training_sources.csv"))
  )
  
  message("\nSaved production model to: ", model_path)
}

# scoring cannot run without a saved model, either from this run or during a previous run if RUN_TRAIN = TRUE
if (!file.exists(model_path)) {
  stop(
    "No saved model found at ", model_path,
    ". Set RUN_TRAIN <- TRUE or provide an existing model file."
  )
}

model_bundle <- readRDS(model_path)

# ── 2. Calculate SSDD metrics for one processed GeoPackage ────────────────────

if (RUN_SCORE) {
  # Build the expected input GeoPackage path from the selected dataset name.
  score_input_path <- file.path(
    PROCESSED,
    SCORE_DATASET,
    sprintf("%s_buildings.gpkg", SCORE_DATASET)
  )
  # check if the required pieces before launching the external python step
  if (!file.exists(score_input_path)) {
    stop("Missing scoring GeoPackage: ", score_input_path)
  }
  
  if (!file.exists(COMPUTE_SCRIPT)) {
    stop("Missing SSDD metric script: ", COMPUTE_SCRIPT)
  }
  
  if (!nzchar(CONDA_BIN)) {
    stop(
      "Could not find conda. Run Sys.which('conda') in R to diagnose."
    )
  }
  
  # The existing compute.py reads:
  # _data/processed/<dataset>/<dataset>_buildings.gpkg
  # and writes the fixed-rD50 metric CSV below.
  message("\nCalculating fixed-rD50 SSDD metrics for: ", SCORE_DATASET)
  # Ask conda to run the Python SSDD metric script inside the named ssdd enviroment
  # basically running compute.py 
  compute_log <- system2(
    command = CONDA_BIN,
    args = c(
      "run",
      "--no-capture-output",
      "-n",
      PYTHON_ENV,
      "python",
      COMPUTE_SCRIPT
    ),
    env = c(
      paste0("SSDD_FIRE=", SCORE_DATASET),
      paste0("SSDD_R_D=", R_D),
      paste0("SSDD_EPSG=", EPSG),
      paste0("SSDD_DATA_DIR=", normalizePath(PROCESSED)),
      paste0("SSDD_OUT_DIR=", normalizePath(METRIC_OUT_DIR))
    ),
    stdout = TRUE,
    stderr = TRUE
  )
  
  compute_status <- attr(compute_log, "status")
  
  if (!is.null(compute_status) && compute_status != 0L) {
    stop(
      "The Python SSDD metric calculation failed:\n",
      paste(compute_log, collapse = "\n")
    )
  }
  # print pythons normal process messages in R console
  cat(paste(compute_log, collapse = "\n"), "\n")
  # define the exact metric CSV that compute.py should have just created
  score_metrics_path <- file.path(
    METRIC_OUT_DIR,
    sprintf("%s_rD%d", SCORE_DATASET, R_D),
    sprintf("%s_rD%d_metrics.csv", SCORE_DATASET, R_D)
  )
  # Stop if python finished without creating the metrics file
  if (!file.exists(score_metrics_path)) {
    stop("Metric calculation did not create: ", score_metrics_path)
  }
  
  # ── 3. Join metrics to original footprints and predict risk ────────────────
  # re-read the original geopackage so that the final result preserves every original
  # building polygon and attribute not just the metric CSV values
  score_sf <- st_read(score_input_path, quiet = TRUE)
  
  # ssdd_id is the common key used to join the python calculated values back to their corresponding footprints
  if (!"ssdd_id" %in% names(score_sf)) {
    stop(
      "The scoring GeoPackage needs an ssdd_id column. ",
      "This is the building identifier used to join scores back to footprints."
    )
  }
  
  if (anyDuplicated(score_sf$ssdd_id)) {
    stop("The scoring GeoPackage has duplicate ssdd_id values.")
  }
  
  # read the new SD/SS metrics created by the Pythn computation.
  score_metrics <- read_csv(score_metrics_path, show_col_types = FALSE)
  
  # confirm the metric output has the IS and both selected feature columns
  required_metrics <- c("ssdd_id", SD_COL, SS_COL)
  missing_columns <- setdiff(required_metrics, names(score_metrics))
  if (length(missing_columns) > 0L) {
    stop(
      "Metric CSV is missing: ",
      paste(missing_columns, collapse = ", ")
    )
  }
  
  # keep only the ID and approved feature columns. 
  # The temporary _new suffixes avoid a name collision
  score_metrics <- score_metrics |>
    transmute(
      ssdd_id,
      SD_new = .data[[SD_COL]],
      SS_new = .data[[SS_COL]]
    )
  
  # Remove any older SD/SS columns already present in the input, then attach
  # the newly calculated fixed-rD50 metrics with consistent names.
  scored_sf <- score_sf |>
    select(-any_of(c("SD", "SS"))) |>
    left_join(score_metrics, by = "ssdd_id") |>
    rename(
      SD = SD_new,
      SS = SS_new
    )
  # do not score partially joined data
  # every footprint has to have SS and SD before RF fit
  if (any(is.na(scored_sf$SD) | is.na(scored_sf$SS))) {
    stop(
      "Some buildings did not receive SSDD metrics. ",
      "Check that ssdd_id values match between the GeoPackage and metric CSV."
    )
  }
  
  # Select SS and SD only and extract the probability of destroyed (1)
  predicted <- predict(
    model_bundle$model,
    data = st_drop_geometry(scored_sf)[, FEATURES, drop = FALSE]
  )$predictions[, "1"]
  
  # attach the prediction and metadata that identify how/wen this score was made
  scored_sf <- scored_sf |>
    mutate(
      p_destroyed = predicted,
      model_version = model_bundle$model_version,
      r_D_m = R_D,
      scored_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE)
    )
  # build a versioned output file name
  output_path <- file.path(
    SCORED_OUT_DIR,
    sprintf(
      "%s_%s_scored.gpkg",
      SCORE_DATASET,
      model_bundle$model_version
    )
  )
  
  # write the complete spacial output.
  st_write(
    scored_sf,
    output_path,
    delete_dsn = TRUE,
    quiet = TRUE
  )
  
  message("\nWrote scored building footprints to: ", output_path)
  message(
    sprintf(
      "Scored %d buildings. Mean predicted destruction risk = %.3f",
      nrow(scored_sf),
      mean(scored_sf$p_destroyed)
    )
  )
}
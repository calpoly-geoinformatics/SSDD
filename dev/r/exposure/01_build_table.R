## Build the LA analysis table: one row per DINS-labelled building.
##   Rscript dev/r/exposure/01_build_table.R      (after 00_terrain.py)

source("dev/r/exposure/functions.R")

FIRES    <- c("eaton", "palisades")
SD_RADII <- c(50, 100)      # density radii (m); become columns SD_50, SD_100

build <- function(fire) {
  message(fire)
  d <- sweep_metrics(fire, SD_RADII[1]) |>
    filter(DAMAGE %in% names(SEVERITY)) |>              # drops unlabelled, Inaccessible
    transmute(fire = fire, ssdd_id, cent_x, cent_y, DAMAGE,
              severity = SEVERITY[DAMAGE], SS = SS_flat)
  for (r in SD_RADII) {
    m <- sweep_metrics(fire, r)
    d[[paste0("SD_", r)]] <- m$SD_uniform_root_area[match(d$ssdd_id, m$ssdd_id)]
  }
  d <- left_join(d, read_csv(file.path(PROCESSED, "exposure", paste0(fire, "_terrain.csv")),
                             show_col_types = FALSE), by = "ssdd_id") |>
    mutate(log_SS = log(SS), north = cos(aspect * pi / 180), east = sin(aspect * pi / 180))

  ## Exposure: any filter radius r is then just dist_* <= r.
  xy <- as.matrix(d[, c("cent_x", "cent_y")])
  d$dist_damaged_m   <- nearest_other(xy, d$severity >= 1)
  d$dist_destroyed_m <- nearest_other(xy, d$severity >= 4)

  ## UID links to the earlier covariate / WindNinja files (<= 5 m match).
  cov <- file.path(PROCESSED, fire, "covariates")
  k   <- read_csv(file.path(cov, paste0(fire, "_burned_struc_model_inputs.csv")),
                  show_col_types = FALSE, name_repair = "unique_quiet")
  nn  <- get.knnx(as.matrix(k[, c("utm_x", "utm_y")]), xy, k = 1)
  d$UID <- ifelse(nn$nn.dist[, 1] <= 5, k$UID[nn$nn.index[, 1]], NA)

  ## ── ADD COVARIATES HERE ──
  d |> add_covariates(file.path(cov, paste0(fire, "_windninja_vel.csv")),
                      cols = "mean_wind_vel", key = "UID")
}

dat <- bind_rows(lapply(FIRES, build)) |> add_folds()
stopifnot(!anyNA(dat[, c("SS", paste0("SD_", SD_RADII), "elevation", "slope", "aspect", "fold")]))
write_csv(dat, TABLE)
message("wrote ", TABLE, " (", nrow(dat), " buildings)")

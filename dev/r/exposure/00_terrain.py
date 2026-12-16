#!/usr/bin/env python3
"""Elevation / slope / aspect for EVERY DINS-labelled building in the LA fires.

The existing `<fire>_burned_struc_model_inputs.csv` covariates cover only ~65%
of labelled buildings, and the missing ones are mostly undamaged. This fills the
gap from one source (AWS Terrarium DEM, zoom 13, ~16 m pixels) for all of them.

Aspect is the DOWNSLOPE compass direction (0 = N, 90 = E). Elevation is metres.

Run from the repo root (needs network access):
    python dev/r/exposure/00_terrain.py
Writes _data/processed/exposure/<fire>_terrain.csv. Existing covariate files are
never modified.
"""
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import map_coordinates

FIRES, EPSG, ZOOM, TILE = ("eaton", "palisades"), 32611, 13, 256
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DATA = Path("_data/processed")


def pixel_xy(lon, lat):
    """Global web-mercator pixel coordinates at ZOOM."""
    n = TILE * 2 ** ZOOM
    x = (lon + 180) / 360 * n
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
    return x, y


def terrain(lon, lat):
    px, py = pixel_xy(lon, lat)
    x0, x1 = int(px.min() // TILE) - 1, int(px.max() // TILE) + 1
    y0, y1 = int(py.min() // TILE) - 1, int(py.max() // TILE) + 1
    rows = []
    with requests.Session() as s:
        for y in range(y0, y1 + 1):
            row = []
            for x in range(x0, x1 + 1):
                r = s.get(URL.format(z=ZOOM, x=x, y=y), timeout=30)
                r.raise_for_status()
                im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), float)
                row.append(im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768)
            rows.append(np.hstack(row))
    dem = np.vstack(rows)
    metres = 2 * math.pi * 6378137 / (TILE * 2 ** ZOOM) * math.cos(math.radians(lat.mean()))
    d_south, d_east = np.gradient(dem, metres)          # rows increase southward
    at = [py - y0 * TILE - 0.5, px - x0 * TILE - 0.5]   # pixel centres
    z, ds, de = (map_coordinates(a, at, order=1) for a in (dem, d_south, d_east))
    return z, np.degrees(np.arctan(np.hypot(ds, de))), np.degrees(np.arctan2(-de, ds)) % 360


def main():
    out = DATA / "exposure"
    out.mkdir(parents=True, exist_ok=True)
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
    for fire in FIRES:
        b = pd.read_csv(DATA / f"sweep/{fire}_rD50/{fire}_rD50_metrics.csv",
                        usecols=["ssdd_id", "cent_x", "cent_y", "DAMAGE"])
        b = b[b.DAMAGE.notna()]
        lon, lat = to_ll.transform(b.cent_x.to_numpy(), b.cent_y.to_numpy())
        z, slope, aspect = terrain(lon, lat)
        pd.DataFrame({"ssdd_id": b.ssdd_id, "lon": lon, "lat": lat, "elevation": z,
                      "slope": slope, "aspect": aspect}).to_csv(out / f"{fire}_terrain.csv", index=False)
        print(f"{fire}: {len(b):,} buildings, elevation {z.min():.0f}-{z.max():.0f} m")


if __name__ == "__main__":
    main()

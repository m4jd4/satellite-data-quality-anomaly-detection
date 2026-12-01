"""Multi-site MODIS LST Day + QC_Day extraction (2005-2025) across land cover types.

Usage:
    python scripts/modis_multisite_timeseries.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform as transform_coordinates

from modis_preprocessing import lst_raw_to_celsius, match_observations
from modis_qc_timeseries import classify_observation, verify_point_in_morocco

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SITES = [
    {"site_id": "urban_marrakech", "land_cover": "Urban", "lon": -7.9811, "lat": 31.6295},
    {"site_id": "agri_haouz", "land_cover": "Agricultural", "lon": -7.8500, "lat": 31.4800},
    {"site_id": "bare_jebilet", "land_cover": "Bare Soil", "lon": -8.0500, "lat": 31.8200},
    {"site_id": "mountain_atlas", "land_cover": "Mountain", "lon": -7.8600, "lat": 31.2000},
]


def read_pixels_for_sites(raster_path: Path, sites: list[dict]) -> dict[str, int | None]:
    """Read pixel values for all sites in a single raster open."""
    results: dict[str, int | None] = {}
    lons = [s["lon"] for s in sites]
    lats = [s["lat"] for s in sites]

    with rasterio.open(raster_path) as src:
        xs, ys = transform_coordinates("EPSG:4326", src.crs, lons, lats)
        for site, x_proj, y_proj in zip(sites, xs, ys):
            row, col = rowcol(src.transform, float(x_proj), float(y_proj))
            if 0 <= row < src.height and 0 <= col < src.width:
                val = int(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
                results[site["site_id"]] = val
            else:
                results[site["site_id"]] = None
    return results


def build_multisite_timeseries(
    project_root: Path,
    sites: list[dict] = SITES,
    policy: str = "acceptable",
) -> pd.DataFrame:
    """Extract QC-filtered LST time series for all sites in one pass."""
    for site in sites:
        verify_point_in_morocco(site["lon"], site["lat"])

    data_root = project_root / "data" / "modis"
    observations = match_observations(data_root / "lst", data_root / "qc")
    rows: list[dict] = []

    for item in observations:
        lst_vals = read_pixels_for_sites(item.lst_path, sites)
        qc_vals = read_pixels_for_sites(item.qc_path, sites)

        for site in sites:
            sid = site["site_id"]
            raw = lst_vals[sid]
            if raw is None:
                continue

            accepted, reason, _ = classify_observation(raw, qc_vals[sid], policy)
            temp_c = float(lst_raw_to_celsius(np.array([raw], dtype=np.uint16))[0])

            rows.append({
                "site_id": sid,
                "land_cover": site["land_cover"],
                "date": item.date.isoformat(),
                "longitude": site["lon"],
                "latitude": site["lat"],
                "lst_raw": raw,
                "temperature_c": round(temp_c, 3) if not np.isnan(temp_c) else np.nan,
                "qc_accepted": accepted,
                "qc_reason": reason,
            })

    return pd.DataFrame(rows).sort_values(["site_id", "date"], ignore_index=True)


if __name__ == "__main__":
    print("Running multi-site MODIS extraction...")
    df = build_multisite_timeseries(PROJECT_ROOT, SITES, policy="acceptable")

    output_path = PROJECT_ROOT / "results" / "modis_multisite_lst_2005_2025.csv"
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    valid_df = df[df["qc_accepted"]]
    summary = df.groupby("land_cover").agg(
        total=("temperature_c", "size"),
        qc_accepted=("qc_accepted", "sum"),
    )
    summary["mean_lst_c"] = valid_df.groupby("land_cover")["temperature_c"].mean().round(2)

    print(summary)
    print(f"\nSaved to: {output_path}")
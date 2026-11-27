"""Phase 4 MODIS : extraction d'une série LST Day par coordonnées géographiques (WGS84) et contrôle qualité QC_Day.

Usage :
    python scripts/modis_qc_timeseries.py
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform as transform_coordinates
from shapely.geometry import Point

from modis_preprocessing import (
    decode_qc_day,
    lst_raw_to_celsius,
    match_observations,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOROCCO_SHP_DIR = PROJECT_ROOT / "data" / "shapefiles" / "maroc"


def verify_point_in_morocco(lon: float, lat: float) -> None:
    """Vérifie que le point (lon, lat) se situe bien à l'intérieur des limites du Maroc."""
    shapefiles = list(MOROCCO_SHP_DIR.glob("*.shp")) if MOROCCO_SHP_DIR.exists() else []
    if not shapefiles:
        if not (-17.5 <= lon <= -1.0 and 20.5 <= lat <= 36.0):
            raise ValueError(f"Le point ({lon}, {lat}) est hors de l'emprise du Maroc.")
        return

    morocco = gpd.read_file(shapefiles[0]).to_crs("EPSG:4326")
    point = Point(lon, lat)
    if not morocco.geometry.contains(point).any():
        raise ValueError(
            f"Le point ({lon:.4f}, {lat:.4f}) n'est pas à l'intérieur du shapefile du Maroc."
        )


def classify_observation(raw_value: int, qc_value: int | None, policy: str = "strict") -> tuple[bool, str, dict]:
    """Retourne la décision QC et un motif explicite pour l'observation."""
    if raw_value <= 0:
        return False, "LST_NoData", {}
    if qc_value is None:
        return False, "QC_hors_emprise", {}

    decoded = decode_qc_day(np.array([qc_value], dtype=np.uint16))
    mandatory = int(decoded["mandatory_quality"][0])
    data_quality = int(decoded["data_quality"][0])
    error_class = int(decoded["lst_error_class"][0])
    accepted = bool(decoded[f"{policy}_valid"][0])
    details = {
        "qc_raw": qc_value,
        "qc_qualite_obligatoire": mandatory,
        "qc_qualite_donnees": data_quality,
        "qc_classe_erreur_lst": error_class,
    }
    if accepted:
        return True, "acceptee", details
    if mandatory > (0 if policy == "strict" else 1):
        return False, "QC_qualite_LST_insuffisante", details
    if policy == "strict" and data_quality != 0:
        return False, "QC_qualite_donnees_insuffisante", details
    return False, "QC_erreur_LST_trop_elevee", details


def read_pixel_at_lonlat(raster_path: Path, lon: float, lat: float) -> tuple[int | None, float, float]:
    """Lit la valeur du pixel correspondant exactement à (lon, lat) en WGS84."""
    with rasterio.open(raster_path) as src:
        xs, ys = transform_coordinates("EPSG:4326", src.crs, [lon], [lat])
        x_proj, y_proj = float(xs[0]), float(ys[0])
        row, col = rowcol(src.transform, x_proj, y_proj)
        if not (0 <= row < src.height and 0 <= col < src.width):
            return None, x_proj, y_proj
        value = int(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
        return value, x_proj, y_proj


def build_qc_timeseries(
    project_root: Path,
    lon: float = -7.9811,
    lat: float = 31.6295,
    policy: str = "strict",
) -> tuple[pd.DataFrame, dict]:
    """Construit la série LST filtrée par QC de 2005 à 2025 pour un point géographique fixe au Maroc."""
    if policy not in {"strict", "acceptable"}:
        raise ValueError("policy doit être 'strict' ou 'acceptable'.")

    verify_point_in_morocco(lon, lat)

    data_root = project_root / "data" / "modis"
    observations = match_observations(data_root / "lst", data_root / "qc")
    rows: list[dict] = []

    for item in observations:
        raw, x_proj, y_proj = read_pixel_at_lonlat(item.lst_path, lon, lat)
        if raw is None:
            continue

        qc_value, _, _ = read_pixel_at_lonlat(item.qc_path, lon, lat)
        accepted, reason, qc_details = classify_observation(raw, qc_value, policy)
        temperature_c = float(lst_raw_to_celsius(np.array([raw], dtype=np.uint16))[0])

        rows.append({
            "date": item.date.isoformat(),
            "x_modis": x_proj,
            "y_modis": y_proj,
            "longitude": lon,
            "latitude": lat,
            "lst_raw": raw,
            "temperature_c": temperature_c,
            "qc_acceptee": accepted,
            "motif_qc": reason,
            **qc_details,
        })

    if not rows:
        raise RuntimeError(f"Aucune observation MODIS trouvée pour le point ({lon}, {lat}).")

    series = pd.DataFrame(rows).sort_values("date", ignore_index=True)
    summary = {
        "politique_qc": policy,
        "observations_totales": len(series),
        "observations_acceptees": int(series.qc_acceptee.sum()),
        "observations_rejetees": int((~series.qc_acceptee).sum()),
        "taux_acceptation_pct": round(100 * float(series.qc_acceptee.mean()), 2),
        "date_debut": series.date.min(),
        "date_fin": series.date.max(),
        "longitude": lon,
        "latitude": lat,
    }
    return series, summary


def save_qc_outputs(project_root: Path, series: pd.DataFrame, summary: dict) -> tuple[Path, Path]:
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    series_path = output_dir / "modis_lst_day_qc_timeseries_2005_2025.csv"
    summary_path = output_dir / "modis_qc_summary_2005_2025.csv"
    series.to_csv(series_path, index=False, encoding="utf-8")
    pd.DataFrame([summary]).to_csv(summary_path, index=False, encoding="utf-8")
    return series_path, summary_path


if __name__ == "__main__":
    # Exemple : Marrakech (-7.9811, 31.6295) — modifiable pour n'importe quel point au Maroc
    SERIES, SUMMARY = build_qc_timeseries(PROJECT_ROOT, lon=-7.9811, lat=31.6295, policy="acceptable")
    paths = save_qc_outputs(PROJECT_ROOT, SERIES, SUMMARY)
    print(pd.Series(SUMMARY).to_string())
    print("Fichiers sauvegardés :", *paths, sep="\n- ")

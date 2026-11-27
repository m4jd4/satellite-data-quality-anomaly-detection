"""Phase 4 MODIS : extraction d'une série LST Day et contrôle qualité QC_Day.

Usage : python modis_qc_timeseries.py
Le pixel LST est lu par fenêtre 1×1; les 965 rasters ne sont jamais chargés
entièrement en mémoire.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from rasterio.warp import transform as transform_coordinates

from modis_preprocessing import (
    KELVIN_OFFSET,
    decode_qc_day,
    lst_raw_to_celsius,
    match_observations,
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


def extract_qc_value(qc_path: Path, source_x: float, source_y: float) -> int | None:
    """Lit le QC à la position de la valeur LST, même si les grilles diffèrent."""
    with rasterio.open(qc_path) as source:
        row, col = rowcol(source.transform, source_x, source_y)
        if not (0 <= row < source.height and 0 <= col < source.width):
            return None
        return int(source.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])


def build_qc_timeseries(
    project_root: Path,
    pixel_x: int = 1514,
    pixel_y: int = 1191,
    policy: str = "strict",
) -> tuple[pd.DataFrame, dict]:
    """Construit la série LST filtrée par QC de 2005 à 2025."""
    if policy not in {"strict", "acceptable"}:
        raise ValueError("policy doit être 'strict' ou 'acceptable'.")
    data_root = project_root / "data" / "modis"
    observations = match_observations(data_root / "lst", data_root / "qc")
    rows: list[dict] = []
    lon = lat = np.nan

    for item in observations:
        with rasterio.open(item.lst_path) as lst:
            if not (0 <= pixel_y < lst.height and 0 <= pixel_x < lst.width):
                raise ValueError(f"Pixel ({pixel_x}, {pixel_y}) hors de la grille LST.")
            raw = int(lst.read(1, window=((pixel_y, pixel_y + 1), (pixel_x, pixel_x + 1)))[0, 0])
            source_x, source_y = xy(lst.transform, pixel_y, pixel_x, offset="center")
            if lst.crs:
                longitude, latitude = transform_coordinates(lst.crs, "EPSG:4326", [source_x], [source_y])
                lon, lat = float(longitude[0]), float(latitude[0])

        qc_value = extract_qc_value(item.qc_path, source_x, source_y)
        accepted, reason, qc_details = classify_observation(raw, qc_value, policy)
        temperature_c = float(lst_raw_to_celsius(np.array([raw], dtype=np.uint16))[0])
        rows.append({
            "date": item.date.isoformat(),
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
            "x_modis": source_x,
            "y_modis": source_y,
            "longitude": lon,
            "latitude": lat,
            "lst_raw": raw,
            "temperature_c": temperature_c,
            "qc_acceptee": accepted,
            "motif_qc": reason,
            **qc_details,
        })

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
    PROJECT_ROOT = Path(r"D:\DATA\D\satellite-data-quality-anomaly-detection")
    SERIES, SUMMARY = build_qc_timeseries(PROJECT_ROOT, policy="strict")
    paths = save_qc_outputs(PROJECT_ROOT, SERIES, SUMMARY)
    print(pd.Series(SUMMARY).to_string())
    print("Fichiers sauvegardés :", *paths, sep="\n- ")

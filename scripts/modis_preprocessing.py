"""Prétraitement MODIS MOD11A2.061 (LST Day + QC Day).

Ce module prépare le catalogue chronologique. Il ne charge jamais tous les
rasters en mémoire : les données MODIS sont lues date par date par la suite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

LST_SCALE_FACTOR = 0.02
KELVIN_OFFSET = 273.15
DATE_PATTERN = re.compile(r"doy(?P<year>\d{4})(?P<doy>\d{3})", re.IGNORECASE)


@dataclass(frozen=True)
class ModisObservation:
    date: date
    lst_path: Path
    qc_path: Path


def parse_modis_date(path: Path) -> date | None:
    """Lit YYYY et day-of-year dans un nom MOD11A2."""
    match = DATE_PATTERN.search(path.name)
    if not match:
        return None
    year, doy = int(match["year"]), int(match["doy"])
    return date(year, 1, 1) + timedelta(days=doy - 1)


def index_files(folder: Path) -> dict[date, Path]:
    indexed: dict[date, Path] = {}
    for path in sorted(folder.glob("*.tif")):
        observation_date = parse_modis_date(path)
        if observation_date:
            # Un doublon conserve le premier fichier et sera signalé par l'inventaire si besoin.
            indexed.setdefault(observation_date, path)
    return indexed


def match_observations(lst_folder: Path, qc_folder: Path, start_year: int = 2005, end_year: int = 2025) -> list[ModisObservation]:
    """Associe LST Day et QC Day par date, sans dépendre de l'ordre des fichiers."""
    lst_by_date = index_files(lst_folder)
    qc_by_date = index_files(qc_folder)
    shared_dates = sorted(set(lst_by_date) & set(qc_by_date))
    return [
        ModisObservation(day, lst_by_date[day], qc_by_date[day])
        for day in shared_dates
        if start_year <= day.year <= end_year
    ]


def lst_raw_to_celsius(raw_values: np.ndarray) -> np.ndarray:
    """Applique la formule officielle MOD11A2; valeur 0 = NoData."""
    values = raw_values.astype(np.float32, copy=True)
    values[values == 0] = np.nan
    return values * LST_SCALE_FACTOR - KELVIN_OFFSET


def decode_qc_day(qc_values: np.ndarray) -> dict[str, np.ndarray]:
    """Décode les bits QC_Day MOD11A2.

    bits 0–1 : qualité obligatoire LST (00 = bonne qualité)
    bits 2–3 : qualité des données (00 = bonne qualité)
    bits 6–7 : erreur LST (00 <= 1 K, 01 <= 2 K, 10 <= 3 K, 11 > 3 K)
    """
    qc = qc_values.astype(np.uint16, copy=False)
    mandatory_quality = qc & 0b11
    data_quality = (qc >> 2) & 0b11
    lst_error = (qc >> 6) & 0b11
    return {
        "mandatory_quality": mandatory_quality,
        "data_quality": data_quality,
        "lst_error_class": lst_error,
        "strict_valid": (mandatory_quality == 0) & (data_quality == 0) & (lst_error == 0),
        "acceptable_valid": (mandatory_quality <= 1) & (lst_error <= 1),
    }


def validate_grid(observations: list[ModisObservation]) -> pd.DataFrame:
    """Vérifie la compatibilité spatiale de chaque couple LST/QC.

    Certains QC_Day ont une emprise plus grande que LST_Day. L'alignement sera
    donc réalisé par coordonnées, pas par l'index de ligne/colonne.
    """
    rows = []
    for item in observations:
        with rasterio.open(item.lst_path) as lst, rasterio.open(item.qc_path) as qc:
            intersects = (
                lst.bounds.left < qc.bounds.right and lst.bounds.right > qc.bounds.left
                and lst.bounds.bottom < qc.bounds.top and lst.bounds.top > qc.bounds.bottom
            )
            rows.append({
                "date": item.date.isoformat(),
                "lst_file": item.lst_path.name,
                "qc_file": item.qc_path.name,
                "same_shape": lst.shape == qc.shape,
                "same_crs": lst.crs == qc.crs,
                "same_transform": lst.transform.almost_equals(qc.transform),
                "overlapping_extent": intersects,
                "height": lst.height,
                "width": lst.width,
                "crs": str(lst.crs),
                "lst_nodata": lst.nodata,
                "qc_nodata": qc.nodata,
            })
    return pd.DataFrame(rows)


def build_catalogue(project_root: Path, start_year: int = 2005, end_year: int = 2025) -> pd.DataFrame:
    """Construit et sauvegarde l'inventaire de données prêt pour l'analyse temporelle."""
    data_root = project_root / "data" / "modis"
    observations = match_observations(data_root / "lst", data_root / "qc", start_year, end_year)
    if not observations:
        raise FileNotFoundError("Aucun couple LST Day / QC Day MODIS trouvé pour la période demandée.")
    catalogue = validate_grid(observations)
    # Même CRS + emprise qui se recouvre : lecture QC possible avec rasterio.rowcol.
    catalogue["processing_ready"] = catalogue.same_crs & catalogue.overlapping_extent
    output = project_root / "results" / f"modis_catalogue_{start_year}_{end_year}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    catalogue.to_csv(output, index=False, encoding="utf-8")
    return catalogue


if __name__ == "__main__":
    PROJECT_ROOT = Path(r"D:\DATA\D\satellite-data-quality-anomaly-detection")
    table = build_catalogue(PROJECT_ROOT)
    print(f"Observations LST Day + QC Day : {len(table)}")
    print(f"Grilles cohérentes : {int(table.processing_ready.sum())} / {len(table)}")
    print(f"Catalogue sauvegardé : {PROJECT_ROOT / 'results' / 'modis_catalogue_2005_2025.csv'}")

"""Phases 5–6 MODIS : série temporelle LST Day, gaps et analyse exploratoire."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_valid_series(project_root: Path) -> pd.DataFrame:
    path = project_root / "results" / "modis_lst_day_qc_timeseries_2005_2025.csv"
    if not path.exists():
        raise FileNotFoundError("Lancez d'abord modis_qc_timeseries.py.")
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.loc[frame.qc_acceptee.astype(str).str.lower() == "true"].sort_values("date", ignore_index=True)


def identify_gaps(series: pd.DataFrame) -> pd.DataFrame:
    """Signale les ruptures supérieures à 9 jours dans la cadence MOD11A2 (8 jours)."""
    delta_days = series.date.diff().dt.days
    gaps = series.loc[delta_days > 9, ["date"]].copy()
    gaps["date_precedente"] = series.date.shift(1).loc[gaps.index].to_numpy()
    gaps["jours_sans_observation"] = delta_days.loc[gaps.index].to_numpy()
    gaps["observations_manquantes_estimees"] = np.maximum(
        np.rint(gaps.jours_sans_observation / 8).astype(int) - 1, 1
    )
    return gaps[["date_precedente", "date", "jours_sans_observation", "observations_manquantes_estimees"]]


def describe_series(series: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    values = series.temperature_c
    return pd.DataFrame([{
        "observations_valides": len(series),
        "date_debut": series.date.min().date().isoformat(),
        "date_fin": series.date.max().date().isoformat(),
        "temperature_moyenne_c": round(float(values.mean()), 3),
        "temperature_mediane_c": round(float(values.median()), 3),
        "temperature_min_c": round(float(values.min()), 3),
        "temperature_max_c": round(float(values.max()), 3),
        "ecart_type_c": round(float(values.std()), 3),
        "nombre_gaps": len(gaps),
        "observations_manquantes_estimees": int(gaps.observations_manquantes_estimees.sum()) if not gaps.empty else 0,
    }])


def add_time_features(series: pd.DataFrame) -> pd.DataFrame:
    result = series.copy()
    result["annee"] = result.date.dt.year
    result["mois"] = result.date.dt.month
    result["jour_annee"] = result.date.dt.dayofyear
    result["saison"] = pd.cut(
        result.mois, bins=[0, 2, 5, 8, 11, 12], labels=["hiver", "printemps", "ete", "automne", "hiver_fin"], include_lowest=True
    ).astype(str).replace("hiver_fin", "hiver")
    return result


def save_figures(output_dir: Path, data: pd.DataFrame) -> list[Path]:
    saved: list[Path] = []
    plots = [
        ("modis_lst_day_timeseries.png", "Série temporelle LST Day filtrée QC", data.date, data.temperature_c, "Température de surface (°C)"),
        ("modis_lst_day_annual_mean.png", "Moyenne annuelle LST Day", data.groupby("annee").temperature_c.mean().index, data.groupby("annee").temperature_c.mean().values, "Température moyenne (°C)"),
        ("modis_lst_day_seasonal_cycle.png", "Cycle saisonnier moyen LST Day", data.groupby("mois").temperature_c.mean().index, data.groupby("mois").temperature_c.mean().values, "Température moyenne (°C)"),
    ]
    for filename, title, x_values, y_values, ylabel in plots:
        figure, axis = plt.subplots(figsize=(12, 4.5))
        axis.plot(x_values, y_values, color="#1f77b4", linewidth=1.3, marker="o" if filename != "modis_lst_day_timeseries.png" else None, markersize=4)
        axis.set(title=title, xlabel="Date" if filename == "modis_lst_day_timeseries.png" else ("Année" if "annual" in filename else "Mois"), ylabel=ylabel)
        axis.grid(alpha=0.3)
        figure.autofmt_xdate()
        path = output_dir / filename
        figure.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        saved.append(path)
    return saved


def run_exploration(project_root: Path) -> dict[str, Path]:
    series = add_time_features(load_valid_series(project_root))
    gaps = identify_gaps(series)
    summary = describe_series(series, gaps)
    annual = series.groupby("annee").temperature_c.agg(["count", "mean", "median", "min", "max", "std"]).reset_index()
    seasonal = series.groupby(["mois", "saison"]).temperature_c.agg(["count", "mean", "median", "min", "max", "std"]).reset_index()
    output = project_root / "results"
    output.mkdir(exist_ok=True)
    paths = {
        "summary": output / "modis_lst_day_eda_summary_2005_2025.csv",
        "annual": output / "modis_lst_day_annual_statistics_2005_2025.csv",
        "seasonal": output / "modis_lst_day_seasonal_statistics_2005_2025.csv",
        "gaps": output / "modis_lst_day_missing_periods_2005_2025.csv",
    }
    summary.to_csv(paths["summary"], index=False, encoding="utf-8")
    annual.to_csv(paths["annual"], index=False, encoding="utf-8")
    seasonal.to_csv(paths["seasonal"], index=False, encoding="utf-8")
    gaps.to_csv(paths["gaps"], index=False, encoding="utf-8")
    save_figures(output, series)
    return paths


if __name__ == "__main__":
    PROJECT_ROOT = Path(r"D:\DATA\D\satellite-data-quality-anomaly-detection")
    FILES = run_exploration(PROJECT_ROOT)
    print("Analyses EDA sauvegardées :")
    for label, path in FILES.items():
        print(f"- {label}: {path}")

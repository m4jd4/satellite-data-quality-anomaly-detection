"""Phases 7–8 MODIS : tendance interannuelle et anomalies saisonnières robustes."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes


def load_valid_series(project_root: Path) -> pd.DataFrame:
    path = project_root / "results" / "modis_lst_day_qc_timeseries_2005_2025.csv"
    frame = pd.read_csv(path, parse_dates=["date"])
    series = frame.loc[frame.qc_acceptee.astype(str).str.lower() == "true"].copy()
    series["annee"] = series.date.dt.year
    series["doy"] = series.date.dt.dayofyear
    return series.sort_values("date", ignore_index=True)


def calculate_trend(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mann-Kendall (Kendall tau) et Sen's slope sur les moyennes annuelles."""
    annual = series.groupby("annee", as_index=False).temperature_c.mean().rename(columns={"temperature_c": "temperature_moyenne_c"})
    years = annual.annee.to_numpy()
    temperatures = annual.temperature_moyenne_c.to_numpy()
    sen_slope, intercept, _, _ = theilslopes(temperatures, years)
    tau, p_value = kendalltau(years, temperatures)
    direction = "hausse_significative" if p_value < 0.05 and sen_slope > 0 else "baisse_significative" if p_value < 0.05 else "pas_de_tendance_significative"
    annual["tendance_sen_c_par_an"] = sen_slope
    annual["temperature_tendance_c"] = intercept + sen_slope * annual.annee
    trend = pd.DataFrame([{
        "methode_tendance": "Mann-Kendall + Sen's slope",
        "nombre_annees": len(annual),
        "kendall_tau": tau,
        "p_value": p_value,
        "sen_slope_c_par_an": sen_slope,
        "direction": direction,
    }])
    return annual, trend


def robust_seasonal_baseline(series: pd.DataFrame, threshold: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcule une référence médiane/MAD pour le même jour MODIS de chaque année."""
    rows = []
    baseline_rows = []
    for doy, group in series.groupby("doy", sort=True):
        values = group.temperature_c.to_numpy(dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = 1.4826 * mad
        # Une série très stable peut avoir MAD=0 : fallback robuste pour éviter une division invalide.
        if scale < 0.05:
            scale = max(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 0.05)
        baseline_rows.append({"doy": doy, "reference_mediane_c": median, "mad": mad, "echelle_robuste_c": scale, "observations_reference": len(group)})
        for index, row in group.iterrows():
            deviation = float(row.temperature_c - median)
            # scale = 1.4826 × MAD, donc score = écart / scale équivaut à
            # 0.6745 × écart / MAD, la formule classique du Robust Z-score.
            score = deviation / scale
            category = "anomalie_positive" if score >= threshold else "anomalie_negative" if score <= -threshold else "normale"
            rows.append({
                **row.to_dict(),
                "reference_mediane_c": median,
                "mad": mad,
                "echelle_robuste_c": scale,
                "deviation_c": deviation,
                "robust_z_score": score,
                "statut_anomalie": category,
            })
    return pd.DataFrame(rows).sort_values("date", ignore_index=True), pd.DataFrame(baseline_rows)


def save_figures(output: Path, annotated: pd.DataFrame, annual: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(13, 5))
    axis.plot(annotated.date, annotated.temperature_c, color="#4c78a8", linewidth=0.8, label="LST Day observée")
    axis.plot(annotated.date, annotated.reference_mediane_c, color="#999999", linewidth=1, label="Référence saisonnière (médiane)")
    for category, color, label in [("anomalie_positive", "#d62728", "Anomalie positive"), ("anomalie_negative", "#1f77b4", "Anomalie négative")]:
        points = annotated[annotated.statut_anomalie == category]
        axis.scatter(points.date, points.temperature_c, c=color, s=28, label=label, zorder=3)
    axis.set(title="Anomalies thermiques MODIS après correction saisonnière", xlabel="Date", ylabel="LST Day (°C)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.autofmt_xdate()
    figure.savefig(output / "modis_lst_day_seasonal_anomalies_2005_2025.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(annual.annee, annual.temperature_moyenne_c, marker="o", label="Moyenne annuelle")
    axis.plot(annual.annee, annual.temperature_tendance_c, color="#d62728", label="Tendance Sen")
    axis.set(title="Tendance thermique interannuelle MODIS", xlabel="Année", ylabel="Température moyenne (°C)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.savefig(output / "modis_lst_day_trend_2005_2025.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_analysis(project_root: Path, threshold: float = 3.0) -> dict[str, Path]:
    series = load_valid_series(project_root)
    annual, trend = calculate_trend(series)
    annotated, baseline = robust_seasonal_baseline(series, threshold)
    anomaly_summary = pd.DataFrame([{
        "seuil_robust_z": threshold,
        "observations_analysees": len(annotated),
        "anomalies_total": int((annotated.statut_anomalie != "normale").sum()),
        "anomalies_positives": int((annotated.statut_anomalie == "anomalie_positive").sum()),
        "anomalies_negatives": int((annotated.statut_anomalie == "anomalie_negative").sum()),
    }])
    output = project_root / "results"
    output.mkdir(exist_ok=True)
    paths = {
        "trend": output / "modis_lst_day_trend_2005_2025.csv",
        "annual": output / "modis_lst_day_annual_trend_2005_2025.csv",
        "baseline": output / "modis_lst_day_seasonal_baseline_2005_2025.csv",
        "anomalies": output / "modis_lst_day_temporal_anomalies_2005_2025.csv",
        "summary": output / "modis_lst_day_anomaly_summary_2005_2025.csv",
    }
    trend.to_csv(paths["trend"], index=False, encoding="utf-8")
    annual.to_csv(paths["annual"], index=False, encoding="utf-8")
    baseline.to_csv(paths["baseline"], index=False, encoding="utf-8")
    annotated.loc[annotated.statut_anomalie != "normale"].to_csv(paths["anomalies"], index=False, encoding="utf-8")
    anomaly_summary.to_csv(paths["summary"], index=False, encoding="utf-8")
    save_figures(output, annotated, annual)
    return paths


if __name__ == "__main__":
    PROJECT_ROOT = Path(r"D:\DATA\D\satellite-data-quality-anomaly-detection")
    FILES = run_analysis(PROJECT_ROOT, threshold=3.0)
    print("Analyses de tendance et anomalies sauvegardées :")
    for name, path in FILES.items():
        print(f"- {name}: {path}")

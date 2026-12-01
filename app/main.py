"""Unified Satellite Data Quality & Silent Error Detection Dashboard.

Combines:
1. MODIS MOD11A2.061 Temporal Thermal Anomaly, ML & Multi-Site Analysis (2005-2025)
2. Landsat Level-1 Spatial Radiometric Anomaly Detection (ZIP / Band selector)

Run with:
    python -m streamlit run app/main.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.path import Path as MatplotlibPath
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.transform import xy
from rasterio.warp import transform as reproject_coordinates
from scipy.ndimage import find_objects, label, median_filter
from scipy.stats import kendalltau, theilslopes
import shapefile
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Satellite Data Quality & Silent Error Detection",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
QC_SERIES_FILE = RESULTS_DIR / "modis_lst_day_qc_timeseries_2005_2025.csv"
ANNUAL_TREND_FILE = RESULTS_DIR / "modis_lst_day_annual_trend_2005_2025.csv"
TREND_SUMMARY_FILE = RESULTS_DIR / "modis_lst_day_trend_2005_2025.csv"
MULTISITE_FILE = RESULTS_DIR / "modis_multisite_lst_2005_2025.csv"


# ==============================================================================
# MODIS HELPERS
# ==============================================================================
@st.cache_data
def load_qc_series(source) -> pd.DataFrame:
    df = pd.read_csv(source, parse_dates=["date"])
    if "qc_acceptee" in df.columns:
        df["qc_acceptee"] = df["qc_acceptee"].astype(str).str.lower() == "true"
    elif "qc_accepted" in df.columns:
        df["qc_acceptee"] = df["qc_accepted"].astype(str).str.lower() == "true"
    else:
        df["qc_acceptee"] = True
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    return df.sort_values("date", ignore_index=True)


@st.cache_data
def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_multisite_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df["qc_accepted"] = df["qc_accepted"].astype(str).str.lower() == "true"
    df["year"] = df["date"].dt.year
    return df.sort_values(["land_cover", "date"], ignore_index=True)


def compute_seasonal_anomalies(valid_series: pd.DataFrame, threshold: float) -> pd.DataFrame:
    records = []
    for _, group in valid_series.groupby("doy", sort=True):
        values = group["temperature_c"].to_numpy(dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = 1.4826 * mad
        if scale < 0.05:
            scale = max(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 0.05)

        for _, row in group.iterrows():
            deviation = float(row["temperature_c"] - median)
            score = deviation / scale
            status = "positive" if score >= threshold else ("negative" if score <= -threshold else "normal")
            records.append(
                {
                    "date": row["date"],
                    "year": int(row["year"]),
                    "doy": int(row["doy"]),
                    "temperature_c": float(row["temperature_c"]),
                    "reference_median_c": median,
                    "mad": mad,
                    "deviation_c": deviation,
                    "robust_z_score": score,
                    "status": status,
                    "longitude": float(row["longitude"]) if "longitude" in row else np.nan,
                    "latitude": float(row["latitude"]) if "latitude" in row else np.nan,
                }
            )
    return pd.DataFrame(records).sort_values("date", ignore_index=True)


def run_isolation_forest(analyzed: pd.DataFrame, contamination: float) -> pd.DataFrame:
    """Detect thermal anomalies using Isolation Forest with cyclical seasonality features."""
    df = analyzed.copy()
    angle = 2.0 * np.pi * df["doy"] / 365.25
    features = np.column_stack([df["temperature_c"].to_numpy(), np.sin(angle), np.cos(angle)])
    scaled = StandardScaler().fit_transform(features)
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    preds = model.fit_predict(scaled)
    df["ml_anomaly"] = preds == -1
    df["ml_score"] = -model.decision_function(scaled)
    return df


def plot_seasonal_series(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["temperature_c"],
            mode="lines",
            name="Observed LST Day",
            line={"color": "#4c78a8", "width": 1.3},
            hovertemplate="Date: %{x|%Y-%m-%d}<br>LST: %{y:.2f} °C<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["reference_median_c"],
            mode="lines",
            name="Seasonal baseline (median)",
            line={"color": "#888888", "width": 1.2, "dash": "dot"},
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Baseline: %{y:.2f} °C<extra></extra>",
        )
    )
    for status, color, lbl in [
        ("positive", "#d62728", "Positive anomaly"),
        ("negative", "#1f77b4", "Negative anomaly"),
    ]:
        subset = df[df["status"] == status]
        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["temperature_c"],
                mode="markers",
                name=lbl,
                marker={"color": color, "size": 7, "line": {"width": 0.5, "color": "white"}},
                customdata=np.stack([subset["deviation_c"], subset["robust_z_score"]], axis=-1)
                if not subset.empty
                else None,
                hovertemplate=(
                    "Date: %{x|%Y-%m-%d}<br>LST: %{y:.2f} °C<br>"
                    "Deviation: %{customdata[0]:+.2f} °C<br>Robust Z: %{customdata[1]:+.2f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        height=430,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Date",
        yaxis_title="LST Day (°C)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="closest",
        template="plotly_white",
    )
    return fig


def plot_ml_comparison(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["temperature_c"],
            mode="lines",
            name="Observed LST Day",
            line={"color": "#9aa5b1", "width": 1.1},
        )
    )
    ml_only = df[df["ml_anomaly"] & (df["status"] == "normal")]
    both = df[df["ml_anomaly"] & (df["status"] != "normal")]
    stat_only = df[(~df["ml_anomaly"]) & (df["status"] != "normal")]

    for subset, name, color, symbol in [
        (both, "Both (Z-score + Isolation Forest)", "#d62728", "diamond"),
        (ml_only, "Isolation Forest only", "#ff7f0e", "circle"),
        (stat_only, "Robust Z-score only", "#1f77b4", "x"),
    ]:
        if not subset.empty:
            fig.add_trace(
                go.Scatter(
                    x=subset["date"],
                    y=subset["temperature_c"],
                    mode="markers",
                    name=name,
                    marker={"color": color, "size": 8, "symbol": symbol},
                    hovertemplate="Date: %{x|%Y-%m-%d}<br>LST: %{y:.2f} °C<extra></extra>",
                )
            )
    fig.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Date",
        yaxis_title="LST Day (°C)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        template="plotly_white",
    )
    return fig


def plot_multisite_series(df: pd.DataFrame) -> go.Figure:
    colors = {
        "Urban": "#d62728",
        "Agricultural": "#2ca02c",
        "Bare Soil": "#ff7f0e",
        "Mountain": "#1f77b4",
    }
    fig = go.Figure()
    for lc, group in df.groupby("land_cover", sort=True):
        annual = group.groupby("year", as_index=False)["temperature_c"].mean()
        fig.add_trace(
            go.Scatter(
                x=annual["year"],
                y=annual["temperature_c"],
                mode="lines+markers",
                name=lc,
                line={"color": colors.get(lc), "width": 2},
                marker={"size": 5},
                hovertemplate=f"{lc}<br>Year: %{{x}}<br>Mean LST: %{{y:.2f}} °C<extra></extra>",
            )
        )
    fig.update_layout(
        height=400,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Year",
        yaxis_title="Annual Mean LST Day (°C)",
        xaxis={"dtick": 2, "tickformat": "d"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        template="plotly_white",
    )
    return fig


def plot_zscore_series(df: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["robust_z_score"],
            mode="lines",
            name="Robust Z-score",
            line={"color": "#333333", "width": 1.1},
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Z-score: %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color="#d62728", annotation_text=f"+{threshold:.1f}")
    fig.add_hline(y=-threshold, line_dash="dash", line_color="#1f77b4", annotation_text=f"-{threshold:.1f}")
    fig.update_layout(
        height=320,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        xaxis_title="Date",
        yaxis_title="Robust Z-score",
        template="plotly_white",
    )
    return fig


def plot_annual_trend(annual: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=annual["annee"],
            y=annual["temperature_moyenne_c"],
            mode="lines+markers",
            name="Annual mean LST",
            line={"color": "#4c78a8", "width": 2},
            marker={"size": 6},
            hovertemplate="Year: %{x}<br>Mean LST: %{y:.2f} °C<extra></extra>",
        )
    )
    if "temperature_tendance_c" in annual.columns:
        fig.add_trace(
            go.Scatter(
                x=annual["annee"],
                y=annual["temperature_tendance_c"],
                mode="lines",
                name="Sen's slope trend",
                line={"color": "#d62728", "width": 2, "dash": "dash"},
                hovertemplate="Year: %{x}<br>Trend: %{y:.2f} °C<extra></extra>",
            )
        )
    fig.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Year",
        yaxis_title="Mean LST Day (°C)",
        xaxis={"dtick": 2, "tickformat": "d"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        template="plotly_white",
    )
    return fig


def render_modis_page() -> None:
    st.title("MODIS LST Day — Thermal Quality & Anomaly Analysis")
    st.caption(
        "MOD11A2.061 (8-day, 1 km) | QC_Day filtering, seasonal median/MAD baseline, "
        "Isolation Forest ML, and multi-site land cover comparison"
    )

    with st.sidebar:
        st.subheader("Data Source")
        uploaded_csv = st.file_uploader("Upload custom MODIS CSV (optional)", type="csv")

    if uploaded_csv is not None:
        raw_df = load_qc_series(uploaded_csv)
        annual_df = None
        trend_summary = None
    else:
        if not QC_SERIES_FILE.exists():
            st.error(f"Missing default input file: `{QC_SERIES_FILE.relative_to(PROJECT_ROOT)}`.")
            return
        raw_df = load_qc_series(QC_SERIES_FILE)
        annual_df = load_optional_csv(ANNUAL_TREND_FILE)
        trend_summary = load_optional_csv(TREND_SUMMARY_FILE)

    min_year, max_year = int(raw_df["year"].min()), int(raw_df["year"].max())
    with st.sidebar:
        st.subheader("Analysis Parameters")
        year_range = st.slider("Year range", min_year, max_year, (min_year, max_year))
        threshold = st.slider("Robust Z-score threshold", 2.0, 6.0, 3.0, 0.25)
        contamination = st.slider("Isolation Forest contamination", 0.01, 0.10, 0.03, 0.01)
        status_filter = st.multiselect(
            "Anomaly types in table",
            options=["positive", "negative"],
            default=["positive", "negative"],
        )

    filtered_raw = raw_df[(raw_df["year"] >= year_range[0]) & (raw_df["year"] <= year_range[1])]
    valid_series = filtered_raw[filtered_raw["qc_acceptee"]].copy()
    if valid_series.empty:
        st.warning("No QC-accepted observations found in the selected period.")
        return

    analyzed = compute_seasonal_anomalies(valid_series, threshold)
    ml_analyzed = run_isolation_forest(analyzed, contamination)
    anomalies = analyzed[analyzed["status"].isin(status_filter)].copy()

    acceptance_rate = 100.0 * len(valid_series) / len(filtered_raw)
    pos_count = int((analyzed["status"] == "positive").sum())
    neg_count = int((analyzed["status"] == "negative").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total observations", f"{len(filtered_raw):,}")
    c2.metric("QC accepted", f"{len(valid_series):,} ({acceptance_rate:.1f}%)")
    c3.metric("Z-score anomalies", f"{pos_count + neg_count}")
    c4.metric("ML anomalies", f"{int(ml_analyzed['ml_anomaly'].sum())}")
    c5.metric("Max |Z-score|", f"{analyzed['robust_z_score'].abs().max():.2f}")

    st.subheader("Seasonal Baseline & Detected Anomalies")
    st.plotly_chart(plot_seasonal_series(analyzed), use_container_width=True)

    tab_zscore, tab_ml, tab_multisite, tab_trend, tab_qc, tab_location = st.tabs(
        [
            "Robust Z-score",
            "ML (Isolation Forest)",
            "Multi-Site Comparison",
            "Interannual Trend",
            "QC Breakdown",
            "Pixel Location",
        ]
    )

    with tab_zscore:
        st.plotly_chart(plot_zscore_series(analyzed, threshold), use_container_width=True)
        with st.expander("Threshold sensitivity (3, 4, 5)"):
            sens_rows = [
                {
                    "threshold": t,
                    "total_anomalies": int((analyzed["robust_z_score"].abs() >= t).sum()),
                    "positive": int((analyzed["robust_z_score"] >= t).sum()),
                    "negative": int((analyzed["robust_z_score"] <= -t).sum()),
                }
                for t in (3.0, 4.0, 5.0)
            ]
            st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

    with tab_ml:
        st.caption(
            "Unsupervised Isolation Forest trained on LST Day and cyclical seasonality "
            "(sin/cos day-of-year) compared against Robust Z-score anomalies."
        )
        st.plotly_chart(plot_ml_comparison(ml_analyzed), use_container_width=True)
        both_count = int((ml_analyzed["ml_anomaly"] & (ml_analyzed["status"] != "normal")).sum())
        ml_only_count = int((ml_analyzed["ml_anomaly"] & (ml_analyzed["status"] == "normal")).sum())
        stat_only_count = int(((~ml_analyzed["ml_anomaly"]) & (ml_analyzed["status"] != "normal")).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Confirmed by both", both_count)
        m2.metric("Isolation Forest only", ml_only_count)
        m3.metric("Robust Z-score only", stat_only_count)

    with tab_multisite:
        ms_df = load_multisite_csv(MULTISITE_FILE)
        if ms_df is None:
            st.info(
                "Run `python scripts/modis_multisite_timeseries.py` to generate "
                "`results/modis_multisite_lst_2005_2025.csv`."
            )
        else:
            ms_sub = ms_df[(ms_df["year"] >= year_range[0]) & (ms_df["year"] <= year_range[1])]
            ms_valid = ms_sub[ms_sub["qc_accepted"]]
            st.plotly_chart(plot_multisite_series(ms_valid), use_container_width=True)

            stats_rows = []
            for lc, grp in ms_sub.groupby("land_cover", sort=True):
                v = grp[grp["qc_accepted"]]
                annual_means = v.groupby("year")["temperature_c"].mean().sort_index()
                if len(annual_means) >= 3:
                    slope, _, _, _ = theilslopes(annual_means.to_numpy(), annual_means.index.to_numpy())
                    _, p_val = kendalltau(annual_means.index.to_numpy(), annual_means.to_numpy())
                else:
                    slope, p_val = np.nan, np.nan
                stats_rows.append(
                    {
                        "Land Cover": lc,
                        "QC Acceptance (%)": round(100.0 * len(v) / len(grp), 2),
                        "Mean LST (°C)": round(float(v["temperature_c"].mean()), 2),
                        "Std LST (°C)": round(float(v["temperature_c"].std()), 2),
                        "Sen's Slope (°C/yr)": round(float(slope), 4) if np.isfinite(slope) else np.nan,
                        "Mann-Kendall p-value": round(float(p_val), 4) if np.isfinite(p_val) else np.nan,
                    }
                )
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

    with tab_trend:
        if annual_df is not None:
            annual_sub = annual_df[
                (annual_df["annee"] >= year_range[0]) & (annual_df["annee"] <= year_range[1])
            ]
            st.plotly_chart(plot_annual_trend(annual_sub), use_container_width=True)
            if trend_summary is not None and not trend_summary.empty:
                row = trend_summary.iloc[0]
                t1, t2, t3 = st.columns(3)
                t1.metric("Sen's slope", f"{row['sen_slope_c_par_an']:+.4f} °C/yr")
                t2.metric("Kendall tau", f"{row['kendall_tau']:.3f}")
                t3.metric("p-value", f"{row['p_value']:.4f}")
        else:
            st.info("Annual trend summary is available for the default dataset.")
            
            with tab_qc:
                if "motif_qc" in filtered_raw.columns:
                    qc_labels = { 
                       "acceptee": "Accepted (QC passed)",
                       "QC_erreur_LST_trop_elevee": "Rejected: LST error too high",
                       "QC_qualite_LST_insuffisante": "Rejected: Insufficient LST quality",
                       "QC_qualite_donnees_insuffisante": "Rejected: Insufficient data quality",
                       "LST_NoData": "NoData (missing LST)",
                       "QC_hors_emprise": "QC out of bounds",
                    }
                    qc_counts = filtered_raw["motif_qc"].replace(qc_labels).value_counts().reset_index()
                    qc_counts.columns = ["QC status", "Observations"]
                    qc_counts["Share (%)"] = (100.0 * qc_counts["Observations"] / len(filtered_raw)).round(2)
                    st.dataframe(qc_counts, use_container_width=True, hide_index=True)
                else:
                    st.info("No `motif_qc` column found in the uploaded CSV.")

    with tab_location:
        if "latitude" in valid_series.columns and "longitude" in valid_series.columns:
            lon = float(valid_series["longitude"].iloc[0])
            lat = float(valid_series["latitude"].iloc[0])
            st.caption(f"Analyzed pixel coordinates (WGS84): latitude {lat:.4f}, longitude {lon:.4f}")
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=5)
        else:
            st.info("No coordinate columns (`latitude`, `longitude`) found.")

    st.subheader("Flagged Anomalies")
    display_cols = [
        "date", "temperature_c", "reference_median_c", "deviation_c",
        "robust_z_score", "status", "longitude", "latitude",
    ]
    sorted_anomalies = anomalies.sort_values("robust_z_score", key=np.abs, ascending=False)
    st.dataframe(sorted_anomalies[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        label="Download anomalies (CSV)",
        data=sorted_anomalies[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"modis_anomalies_{year_range[0]}_{year_range[1]}_z{threshold:.1f}.csv",
        mime="text/csv",
    )


# ==============================================================================
# LANDSAT HELPERS
# ==============================================================================
def list_zip_tiffs(uploaded_file) -> list[str]:
    uploaded_file.seek(0)
    with ZipFile(uploaded_file) as archive:
        return sorted(
            {
                m.filename
                for m in archive.infolist()
                if not m.is_dir() and m.filename.lower().endswith((".tif", ".tiff"))
            },
            key=str.lower,
        )


def extract_selected_members(uploaded_file, member_names: list[str], destination: Path) -> list[Path]:
    uploaded_file.seek(0)
    extracted: list[Path] = []
    root = destination.resolve()
    with ZipFile(uploaded_file) as archive:
        for name in member_names:
            target = (destination / name).resolve()
            if root not in target.parents and target != root:
                raise ValueError("Archive contains an unsafe file path.")
            archive.extract(name, destination)
            extracted.append(target)
    return extracted


def read_band(path: Path, analysis_step: int):
    with rasterio.open(path) as src:
        height = max(1, int(np.ceil(src.height / analysis_step)))
        width = max(1, int(np.ceil(src.width / analysis_step)))
        image = (
            src.read(1, out_shape=(height, width), resampling=Resampling.nearest, masked=True)
            .astype("float32")
            .filled(np.nan)
        )
        affine = src.transform * Affine.scale(src.width / width, src.height / height)
        return image, affine, src.crs


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - center)))
    std = float(np.nanstd(values))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 0.25 * std:
        scale = std
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale 
    

def qa_invalid_mask(qa_path: Path | None, expected_shape: tuple[int, int], exclude_water: bool) -> np.ndarray:
    if qa_path is None:
        return np.zeros(expected_shape, dtype=bool)
    with rasterio.open(qa_path) as source:
        qa = source.read(1, out_shape=expected_shape, resampling=Resampling.nearest)
    if qa.shape != expected_shape:
        return np.zeros(expected_shape, dtype=bool)
    rejected_bits = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    if exclude_water:
        rejected_bits |= 1 << 7
    return (qa & rejected_bits) != 0


def local_residuals_by_blocks(image: np.ndarray, valid: np.ndarray, window_size: int, block_size: int = 1024):
    fill_value = float(np.nanmedian(image[valid]))
    height, width = image.shape
    residuals = np.full(image.shape, np.nan, dtype=np.float32)
    halo = window_size // 2
    for row_start in range(0, height, block_size):
        row_end = min(row_start + block_size, height)
        for col_start in range(0, width, block_size):
            col_end = min(col_start + block_size, width)
            hrs, hre = max(0, row_start - halo), min(height, row_end + halo)
            hcs, hce = max(0, col_start - halo), min(width, col_end + halo)
            tile = np.where(valid[hrs:hre, hcs:hce], image[hrs:hre, hcs:hce], fill_value)
            local_median = median_filter(tile, size=window_size, mode="nearest")
            crs_r, cre_r = row_start - hrs, row_end - hrs
            crs_c, cre_c = col_start - hcs, col_end - hcs
            residuals[row_start:row_end, col_start:col_end] = (
                image[row_start:row_end, col_start:col_end] - local_median[crs_r:cre_r, crs_c:cre_c]
            )
    residuals[~valid] = np.nan
    return residuals


def detect_anomalies(image: np.ndarray, excluded: np.ndarray, threshold: float, method: str, window_size: int):
    valid = np.isfinite(image) & (image > 0) & ~excluded
    if not valid.any():
        raise ValueError("No valid pixels found in the selected band.")
    if method == "Local residual (recommended)":
        score_image = local_residuals_by_blocks(image, valid, window_size)
        center, scale = robust_location_scale(score_image[valid])
        np.subtract(score_image, center, out=score_image)
        np.divide(score_image, scale, out=score_image)
        np.abs(score_image, out=score_image)
        score_image[~valid] = np.nan
        anomaly_mask = valid & (score_image >= threshold)
        unit = "local neighborhood residual"
    else:
        center, scale = robust_location_scale(image[valid])
        score_image = np.full(image.shape, np.nan, dtype=np.float32)
        np.subtract(image, center, out=score_image, where=valid)
        np.divide(score_image, scale, out=score_image, where=valid)
        np.abs(score_image, out=score_image, where=valid)
        anomaly_mask = valid & (score_image >= threshold)
        unit = "band value"
    labels, count = label(anomaly_mask, structure=np.ones((3, 3), dtype=int))
    return anomaly_mask, labels, count, score_image, center, scale, unit, valid


def geojson_bytes(results: pd.DataFrame) -> bytes:
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
            "properties": {k: v for k, v in row.items() if k not in {"longitude", "latitude"}},
        }
        for row in results.dropna(subset=["longitude", "latitude"]).to_dict("records")
    ]
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False).encode("utf-8")


def build_results(image, labels, region_count, score_image, affine, crs, min_region_size):
    columns = [
        "region_id", "pixel_x", "pixel_y", "region_pixels", "value",
        "robust_score", "x_source", "y_source", "longitude", "latitude",
    ]
    if region_count == 0:
        return pd.DataFrame(columns=columns)
    counts = np.bincount(labels.ravel())
    rows = []
    for region_id, sl in enumerate(find_objects(labels), start=1):
        if sl is None or counts[region_id] < min_region_size:
            continue
        local_y, local_x = np.where(labels[sl] == region_id)
        y, x = local_y + sl[0].start, local_x + sl[1].start
        best = int(np.nanargmax(score_image[y, x]))
        row, col = int(y[best]), int(x[best])
        x_coord, y_coord = xy(affine, row, col, offset="center")
        rows.append(
            {
                "region_id": region_id,
                "pixel_x": col,
                "pixel_y": row,
                "region_pixels": int(counts[region_id]),
                "value": float(image[row, col]),
                "robust_score": float(score_image[row, col]),
                "x_source": float(x_coord),
                "y_source": float(y_coord),
                "longitude": np.nan,
                "latitude": np.nan,
            }
        )
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty and crs:
        lon, lat = reproject_coordinates(crs, "EPSG:4326", df["x_source"].tolist(), df["y_source"].tolist())
        df["longitude"], df["latitude"] = lon, lat
    return df.sort_values("robust_score", ascending=False, ignore_index=True)


def plot_image(image, results, title):
    low, high = np.nanpercentile(image, [2, 98])
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.imshow(image, cmap="gray", vmin=low, vmax=high)
    if not results.empty:
        axis.scatter(results.pixel_x, results.pixel_y, marker="x", c="red", s=65, linewidths=1.8, label="Anomalies")
        axis.legend()
    axis.set(title=title, xlabel="Pixel X", ylabel="Pixel Y")
    return figure


def scene_footprint(image_shape, affine, crs):
    if crs is None:
        return None
    h, w = image_shape
    source_x, source_y = xy(affine, [0, 0, h, h, 0], [0, w, w, 0, 0], offset="ul")
    lon, lat = reproject_coordinates(crs, "EPSG:4326", source_x, source_y)
    return np.asarray(lon), np.asarray(lat)


def plot_footprint_map(footprint, results, shapefile_path: Path | None):
    figure, axis = plt.subplots(figsize=(10, 7))
    if shapefile_path and shapefile_path.exists():
        reader = shapefile.Reader(str(shapefile_path))
        for shape in reader.shapes():
            pts = np.asarray(shape.points)
            for s, e in zip(list(shape.parts) + [len(pts)], list(shape.parts[1:]) + [len(pts)]):
                axis.plot(pts[s:e, 0], pts[s:e, 1], color="#5a5a5a", linewidth=0.6)
    if footprint is not None:
        lon, lat = footprint
        axis.fill(lon, lat, color="#3182bd", alpha=0.25, label="Landsat footprint")
        axis.plot(lon, lat, color="#08519c", linewidth=1.5)
    if not results.empty:
        axis.scatter(results.longitude, results.latitude, marker="x", c="red", s=60, label="Anomalies")
    axis.set(title="Scene Footprint and Detected Anomalies", xlabel="Longitude", ylabel="Latitude")
    axis.grid(alpha=0.25)
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(loc="best")
    return figure


def filter_to_boundary(results: pd.DataFrame, shapefile_path: Path | None):
    if results.empty or shapefile_path is None or not shapefile_path.exists():
        return results, 0
    coords = results[["longitude", "latitude"]].to_numpy()
    known = np.isfinite(coords).all(axis=1)
    inside = np.zeros(len(results), dtype=bool)
    reader = shapefile.Reader(str(shapefile_path))
    for shape in reader.shapes():
        pts = np.asarray(shape.points)
        parts = list(shape.parts) + [len(pts)]
        for s, e in zip(parts[:-1], parts[1:]):
            if e - s >= 3:
                inside |= MatplotlibPath(pts[s:e]).contains_points(coords)
    keep = inside | ~known
    return results.loc[keep].reset_index(drop=True), int((~keep).sum())


def spectral_band_members(member_names: list[str]) -> list[str]:
    return [n for n in member_names if re.search(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", Path(n).name, re.IGNORECASE)]


def matching_qa_member(band_member: str, all_members: list[str]) -> str | None:
    prefix = re.sub(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", "", Path(band_member).name, flags=re.IGNORECASE)
    target = f"{prefix}_QA_PIXEL"
    return next((n for n in all_members if Path(n).stem.upper() == target.upper()), None)


def render_landsat_page() -> None:
    st.title("Landsat Silent Anomaly Detection")
    st.caption("Detects localized radiometric outliers using local median residuals or global MAD statistics.")

    with st.sidebar:
        st.subheader("Landsat Parameters")
        region_mode = st.radio("Geographic scope", ["Global (any region)", "Morocco (case study)"], index=0)
        threshold = st.slider("Robust threshold (z-score)", 2.0, 10.0, 4.0, 0.1)
        method = st.radio("Method", ["Local residual (recommended)", "Global distribution"])
        analysis_step = st.select_slider("Subsampling step", options=[1, 2, 4, 8], value=2)
        window_size = st.select_slider(
            "Local window size",
            options=[3, 5, 7, 9],
            value=3,
            disabled=method != "Local residual (recommended)",
        )
        min_region_size = st.number_input("Minimum region size (pixels)", 1, 10_000, 5)
        edge_margin = st.number_input("Edge margin to mask (source pixels)", 0, 2_000, 150, 10)
        exclude_water = st.checkbox("Exclude water (QA_PIXEL)", value=True)

    uploaded = st.file_uploader("Upload a Landsat ZIP archive or a single GeoTIFF band", type=["zip", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload a Landsat ZIP archive (or a single `.tif` band) to start.")
        return

    use_morocco_filter = region_mode == "Morocco (case study)"
    country_shape_path = None
    if use_morocco_filter:
        shapes = list((PROJECT_ROOT / "data" / "shapefiles" / "maroc").glob("*.shp"))
        country_shape_path = shapes[0] if shapes else None

    try:
        is_zip = uploaded.name.lower().endswith(".zip")
        qa_member = None

        if is_zip:
            all_tiff_members = list_zip_tiffs(uploaded)
            if not all_tiff_members:
                st.error("No TIFF (.tif / .tiff) files found in the archive.")
                return
            band_members = spectral_band_members(all_tiff_members) or all_tiff_members
            lookup = {Path(name).name: name for name in band_members}
            selected_name = st.selectbox("Select band", list(lookup))
            selected_member = lookup[selected_name]
            qa_member = matching_qa_member(selected_member, all_tiff_members)
        else:
            selected_name = uploaded.name

        with st.spinner("Processing band and running anomaly detection..."):
            with TemporaryDirectory(prefix="landsat_") as folder:
                folder_path = Path(folder)
                if is_zip:
                    members = [selected_member] + ([qa_member] if qa_member else [])
                    extracted = extract_selected_members(uploaded, members, folder_path)
                    band_path = extracted[0]
                    qa_path = extracted[1] if qa_member else None
                else:
                    band_path = folder_path / uploaded.name
                    band_path.write_bytes(uploaded.getvalue())
                    qa_path = None

                image, affine, crs = read_band(band_path, int(analysis_step))
                excluded = qa_invalid_mask(qa_path, image.shape, exclude_water)
                raw_valid_pixels = int((np.isfinite(image) & (image > 0)).sum())
                qa_excluded_pixels = int(excluded.sum())
                margin = int(np.ceil(edge_margin / analysis_step))
                if margin:
                    excluded[:margin, :] = True
                    excluded[-margin:, :] = True
                    excluded[:, :margin] = True
                    excluded[:, -margin:] = True

                anomaly_mask, labels, count, score_image, center, scale, unit, valid = detect_anomalies(
                    image, excluded, threshold, method, int(window_size)
                )
                results = build_results(image, labels, count, score_image, affine, crs, int(min_region_size))
                if use_morocco_filter and country_shape_path:
                    results, regions_outside = filter_to_boundary(results, country_shape_path)
                else:
                    regions_outside = 0
    except (ValueError, rasterio.errors.RasterioError, OSError) as error:
        st.error(f"Failed to process file: {error}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Valid pixels", f"{valid.sum():,}")
    c2.metric("Anomaly regions", len(results))
    c3.metric("Threshold", f"{threshold:.1f}")
    c4, c5, c6 = st.columns(3)
    c4.metric("Anomaly rate", f"{100 * anomaly_mask.sum() / valid.sum():.4f}%")
    c5.metric("Min / Max value", f"{np.nanmin(image[valid]):.0f} / {np.nanmax(image[valid]):.0f}")
    c6.metric("Max score", f"{np.nanmax(score_image):.2f}")

    if qa_member:
        st.caption(
            f"QA_PIXEL: {qa_excluded_pixels:,} pixels masked out of {raw_valid_pixels:,} "
            f"(water excluded: {'yes' if exclude_water else 'no'}). Step: {analysis_step}."
        )
    else:
        st.caption("QA_PIXEL band not found (single band or archive without QA_PIXEL).")

    left, right = st.columns(2)
    with left:
        st.pyplot(plot_image(image, pd.DataFrame(), f"Original band: {selected_name}"), clear_figure=True)
    with right:
        st.pyplot(plot_image(image, results, "Detected anomalies"), clear_figure=True)

    band_stem = Path(selected_name).stem
    st.subheader("Anomalies and Export")
    b1, b2 = st.columns(2)
    b1.download_button(
        "Download CSV",
        results.to_csv(index=False).encode("utf-8"),
        f"{band_stem}_anomalies.csv",
        "text/csv",
    )
    b2.download_button(
        "Download GeoJSON (QGIS)",
        geojson_bytes(results),
        f"{band_stem}_anomalies.geojson",
        "application/geo+json",
    )

    footprint = scene_footprint(image.shape, affine, crs)
    st.subheader("Regional Map" if use_morocco_filter else "Scene Footprint Map")
    if footprint is not None:
        st.pyplot(plot_footprint_map(footprint, results, country_shape_path), clear_figure=True)
    else:
        st.warning("CRS metadata missing: map cannot be generated.")

    if results.empty:
        st.success("No anomalies exceeded the selected threshold.")
    else:
        st.dataframe(
            results.round({"value": 3, "robust_score": 3, "longitude": 6, "latitude": 6}),
            use_container_width=True,
        )
        geographic = results.dropna(subset=["latitude", "longitude"])
        if not geographic.empty:
            st.subheader("Interactive Map")
            st.map(geographic.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])


# ==============================================================================
# NAVIGATION
# ==============================================================================
with st.sidebar:
    st.title("Satellite Quality Lab")
    module = st.radio(
        "Select Analysis Module",
        [
            "MODIS Temporal Analysis (2005–2025)",
            "Landsat Spatial Analysis (ZIP / GeoTIFF)",
        ],
    )
    st.divider()

if module.startswith("MODIS"):
    render_modis_page()
else:
    render_landsat_page()
"""MODIS MOD11A2.061 thermal anomaly and trend analysis dashboard.

Run with:
    python -m streamlit run app/modis_dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

QC_SERIES_FILE = RESULTS_DIR / "modis_lst_day_qc_timeseries_2005_2025.csv"
ANNUAL_TREND_FILE = RESULTS_DIR / "modis_lst_day_annual_trend_2005_2025.csv"
TREND_SUMMARY_FILE = RESULTS_DIR / "modis_lst_day_trend_2005_2025.csv"


@st.cache_data
def load_qc_series(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["qc_acceptee"] = df["qc_acceptee"].astype(str).str.lower() == "true"
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    return df.sort_values("date", ignore_index=True)


@st.cache_data
def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def compute_seasonal_anomalies(
    valid_series: pd.DataFrame, threshold: float
) -> pd.DataFrame:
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
            if score >= threshold:
                status = "positive"
            elif score <= -threshold:
                status = "negative"
            else:
                status = "normal"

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
                    "longitude": float(row["longitude"]),
                    "latitude": float(row["latitude"]),
                }
            )
    return pd.DataFrame(records).sort_values("date", ignore_index=True)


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

    for status, color, label in [
        ("positive", "#d62728", "Positive anomaly"),
        ("negative", "#1f77b4", "Negative anomaly"),
    ]:
        subset = df[df["status"] == status]
        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["temperature_c"],
                mode="markers",
                name=label,
                marker={"color": color, "size": 7, "line": {"width": 0.5, "color": "white"}},
                customdata=np.stack([subset["deviation_c"], subset["robust_z_score"]], axis=-1),
                hovertemplate=(
                    "Date: %{x|%Y-%m-%d}<br>"
                    "LST: %{y:.2f} °C<br>"
                    "Deviation: %{customdata[0]:+.2f} °C<br>"
                    "Robust Z: %{customdata[1]:+.2f}<extra></extra>"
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


def main() -> None:
    st.set_page_config(page_title="MODIS Thermal Anomaly Analysis", layout="wide")
    st.title("MODIS LST Day — Thermal Quality & Anomaly Analysis")
    st.caption("MOD11A2.061 (8-day, 1 km) | QC_Day filtering, seasonal median/MAD baseline, and Mann-Kendall trend")

    if not QC_SERIES_FILE.exists():
        st.error(
            f"Missing input file: `{QC_SERIES_FILE.relative_to(PROJECT_ROOT)}`. "
            "Run `python scripts/modis_qc_timeseries.py` first."
        )
        return

    raw_df = load_qc_series(QC_SERIES_FILE)
    annual_df = load_optional_csv(ANNUAL_TREND_FILE)
    trend_summary = load_optional_csv(TREND_SUMMARY_FILE)

    min_year, max_year = int(raw_df["year"].min()), int(raw_df["year"].max())

    with st.sidebar:
        st.header("Analysis Parameters")
        year_range = st.slider("Year range", min_year, max_year, (min_year, max_year))
        threshold = st.slider("Robust Z-score threshold", 2.0, 6.0, 3.0, 0.25)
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
    anomalies = analyzed[analyzed["status"].isin(status_filter)].copy()

    acceptance_rate = 100.0 * len(valid_series) / len(filtered_raw)
    pos_count = int((analyzed["status"] == "positive").sum())
    neg_count = int((analyzed["status"] == "negative").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total observations", f"{len(filtered_raw):,}")
    c2.metric("QC accepted", f"{len(valid_series):,} ({acceptance_rate:.1f}%)")
    c3.metric("Total anomalies", f"{pos_count + neg_count}")
    c4.metric("Positive / Negative", f"{pos_count} / {neg_count}")
    c5.metric("Max |Z-score|", f"{analyzed['robust_z_score'].abs().max():.2f}")

    st.subheader("Seasonal Baseline & Detected Anomalies")
    st.plotly_chart(plot_seasonal_series(analyzed), use_container_width=True)

    tab_zscore, tab_trend, tab_qc, tab_location = st.tabs(
        ["Robust Z-score", "Interannual Trend", "QC Breakdown", "Pixel Location"]
    )

    with tab_zscore:
        st.plotly_chart(plot_zscore_series(analyzed, threshold), use_container_width=True)
        with st.expander("Threshold sensitivity (3, 4, 5)"):
            sens_rows = []
            for t in (3.0, 4.0, 5.0):
                scores = analyzed["robust_z_score"]
                sens_rows.append(
                    {
                        "threshold": t,
                        "total_anomalies": int((scores.abs() >= t).sum()),
                        "positive": int((scores >= t).sum()),
                        "negative": int((scores <= -t).sum()),
                    }
                )
            st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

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
            st.info("Run `python scripts/modis_trend_anomalies.py` to generate interannual trend metrics.")

    with tab_qc:
        qc_counts = filtered_raw["motif_qc"].value_counts().reset_index()
        qc_counts.columns = ["QC status", "Observations"]
        qc_counts["Share (%)"] = (100.0 * qc_counts["Observations"] / len(filtered_raw)).round(2)
        st.dataframe(qc_counts, use_container_width=True, hide_index=True)

    with tab_location:
        lon = float(valid_series["longitude"].iloc[0])
        lat = float(valid_series["latitude"].iloc[0])
        st.caption(f"Analyzed pixel coordinates (WGS84): latitude {lat:.4f}, longitude {lon:.4f}")
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=5)

    st.subheader("Flagged Anomalies")
    display_cols = [
        "date",
        "temperature_c",
        "reference_median_c",
        "deviation_c",
        "robust_z_score",
        "status",
        "longitude",
        "latitude",
    ]
    sorted_anomalies = anomalies.sort_values("robust_z_score", key=np.abs, ascending=False)
    st.dataframe(sorted_anomalies[display_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="Download anomalies (CSV)",
        data=sorted_anomalies[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"modis_anomalies_{year_range[0]}_{year_range[1]}_z{threshold:.1f}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
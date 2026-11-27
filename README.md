# Satellite Data Quality & Silent Error Detection

A multi-scale remote sensing quality control framework designed to detect **silent thermal and radiometric anomalies** that bypass official satellite QA/QC bit-masks.

The project combines two complementary Earth Observation scales over Morocco using a unified robust statistical approach (**Median + Median Absolute Deviation**):
- **Landsat (Spatial, 30 m):** Scene-level spatial anomaly detection using local neighborhood MAD filtering after `QA_PIXEL` screening.
- **MODIS MOD11A2.061 (Temporal, 1 km, 8-day):** Long-term (2005–2025) Land Surface Temperature (LST Day) monitoring using `QC_Day` bit-mask decoding, seasonal Median/MAD baselines, and interannual trend analysis.

---

## Methodology

1. **Official Quality Screening:**
   - **Landsat:** Filters clouds, cloud shadows, and invalid pixels via `QA_PIXEL`.
   - **MODIS:** Converts raw DN values to degrees Celsius ($T = \text{DN} \times 0.02 - 273.15$) and decodes `QC_Day` bit-flags (`mandatory_quality`, `data_quality`, and `lst_error_class`).
2. **Robust Anomaly Detection (Silent Errors):**
   - Computes a **Robust Z-score** using the median and MAD ($\text{scale} = 1.4826 \times \text{MAD}$) to avoid distortion from extreme outliers.
   - Evaluates threshold sensitivity across standard cutoffs ($\vert{}Z\vert{} \ge 3, 4, 5$).
3. **Interannual Trend Analysis (MODIS):**
   - Applies non-parametric **Mann-Kendall** significance testing and **Sen's slope** estimation on annual mean LST.

---

## Project Structure

```text
satellite-data-quality-anomaly-detection/
├── app/
│   ├── silent_error_detection.py    # Interactive Streamlit dashboard (Landsat)
│   └── modis_dashboard.py           # Interactive Plotly/Streamlit dashboard (MODIS)
├── scripts/
│   ├── modis_preprocessing.py       # Date parsing, Celsius conversion, QC bit decoding, grid validation
│   ├── modis_qc_timeseries.py       # Fixed WGS84 coordinate extraction & Morocco boundary verification
│   ├── modis_trend_anomalies.py     # Seasonal Median/MAD baseline & Mann-Kendall trend pipeline
│   └── modis_exploration.py         # Exploratory statistics (EDA)
├── data/                            # Local satellite rasters & shapefiles (ignored by Git)
├── results/                         # Generated CSVs, GeoJSONs, and figures (ignored by Git)
├── requirements.txt
└── README.md
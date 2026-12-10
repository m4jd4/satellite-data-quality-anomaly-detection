# Satellite Data Quality & Silent Error Detection

A multi-scale remote sensing quality control framework designed to detect **silent thermal and radiometric anomalies** that bypass official satellite QA/QC bit-masks, demonstrated through a 20-year case study across the **Marrakech–High Atlas region, Morocco**.

The project combines two complementary Earth Observation scales using a unified robust statistical and unsupervised machine learning workflow:

* **MODIS MOD11A2.061 (Temporal, 1 km, 8-day, 2005–2025):** Long-term Land Surface Temperature (LST Day) monitoring across four contrasting land covers in Marrakech–High Atlas, with `QC_Day` bit-mask decoding, seasonal Median/MAD baselines, **Isolation Forest** anomaly detection, interannual trend analysis, and multi-site comparison.
* **Landsat Level-1 (Spatial, 30 m):** Scene-level spatial radiometric anomaly detection using block-based local neighborhood median residuals and robust MAD scaling after `QA_PIXEL` screening.

**Live Application:** [Launch Satellite Quality Lab on Streamlit Cloud](https://satellite-quality-lab.streamlit.app/)

---

## Contact

For questions, feedback, work, or research collaborations, feel free to reach out via email at **elyacoubymajda@gmail.com**.
---

## Dashboard Preview

![Satellite Quality Lab — MODIS Temporal & ML Anomaly Detection](assets/dashboard_preview.png)

*Interactive Streamlit dashboard showing 20-year MODIS LST Day observations (2005–2025), seasonal median baseline, Robust Z-score diagnostics, Isolation Forest consensus anomalies, multi-site trends, and Landsat spatial QC.*

---

## Methodology

1. **Official Quality Screening:**
   * **Landsat:** Masks fill values, clouds, cloud shadows, cirrus, and optional water pixels via `QA_PIXEL` bit-flags.
   * **MODIS:** Converts raw DN values to degrees Celsius (`T = DN × 0.02 − 273.15`) and decodes `QC_Day` bit-flags (`mandatory_quality`, `data_quality`, and `lst_error_class`).
2. **Robust Statistical Anomaly Detection (Silent Errors):**
   * Computes a **Robust Z-score** using the median and Median Absolute Deviation (`scale = 1.4826 × MAD`, with a standard deviation floor for low-variance thermal bands) to avoid distortion from extreme outliers.
   * Evaluates threshold sensitivity across standard cutoffs (`|Z| ≥ 3, 4, 5`).
3. **Unsupervised Machine Learning (Isolation Forest):**
   * Trains a `scikit-learn` **Isolation Forest** on standardized LST Day observations combined with cyclical seasonality features (`sin / cos` of day-of-year).
   * Cross-validates statistical outliers against non-linear ML anomalies to separate high-confidence consensus anomalies from method-specific detections.
4. **Interannual Trend & Multi-Site Analysis (MODIS):**
   * Applies non-parametric **Mann-Kendall** significance testing and **Sen's slope** estimation on annual mean LST across four contrasting land cover types (Urban, Agricultural, Bare Soil, and Mountain) in the Marrakech–High Atlas region.

---

## Key Results (Marrakech–High Atlas, 2005–2025)

| Land Cover | QC Acceptance (%) | Mean LST (°C) | Std LST (°C) | Sen's Slope (°C/yr) | Mann-Kendall p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bare Soil** | 99.79 | 35.37 | 9.48 | +0.0026 | 0.9762 |
| **Agricultural** | 99.17 | 32.62 | 9.17 | +0.0061 | 0.9762 |
| **Urban** | 91.09 | 31.60 | 8.40 | +0.0291 | 0.4550 |
| **Mountain** | 99.79 | 20.89 | 10.65 | +0.0965 | 0.0970 |

* **Statistical vs. ML Consensus (Urban Site, 879 QC-accepted observations):** At `|Z| ≥ 3.0` and 3% contamination, both methods agreed on **9 high-confidence thermal anomalies**, while Isolation Forest identified 18 additional seasonal outliers and Robust Z-score flagged 7 DOY-specific extremes.
* **Data Quality Contrast:** Urban surfaces exhibited lower QC acceptance (91.09%) compared to rural and mountain sites (>99%), reflecting higher retrieval uncertainty over heterogeneous built-up areas.

---

## Project Structure

```text
satellite-data-quality-anomaly-detection/
├── app/
│   └── main.py                         # Unified Streamlit app (MODIS QA/QC, ML, Multi-Site & full Landsat spatial QC pipeline)
├── assets/
│   └── dashboard_preview.png           # Application screenshot for README preview
├── scripts/                            # Offline MODIS batch processing & trend pipelines
│   ├── modis_preprocessing.py          # Date parsing, Celsius conversion & QC bit-mask decoding
│   ├── modis_qc_timeseries.py          # Single-site WGS84 extraction & QC filtering
│   ├── modis_multisite_timeseries.py   # Multi-site land cover extraction (4 sites, 2005–2025)
│   ├── modis_trend_anomalies.py        # Seasonal Median/MAD baseline & Mann-Kendall trend pipeline
│   └── modis_exploration.py            # Exploratory data analysis (EDA)
├── data/                               # Sample datasets & metadata (heavy raw satellite rasters ignored by Git)
├── results/                            # Generated CSVs, GeoJSON exports, and multi-site time series
├── requirements.txt                    # Python dependencies
└── README.md
```

*(Note: The Landsat Level-1 spatial quality screening, local median residual detection, and GeoJSON export logic are self-contained inside `app/main.py` for interactive scene processing.)*

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/m4jd4/satellite-data-quality-anomaly-detection.git
cd satellite-data-quality-anomaly-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app/main.py
```

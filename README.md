# Satellite Data Quality and Anomaly Detection

Streamlit tool for detecting silent radiometric and statistical anomalies in Landsat 8/9 imagery. MODIS time-series quality analysis is currently in progress.

## How it works
1. Load a Landsat ZIP archive and pick a spectral band (`B1`–`B11`).
2. Mask out fill values, clouds, cirrus, shadows, and snow using `QA_PIXEL` when available.
3. Compute robust anomaly scores using the median and MAD (Median Absolute Deviation).
4. Run detection either locally (comparing each pixel to its neighborhood) or globally (across the full band).
5. Geolocate flagged regions in `WGS84`, plot them over Morocco, and export to CSV.

## Usage
```bash
git clone https://github.com/m4jd4/satellite-data-quality-anomaly-detection.git
cd satellite-data-quality-anomaly-detection
python -m pip install -r requirements.txt
python -m streamlit run app/silent_error_detection.py
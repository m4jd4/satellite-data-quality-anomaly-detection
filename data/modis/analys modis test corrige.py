import os
import glob
import re
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy import stats
from datetime import datetime, timedelta


# ==================================================
# PATHS
# ==================================================

modis_folder = r"D:\DATA\D\silent-error-detection\data\modis"

lst_folder = os.path.join(modis_folder, "lst")
qc_folder = os.path.join(modis_folder, "qc")

output_folder = r"D:\DATA\D\silent-error-detection\results"

os.makedirs(output_folder, exist_ok=True)



# ==================================================
# PIXEL CHOISI
# ==================================================

x_pixel = 1514
y_pixel = 1191


WINDOW_SIZE = 6
THRESHOLD = 3



# ==================================================
# FUNCTIONS
# ==================================================

def extract_doy_from_filename(filename):

    match = re.search(r'doy(\d{4})(\d{3})', filename)

    if match:
        return int(match.group(1)), int(match.group(2))

    return None, None



def get_date_from_doy(year, doy):

    return datetime(year, 1, 1) + timedelta(days=doy-1)



# ==================================================
# LOAD FILES
# ==================================================

lst_files = glob.glob(
    os.path.join(lst_folder, "*.tif")
)

qc_files = glob.glob(
    os.path.join(qc_folder, "*.tif")
)


print("LST files:", len(lst_files))
print("QC files:", len(qc_files))



# ==================================================
# MATCH LST / QC
# ==================================================

lst_dict = {}

for f in lst_files:

    key = extract_doy_from_filename(
        os.path.basename(f)
    )

    if key[0] is not None:

        lst_dict[key] = f



qc_dict = {}

for f in qc_files:

    key = extract_doy_from_filename(
        os.path.basename(f)
    )

    if key[0] is not None:

        qc_dict[key] = f



common_dates = sorted(
    set(lst_dict.keys())
    &
    set(qc_dict.keys())
)


print(
    "Nombre de couples LST/QC:",
    len(common_dates)
)



# ==================================================
# EXTRACT TIME SERIES
# ==================================================

dates = []
lst_values = []
qc_values = []


for key in common_dates:


    year, doy = key


    lst_file = lst_dict[key]
    qc_file = qc_dict[key]


    date = get_date_from_doy(
        year,
        doy
    )



    # -----------------------------
    # LST
    # -----------------------------

    with rasterio.open(lst_file) as lst_src:


        lst = lst_src.read(1)


        raw_value = lst[
            y_pixel,
            x_pixel
        ]


        if raw_value > 0:

            lst_kelvin = raw_value * 0.02

        else:

            lst_kelvin = np.nan



        x_coord, y_coord = (
            lst_src.transform *
            (x_pixel, y_pixel)
        )



    # -----------------------------
    # QC aligned
    # -----------------------------

    with rasterio.open(qc_file) as qc_src:


        qc = qc_src.read(1)


        qc_row, qc_col = rowcol(
            qc_src.transform,
            x_coord,
            y_coord
        )


        if (
            0 <= qc_row < qc.shape[0]
            and
            0 <= qc_col < qc.shape[1]
        ):

            qc_value = qc[
                qc_row,
                qc_col
            ]

        else:

            qc_value = np.nan



    dates.append(date)

    lst_values.append(lst_kelvin)

    qc_values.append(qc_value)



dates = np.array(dates)

lst_values = np.array(lst_values)

qc_values = np.array(qc_values)



# ==================================================
# QC FILTER
# ==================================================

valid = (

    (lst_values > 0)

    &

    (~np.isnan(qc_values))

    &

    (qc_values == 0)

)



dates_filtered = dates[valid]

lst_filtered = lst_values[valid]



print(
    "Nombre de valeurs après QC:",
    len(lst_filtered)
)



# ==================================================
# ANOMALY DETECTION
# ==================================================

def detect_temporal_anomalies(
        series,
        window_size=6,
        threshold=3):


    anomalies = []

    scores = []

    expected_values = []

    deviations = []



    for i in range(
        window_size,
        len(series)-window_size
    ):


        history = series[
            i-window_size:i
        ]


        x = np.arange(window_size)


        slope, intercept, _, _, _ = stats.linregress(
            x,
            history
        )


        expected = (
            slope * window_size
            +
            intercept
        )


        deviation = (
            series[i]
            -
            expected
        )


        std = np.std(history)



        if std > 0:


            score = abs(deviation) / std


            if score > threshold:


                anomalies.append(i)

                scores.append(score)

                expected_values.append(expected)

                deviations.append(deviation)



    return (
        anomalies,
        scores,
        expected_values,
        deviations
    )



(
    anomalies,
    scores,
    expected_values,
    deviations

) = detect_temporal_anomalies(
    lst_filtered,
    WINDOW_SIZE,
    THRESHOLD
)



print(
    "Anomalies détectées:",
    len(anomalies)
)



# ==================================================
# SAVE RESULTS
# ==================================================

results = []


longitude = -12.84533
latitude = 26.9125



for i in range(len(anomalies)):


    idx = anomalies[i]


    temperature_c = (
        lst_filtered[idx]
        -
        273.15
    )


    expected_c = (
        expected_values[i]
        -
        273.15
    )


    deviation_c = (
        deviations[i]
    )



    results.append({

        "date":
        dates_filtered[idx].strftime("%Y-%m-%d"),


        "temperature_c":
        round(temperature_c,2),


        "expected_temperature_c":
        round(expected_c,2),


        "deviation_c":
        round(deviation_c,2),


        "anomaly_score":
        round(scores[i],3),


        "lon":
        longitude,


        "lat":
        latitude

    })



df = pd.DataFrame(results)



df = df.sort_values(
    "anomaly_score",
    ascending=False
)



output_file = os.path.join(
    output_folder,
    "modis_anomalies_2005_2025.csv"
)



df.to_csv(
    output_file,
    index=False
)



print(
    "CSV sauvegardé:",
    output_file
)


print("\nTop anomalies:")
print(df.head(10))

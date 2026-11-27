import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import os


# ==================================================
# CONFIG
# ==================================================

st.set_page_config(
    page_title="MODIS Thermal Anomalies Morocco",
    layout="wide"
)


st.title("🌡️ MODIS Maroc - Thermal Anomaly Detection (2005-2025)")


st.markdown(
    """
    Analyse temporelle des anomalies thermiques basée sur MODIS MOD11A2.061 LST.
    
    Méthode :
    - Filtrage qualité QC
    - Analyse temporelle
    - Détection des écarts anormaux par rapport au comportement historique
    """
)



# ==================================================
# PATHS
# ==================================================

csv_path = r"D:\DATA\D\silent-error-detection\results\modis_anomalies_2005_2025.csv"

shapefile_path = (
    r"D:\DATA\D\silent-error-detection\data\shapefiles\maroc\GPC-BNDR-ADM-HPR-SAMPLE-MA.shp"
)



# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    df = pd.read_csv(csv_path)

    df["date"] = pd.to_datetime(
        df["date"]
    )

    return df



@st.cache_data
def load_shapefile():

    if os.path.exists(shapefile_path):

        return gpd.read_file(
            shapefile_path
        )

    return None



df = load_data()

maroc = load_shapefile()



# ==================================================
# METRICS
# ==================================================

st.subheader("📊 Résumé")


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Nombre d'anomalies",
    len(df)
)


col2.metric(
    "Température maximale",
    f"{df['temperature_c'].max():.1f} °C"
)


col3.metric(
    "Score maximal",
    f"{df['anomaly_score'].max():.2f}"
)


col4.metric(
    "Période",
    "2005 → 2025"
)



# ==================================================
# TEMPERATURE TIME SERIES
# ==================================================

st.subheader(
    "📈 Evolution des températures détectées"
)


fig, ax = plt.subplots(
    figsize=(12,4)
)


df_sorted = df.sort_values(
    "date"
)


ax.plot(
    df_sorted["date"],
    df_sorted["temperature_c"],
    marker="o"
)


ax.set_xlabel(
    "Date"
)

ax.set_ylabel(
    "Température (°C)"
)


ax.grid(True)


plt.xticks(
    rotation=45
)


st.pyplot(fig)



# ==================================================
# EXPECTED VS OBSERVED
# ==================================================

st.subheader(
    "📉 Température observée vs température attendue"
)


fig, ax = plt.subplots(
    figsize=(12,4)
)


ax.plot(
    df_sorted["date"],
    df_sorted["temperature_c"],
    marker="o",
    label="Observée"
)


ax.plot(
    df_sorted["date"],
    df_sorted["expected_temperature_c"],
    marker="o",
    label="Attendue"
)


ax.set_xlabel(
    "Date"
)

ax.set_ylabel(
    "Température (°C)"
)


ax.legend()

ax.grid(True)


plt.xticks(
    rotation=45
)


st.pyplot(fig)



# ==================================================
# ANOMALY SCORE
# ==================================================

st.subheader(
    "🚨 Evolution du score d'anomalie"
)


fig, ax = plt.subplots(
    figsize=(12,4)
)


ax.plot(
    df_sorted["date"],
    df_sorted["anomaly_score"],
    marker="o"
)


ax.set_xlabel(
    "Date"
)

ax.set_ylabel(
    "Anomaly score"
)


ax.grid(True)


plt.xticks(
    rotation=45
)


st.pyplot(fig)



# ==================================================
# MAP
# ==================================================

st.subheader(
    "🗺️ Localisation du pixel analysé"
)



if maroc is not None:


    maroc_union = maroc.dissolve()


    fig, ax = plt.subplots(
        figsize=(10,8)
    )


    maroc_union.boundary.plot(
        ax=ax,
        linewidth=1.5
    )


    ax.scatter(
        df["lon"],
        df["lat"],
        s=60
    )


    ax.set_xlim(
        -17,
        -1
    )

    ax.set_ylim(
        20,
        36
    )


    ax.set_xlabel(
        "Longitude"
    )


    ax.set_ylabel(
        "Latitude"
    )


    ax.grid(True)


    st.pyplot(fig)


else:

    st.warning(
        "Shapefile du Maroc non trouvé"
    )



# ==================================================
# TABLE
# ==================================================

st.subheader(
    "📋 Liste des anomalies"
)


display_columns = [

    "date",
    "temperature_c",
    "expected_temperature_c",
    "deviation_c",
    "anomaly_score",
    "lon",
    "lat"

]


st.dataframe(
    df.sort_values(
        "anomaly_score",
        ascending=False
    )[display_columns]
)



# ==================================================
# DOWNLOAD
# ==================================================

csv = df.to_csv(
    index=False
)


st.download_button(
    "📥 Télécharger النتائج CSV",
    csv,
    "modis_anomalies_2005_2025.csv",
    "text/csv"
)

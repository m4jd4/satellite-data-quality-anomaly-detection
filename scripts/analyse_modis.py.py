import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from scipy import stats
from datetime import datetime, timedelta

# ============================================
# CONFIGURATION
# ============================================
modis_folder = r"D:\DATA\D\silent-error-detection\data\modis"
lst_folder = os.path.join(modis_folder, "lst")
qc_folder = os.path.join(modis_folder, "qc")
screenshots_folder = r"D:\DATA\D\silent-error-detection\screenshots"
os.makedirs(screenshots_folder, exist_ok=True)

# Pixel à analyser (sud Maroc)
x_pixel, y_pixel = 1514, 1191

# Paramètres détection
WINDOW_SIZE = 6   # 6 points = ~48 jours
THRESHOLD = 3     # 3 écarts-types

# ============================================
# 1. LIRE TOUS LES FICHIERS
# ============================================
def extract_doy_from_filename(filename):
    match = re.search(r'doy(\d{4})(\d{3})', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None

def get_date_from_doy(year, doy):
    return datetime(year, 1, 1) + timedelta(days=doy-1)

# Lister et trier les fichiers
lst_files = glob.glob(os.path.join(lst_folder, "*.tif"))
qc_files = glob.glob(os.path.join(qc_folder, "*.tif"))
lst_files.sort()
qc_files.sort()

print(f"Fichiers LST : {len(lst_files)}")
print(f"Fichiers QC  : {len(qc_files)}")

# ============================================
# 2. EXTRAIRE LES VALEURS
# ============================================
dates = []
lst_values = []
qc_values = []

for lst_file, qc_file in zip(lst_files, qc_files):
    year, doy = extract_doy_from_filename(os.path.basename(lst_file))
    if year is None:
        continue
    
    date = get_date_from_doy(year, doy)
    
    # Lire LST
    with rasterio.open(lst_file) as src:
        data = src.read(1)
        val = data[y_pixel, x_pixel]
        lst_k = val / 50.0 if val > 0 else np.nan
    
    # Lire QC
    with rasterio.open(qc_file) as src:
        qc = src.read(1)
        qc_val = qc[y_pixel, x_pixel]
    
    dates.append(date)
    lst_values.append(lst_k)
    qc_values.append(qc_val)

# Convertir en array
dates = np.array(dates)
lst_values = np.array(lst_values)
qc_values = np.array(qc_values)

# ============================================
# 3. FILTRER AVEC QC (garder QC=0)
# ============================================
valid = (lst_values > 0) & (qc_values == 0)
dates_filtered = dates[valid]
lst_filtered = lst_values[valid]

print(f"\nPoints bruts : {len(lst_values)}")
print(f"Points après filtre QC : {len(lst_filtered)}")

# ============================================
# 4. DÉTECTION TEMPORELLE
# ============================================
def detect_temporal_anomalies(timeseries, window_size=6, threshold=3):
    n = len(timeseries)
    anomalies = []
    scores = np.zeros(n)
    for i in range(window_size, n - window_size):
        historique = timeseries[i - window_size : i]
        x = np.arange(window_size)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, historique)
        valeur_attendue = slope * window_size + intercept
        ecart = timeseries[i] - valeur_attendue
        if np.std(historique) > 0:
            score = abs(ecart) / np.std(historique)
            scores[i] = score
            if score > threshold:
                anomalies.append(i)
    return anomalies, scores

if len(lst_filtered) > 10:
    anomalies, scores = detect_temporal_anomalies(lst_filtered, window_size=WINDOW_SIZE, threshold=THRESHOLD)
    print(f"\nAnomalies détectées : {len(anomalies)}")
    for idx in anomalies[:10]:  # afficher les 10 premières
        date = dates_filtered[idx]
        lst = lst_filtered[idx]
        print(f"  {date.strftime('%Y-%m-%d')} : LST = {lst:.2f} K ({lst-273.15:.1f}°C)")
else:
    anomalies = []
    print("Pas assez de points pour la détection.")





# ============================================
# EXPORTER LES RÉSULTATS EN CSV
# ============================================

if len(anomalies) > 0:
    # Créer un DataFrame avec les anomalies
    anomalies_data = []
    for idx in anomalies:
        date = dates_filtered[idx]
        lst_c = lst_filtered[idx] - 273.15  # conversion en °C
        # Coordonnées du pixel (à ajuster si tu as plusieurs pixels)
        lon = -12.84533  # longitude du pixel analysé
        lat = 26.91250   # latitude du pixel analysé
        anomalies_data.append({
            'date': date.strftime('%Y-%m-%d'),
            'temperature_c': round(lst_c, 1),
            'lon': lon,
            'lat': lat
        })
    
    df_anomalies = pd.DataFrame(anomalies_data)
    
    # Sauvegarder en CSV
    results_folder = r"D:\DATA\D\silent-error-detection\results"
    os.makedirs(results_folder, exist_ok=True)
    csv_path = os.path.join(results_folder, "modis_anomalies_2005_2025.csv")
    df_anomalies.to_csv(csv_path, index=False)
    print(f"\nRésultats exportés : {csv_path}")
    print(f"Nombre d'anomalies : {len(df_anomalies)}")
else:
    print("\nAucune anomalie détectée, fichier CSV non créé.")
# ============================================
# 5. VISUALISATION
# ============================================
plt.figure(figsize=(14, 6))
plt.plot(dates_filtered, lst_filtered, 'b-', alpha=0.7, label='LST (K) - QC=0')
if len(anomalies) > 0:
    plt.scatter(dates_filtered[anomalies], lst_filtered[anomalies], 
                color='red', s=80, label='Anomalies')

plt.xlabel('Date')
plt.ylabel('Température (K)')
plt.title(f'Détection d\'anomalies temporelles - Maroc (2005-2025)\nSeuil={THRESHOLD}, Fenêtre={WINDOW_SIZE} jours')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

save_path = os.path.join(screenshots_folder, 'modis_2005_2025_anomalies.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\nGraphique sauvegardé : {save_path}")

plt.show()
# Convertir en °C
lst_filtered_c = lst_filtered - 273.15

plt.figure(figsize=(14, 6))
plt.plot(dates_filtered, lst_filtered_c, 'b-', alpha=0.7, label='LST (°C) - QC=0')
if len(anomalies) > 0:
    plt.scatter(dates_filtered[anomalies], lst_filtered_c[anomalies], 
                color='red', s=80, label='Anomalies')

plt.xlabel('Date')
plt.ylabel('Température (°C)')
plt.title(f'Détection d\'anomalies thermiques - Maroc (2005-2025)\nSeuil=3, Fenêtre=6 jours')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

# Afficher toutes les années sur l'axe X
years = np.arange(2005, 2026, 2)
plt.xticks([datetime(y, 7, 1) for y in years], years)

plt.tight_layout()
plt.savefig(os.path.join(screenshots_folder, 'modis_2005_2025_anomalies_celsius.png'), dpi=150)
plt.show()

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================
# 1. CHARGER LA CARTE
# ============================================
shapefile_path = r"D:\DATA\D\silent-error-detection\data\shapefiles\maroc\GPC-BNDR-ADM-HPR-SAMPLE-MA.shp"
maroc = gpd.read_file(shapefile_path)
maroc_unified = maroc.dissolve()

# ============================================
# 2. SIMULATION DE DONNÉES (À REMPLACER PAR TES VRAIES DONNÉES)
# ============================================
# Exemple : anomalies pour 2005, 2006, 2007
# Dans ton vrai code, tu chargeras ces données depuis tes résultats
anomalies_all = pd.DataFrame([
    # 2005
    {"year": 2005, "lat": 26.9125, "lon": -12.84533, "lst_k": 308.92, "date": "2005-03-14"},
    {"year": 2005, "lat": 26.9125, "lon": -12.84533, "lst_k": 312.42, "date": "2005-09-22"},
    {"year": 2005, "lat": 26.9125, "lon": -12.84533, "lst_k": 306.92, "date": "2005-11-09"},
    # 2006 (exemple fictif)
    {"year": 2006, "lat": 28.50, "lon": -10.50, "lst_k": 310.50, "date": "2006-07-15"},
    {"year": 2006, "lat": 30.20, "lon": -8.80, "lst_k": 314.20, "date": "2006-08-20"},
    # 2007 (exemple fictif)
    {"year": 2007, "lat": 32.10, "lon": -7.50, "lst_k": 309.80, "date": "2007-06-10"},
])

# ============================================
# 3. GÉNÉRER UNE CARTE PAR ANNÉE
# ============================================
for year in anomalies_all['year'].unique():
    anomalies_year = anomalies_all[anomalies_all['year'] == year]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    maroc_unified.boundary.plot(ax=ax, edgecolor='black', linewidth=1.5)
    maroc.boundary.plot(ax=ax, edgecolor='gray', linewidth=0.5, alpha=0.5)
    
    scatter = ax.scatter(anomalies_year['lon'], anomalies_year['lat'],
                         c=anomalies_year['lst_k'], cmap='Reds', s=100,
                         edgecolors='black', linewidth=1,
                         vmin=300, vmax=315)
    
    for _, row in anomalies_year.iterrows():
        ax.annotate(row['date'][5:], xy=(row['lon'], row['lat']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5)
    cbar.set_label('Température (K)')
    
    ax.set_title(f'Anomalies thermiques - Maroc ({year})')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(rf"D:\DATA\D\silent-error-detection\screenshots\anomalies_map_{year}.png", dpi=150)
    plt.close()
    print(f"Carte générée : anomalies_map_{year}.png")

print("\nToutes les cartes ont été générées.")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np

# ============================================
# 1. CHARGER LA CARTE DU MAROC
# ============================================
shapefile_path = r"D:\DATA\D\silent-error-detection\data\shapefiles\maroc\GPC-BNDR-ADM-HPR-SAMPLE-MA.shp"
maroc = gpd.read_file(shapefile_path)
maroc_unified = maroc.dissolve()

# ============================================
# 2. DONNÉES DES ANOMALIES (à remplacer par tes vraies données)
# ============================================
# Exemple pour 2005 (pixel sud Maroc)
anomalies = [
    {"lat": 26.9125, "lon": -12.84533, "date": "2005-03-14", "lst_k": 308.92, "type": "vague de chaleur"},
    {"lat": 26.9125, "lon": -12.84533, "date": "2005-09-22", "lst_k": 312.42, "type": "vague de chaleur"},
    {"lat": 26.9125, "lon": -12.84533, "date": "2005-11-09", "lst_k": 306.92, "type": "vague de chaleur"},
]

# Convertir en DataFrame pour faciliter
import pandas as pd
anomalies_df = pd.DataFrame(anomalies)

# ============================================
# 3. DESSINER LA CARTE AVEC ANOMALIES
# ============================================
fig, ax = plt.subplots(figsize=(12, 10))

# Carte de fond
maroc_unified.boundary.plot(ax=ax, edgecolor='black', linewidth=1.5, label='Maroc')
maroc.boundary.plot(ax=ax, edgecolor='gray', linewidth=0.5, alpha=0.5)

# Superposer les anomalies
scatter = ax.scatter(anomalies_df['lon'], anomalies_df['lat'], 
                     c=anomalies_df['lst_k'], cmap='Reds', s=100, 
                     edgecolors='black', linewidth=1, 
                     vmin=300, vmax=315,  # ajuste selon tes données
                     label='Anomalies')

# Ajouter une légende de couleur
cbar = plt.colorbar(scatter, ax=ax, shrink=0.5)
cbar.set_label('Température (K)')

# Annoter chaque anomalie avec la date
for _, row in anomalies_df.iterrows():
    ax.annotate(row['date'][5:], xy=(row['lon'], row['lat']), 
                xytext=(5, 5), textcoords='offset points', fontsize=8)

ax.set_title('Anomalies thermiques détectées - Maroc (2005)')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.legend()
ax.grid(True, alpha=0.3)

# Sauvegarde
plt.tight_layout()
plt.savefig(r"D:\DATA\D\silent-error-detection\screenshots\anomalies_map_2005.png", dpi=150)
plt.show()
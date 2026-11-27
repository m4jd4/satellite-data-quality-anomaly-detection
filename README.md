# Détection d'erreurs silencieuses Landsat

Application Streamlit pour identifier des pixels ou régions dont la valeur est statistiquement incohérente dans une bande Landsat.

## Lancement

```cmd
cd /d D:\DATA\D\satellite-data-quality-anomaly-detection
python -m pip install -r requirements.txt
python -m streamlit run app\silent_error_detection.py
```

## Méthode

1. L'utilisateur charge une archive ZIP Landsat et sélectionne une bande spectrale B1 à B11.
2. Les pixels de remplissage, nuages, cirrus, ombres et neige sont exclus grâce au fichier `QA_PIXEL` lorsqu'il est présent.
3. Le score robuste est calculé avec la médiane et le MAD (Median Absolute Deviation).
4. Le mode local compare un pixel à son voisinage ; le mode global compare la valeur à toute la bande.
5. Les régions détectées sont géolocalisées en WGS84, affichées sur le Maroc et exportées en CSV.

## Interprétation

Une anomalie est un candidat à vérifier, pas une preuve certaine d'une erreur instrumentale. Une validation de référence doit être réalisée en injectant des erreurs synthétiques ou en comparant les résultats avec une scène de contrôle.

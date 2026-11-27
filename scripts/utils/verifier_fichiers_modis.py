import os
import re
import glob
from datetime import datetime, timedelta

# ============================================
# CONFIGURATION
# ============================================
lst_folder = r"D:\DATA\D\silent-error-detection\data\modis\lst"  # à adapter

# ============================================
# 1. LIRE TOUS LES FICHIERS EXISTANTS
# ============================================
lst_files = glob.glob(os.path.join(lst_folder, "*.tif"))
print(f"Fichiers LST trouvés : {len(lst_files)}")

# Extraire les dates (année + DOY)
existing_dates = {}  # {year: set(doy)}

for f in lst_files:
    basename = os.path.basename(f)
    match = re.search(r'doy(\d{4})(\d{3})', basename)
    if match:
        year = int(match.group(1))
        doy = int(match.group(2))
        if year not in existing_dates:
            existing_dates[year] = set()
        existing_dates[year].add(doy)

# ============================================
# 2. DÉTERMINER LES DATES ATTENDUES
# ============================================
# MOD11A2 : 1 image tous les 8 jours (doy 001, 009, 017, ...)
def expected_doy_for_year(year):
    """Retourne la liste des DOY attendus pour une année (8 jours)"""
    expected = []
    # Premier jour de l'année
    date = datetime(year, 1, 1)
    # Convertir en DOY
    doy = 1
    while doy <= 365:
        expected.append(doy)
        doy += 8
    return expected

# ============================================
# 3. COMPARER ET AFFICHER LES MANQUANTS
# ============================================
print("\n" + "="*60)
print("ANALYSE DES FICHIERS MANQUANTS")
print("="*60)

years = sorted(existing_dates.keys())
if not years:
    print("Aucune année trouvée.")
else:
    for year in range(min(years), max(years)+1):
        expected = set(expected_doy_for_year(year))
        existing = existing_dates.get(year, set())
        missing = sorted(expected - existing)
        
        if missing:
            print(f"\n📅 Année {year} :")
            print(f"   Fichiers existants : {len(existing)} / {len(expected)}")
            print(f"   DOY manquants : {missing[:10]}", end='')
            if len(missing) > 10:
                print(f" ... et {len(missing)-10} autres")
            else:
                print()
        else:
            print(f"\n✅ Année {year} : complet ({len(expected)} fichiers)")

# ============================================
# 4. AFFICHER UN RÉCAPITULATIF
# ============================================
print("\n" + "="*60)
print("RÉCAPITULATIF")
print("="*60)

total_expected = 0
total_existing = 0

for year in range(min(years), max(years)+1):
    expected_count = len(expected_doy_for_year(year))
    existing_count = len(existing_dates.get(year, set()))
    total_expected += expected_count
    total_existing += existing_count
    status = "✅" if existing_count == expected_count else "⚠️"
    print(f"{status} {year} : {existing_count}/{expected_count} fichiers")

print(f"\nTotal : {total_existing}/{total_expected} fichiers")

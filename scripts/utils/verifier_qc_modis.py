import os
import re
import glob
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================
modis_folder = r"D:\DATA\D\silent-error-detection\data\modis"  # dossier contenant lst/ et qc/

# Dossiers LST et QC
lst_folder = os.path.join(modis_folder, "lst")
qc_folder = os.path.join(modis_folder, "qc")

# ============================================
# 1. LIRE TOUS LES FICHIERS
# ============================================
def extract_dates_from_files(folder, pattern):
    """Extrait les dates (année, DOY) des fichiers dans un dossier"""
    files = glob.glob(os.path.join(folder, "*.tif"))
    dates = {}
    
    for f in files:
        basename = os.path.basename(f)
        match = re.search(r'doy(\d{4})(\d{3})', basename)
        if match:
            year = int(match.group(1))
            doy = int(match.group(2))
            if year not in dates:
                dates[year] = set()
            dates[year].add(doy)
    
    return dates, len(files)

# ============================================
# 2. DATES ATTENDUES (1 image tous les 8 jours)
# ============================================
def expected_doy_for_year(year):
    """Retourne la liste des DOY attendus pour une année (8 jours)"""
    expected = []
    doy = 1
    while doy <= 365:
        expected.append(doy)
        doy += 8
    return expected

# ============================================
# 3. ANALYSE DES DOSSIERS
# ============================================
print("=" * 70)
print("ANALYSE DES FICHIERS MODIS (LST et QC)")
print("=" * 70)

# Vérifier si les dossiers existent
if not os.path.exists(lst_folder):
    print(f"\n❌ Dossier LST introuvable : {lst_folder}")
else:
    lst_dates, lst_count = extract_dates_from_files(lst_folder, "LST")
    print(f"\n📁 DOSSIER LST : {lst_count} fichiers trouvés")

if not os.path.exists(qc_folder):
    print(f"\n❌ Dossier QC introuvable : {qc_folder}")
else:
    qc_dates, qc_count = extract_dates_from_files(qc_folder, "QC")
    print(f"📁 DOSSIER QC  : {qc_count} fichiers trouvés")

# ============================================
# 4. COMPARAISON PAR ANNÉE
# ============================================
if os.path.exists(lst_folder) and os.path.exists(qc_folder):
    all_years = sorted(set(lst_dates.keys()) | set(qc_dates.keys()))
    
    print("\n" + "=" * 70)
    print("DÉTAIL PAR ANNÉE")
    print("=" * 70)
    
    total_expected = 0
    total_lst = 0
    total_qc = 0
    
    for year in all_years:
        expected = expected_doy_for_year(year)
        expected_count = len(expected)
        
        lst_years = lst_dates.get(year, set())
        qc_years = qc_dates.get(year, set())
        
        lst_count_year = len(lst_years)
        qc_count_year = len(qc_years)
        
        total_expected += expected_count
        total_lst += lst_count_year
        total_qc += qc_count_year
        
        # Statut LST
        if lst_count_year == expected_count:
            lst_status = "✅ complet"
        elif lst_count_year == 0:
            lst_status = "❌ vide"
        else:
            lst_status = f"⚠️ {lst_count_year}/{expected_count}"
        
        # Statut QC
        if qc_count_year == expected_count:
            qc_status = "✅ complet"
        elif qc_count_year == 0:
            qc_status = "❌ vide"
        else:
            qc_status = f"⚠️ {qc_count_year}/{expected_count}"
        
        # Afficher
        print(f"\n📅 Année {year} :")
        print(f"   LST : {lst_status}")
        print(f"   QC  : {qc_status}")
        
        # Afficher les DOY manquants pour LST
        if lst_count_year < expected_count:
            missing = sorted(set(expected) - lst_years)
            print(f"   DOY LST manquants : {missing[:8]}", end='')
            if len(missing) > 8:
                print(f" ... et {len(missing)-8} autres")
            else:
                print()
        
        # Afficher les DOY manquants pour QC
        if qc_count_year < expected_count:
            missing = sorted(set(expected) - qc_years)
            print(f"   DOY QC  manquants : {missing[:8]}", end='')
            if len(missing) > 8:
                print(f" ... et {len(missing)-8} autres")
            else:
                print()
    
    # ============================================
    # 5. RÉCAPITULATIF GLOBAL
    # ============================================
    print("\n" + "=" * 70)
    print("RÉCAPITULATIF GLOBAL")
    print("=" * 70)
    print(f"Période : {min(all_years)} - {max(all_years)}")
    print(f"Fichiers attendus (LST) : {total_expected}")
    print(f"Fichiers LST présents   : {total_lst}")
    print(f"Fichiers QC présents    : {total_qc}")
    print(f"Taux LST : {total_lst/total_expected*100:.1f}%")
    print(f"Taux QC  : {total_qc/total_expected*100:.1f}%")
    
    # ============================================
    # 6. ANNÉES COMPLÈTES
    # ============================================
    complete_years = []
    for year in all_years:
        expected_count = len(expected_doy_for_year(year))
        if len(lst_dates.get(year, set())) == expected_count and len(qc_dates.get(year, set())) == expected_count:
            complete_years.append(year)
    
    print(f"\n✅ Années complètes (LST + QC) : {complete_years}")
    if complete_years:
        print(f"   Soit {len(complete_years)} années sur {len(all_years)}")

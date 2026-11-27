"""
Génération de données synthétiques pour tester la détection d'erreurs.
Ces données imitent des séries temporelles d'images satellite.
"""
import os 
import numpy as np
import matplotlib.pyplot as plt
# Créer le dossier screenshots s'il n'existe pas
if not os.path.exists('screenshots'):
    os.makedirs('screenshots')

def generate_clean_data(n_times=365, height=50, width=50):
    """
    Génère des données "propres" (sans erreur)
    
    Returns:
        timeseries: array (temps, y, x) avec des variations saisonnières
    """
    # Signal saisonnier (température, NDVI, etc.)
    t = np.linspace(0, 2*np.pi, n_times)
    seasonal_signal = 0.5 + 0.3 * np.sin(t)  # Entre 0.2 et 0.8
    
    # Ajouter un peu de bruit aléatoire
    noise = np.random.normal(0, 0.05, n_times)
    
    # Créer une série temporelle pour chaque pixel
    timeseries = np.zeros((n_times, height, width))
    
    for y in range(height):
        for x in range(width):
            # Légère variation spatiale (différents types de sol)
            spatial_offset = 0.1 * np.sin(y/10) * np.cos(x/10)
            timeseries[:, y, x] = seasonal_signal + noise + spatial_offset
    
    return timeseries

def inject_errors(timeseries):
    """
    Injecte différents types d'erreurs dans les données.
    
    Types d'erreurs:
    - Type 1: Dérive soudaine (capteur déréglé pendant quelques jours)
    - Type 2: Valeur aberrante isolée
    - Type 3: Plateau artificiel (valeur constante anormale)
    """
    
    n_times, height, width = timeseries.shape
    
    # Copie pour ne pas modifier l'original
    timeseries_with_errors = timeseries.copy()
    
    # Erreur Type 1: Dérive soudaine (pixel isolé, 20 jours)
    y, x = 25, 25
    timeseries_with_errors[100:120, y, x] += 0.5
    
    # Erreur Type 2: Valeur aberrante (pixel isolé, 1 jour)
    y, x = 30, 30
    timeseries_with_errors[200, y, x] = 2.0
    
    # Erreur Type 3: Plateau artificiel (pixel isolé, 30 jours)
    y, x = 35, 35
    timeseries_with_errors[150:180, y, x] = 0.8
    
    # Erreur Type 4: Dérive progressive (capteur qui se dérègle lentement)
    y, x = 40, 40
    timeseries_with_errors[200:300, y, x] += np.linspace(0, 0.8, 100)
    
    return timeseries_with_errors

def visualize_error(timeseries_clean, timeseries_with_errors, pixel=(25,25)):
    """
    Visualise un pixel avec et sans erreur pour vérifier.
    """
    y, x = pixel
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(timeseries_clean[:, y, x], label='Données propres')
    plt.title('Pixel sans erreur')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(timeseries_with_errors[:, y, x], label='Données avec erreur', color='red')
    plt.title('Pixel avec erreur injectée')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('screenshots/error_injection.png')
    plt.show()

if __name__ == "__main__":
    # Générer des données propres
    clean = generate_clean_data(n_times=365, height=50, width=50)
    
    # Injecter des erreurs
    with_errors = inject_errors(clean)
    
    # Visualiser
    visualize_error(clean, with_errors)
    
    print("Données générées :")
    print(f"  - Shape: {with_errors.shape}")
    print(f"  - Min: {with_errors.min():.2f}")
    print(f"  - Max: {with_errors.max():.2f}")

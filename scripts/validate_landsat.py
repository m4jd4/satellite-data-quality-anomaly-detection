"""Validation scientifique Landsat :
1. Injection d'anomalies artificielles (stries 1x7 pixels : mesure du Recall et du temps d'exécution).
2. Comparaison croisée des anomalies entre B10, B5 et B6.

Usage :
    python validate_landsat.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale


def local_residuals_by_blocks(
    image: np.ndarray,
    valid: np.ndarray,
    window_size: int = 3,
    block_size: int = 1024,
) -> np.ndarray:
    fill_value = float(np.nanmedian(image[valid]))
    height, width = image.shape
    residuals = np.full(image.shape, np.nan, dtype=np.float32)
    halo = window_size // 2
    for r0 in range(0, height, block_size):
        r1 = min(r0 + block_size, height)
        for c0 in range(0, width, block_size):
            c1 = min(c0 + block_size, width)
            hr0, hr1 = max(0, r0 - halo), min(height, r1 + halo)
            hc0, hc1 = max(0, c0 - halo), min(width, c1 + halo)
            tile = np.where(valid[hr0:hr1, hc0:hc1], image[hr0:hr1, hc0:hc1], fill_value)
            local_med = median_filter(tile, size=window_size, mode="nearest")
            residuals[r0:r1, c0:c1] = (
                image[r0:r1, c0:c1]
                - local_med[r0 - hr0 : r1 - hr0, c0 - hc0 : c1 - hc0]
            )
    residuals[~valid] = np.nan
    return residuals


def compute_local_scores(
    image: np.ndarray,
    valid: np.ndarray,
    window_size: int = 3,
) -> tuple[np.ndarray, float, float]:
    scores = local_residuals_by_blocks(image, valid, window_size=window_size)
    center, scale = robust_location_scale(scores[valid])
    np.subtract(scores, center, out=scores)
    np.divide(scores, scale, out=scores)
    np.abs(scores, out=scores)
    scores[~valid] = np.nan
    return scores, center, scale


def run_synthetic_injection_test(
    zip_path: Path,
    results_dir: Path,
    threshold: float = 4.0,
    window_size: int = 3,
    edge_margin: int = 150,
    n_moderate: int = 15,
    n_strong: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    print(f"\n[1/2] Test d'injection d'anomalies artificielles (stries 1x7) sur B10 ({zip_path.name})...")
    with ZipFile(zip_path) as archive:
        names = [
            m.filename
            for m in archive.infolist()
            if not m.is_dir() and m.filename.lower().endswith((".tif", ".tiff"))
        ]
        b10_member = next(
            (n for n in names if re.search(r"_B10\.TIF{1,2}$", Path(n).name, re.IGNORECASE)),
            None,
        )
        qa_member = next(
            (n for n in names if re.search(r"_QA_PIXEL\.TIF{1,2}$", Path(n).name, re.IGNORECASE)),
            None,
        )
        if not b10_member:
            raise FileNotFoundError("Bande B10 introuvable dans le ZIP.")

        with TemporaryDirectory(prefix="val_landsat_") as tmp:
            tmp_dir = Path(tmp)
            archive.extract(b10_member, tmp_dir)
            band_path = tmp_dir / b10_member
            qa_path = None
            if qa_member:
                archive.extract(qa_member, tmp_dir)
                qa_path = tmp_dir / qa_member

            with rasterio.open(band_path) as src:
                image = src.read(1, masked=True).astype("float32").filled(np.nan)

            excluded = np.zeros(image.shape, dtype=bool)
            if qa_path:
                with rasterio.open(qa_path) as qsrc:
                    qa = qsrc.read(1, out_shape=image.shape, resampling=Resampling.nearest)
                rejected_bits = (
                    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
                    | (1 << 4) | (1 << 5) | (1 << 7)
                )
                excluded |= (qa & rejected_bits) != 0

            if edge_margin:
                excluded[:edge_margin, :] = True
                excluded[-edge_margin:, :] = True
                excluded[:, :edge_margin] = True
                excluded[:, -edge_margin:] = True

            valid = np.isfinite(image) & (image > 0) & ~excluded

    # 1. Mesure sur l'image originale (temps + échelle robuste)
    t0 = time.perf_counter()
    orig_scores, _, orig_scale = compute_local_scores(image, valid, window_size=window_size)
    runtime_sec = time.perf_counter() - t0
    print(f"   -> Temps méthode locale {window_size}x{window_size} : {runtime_sec:.2f} s | Echelle robuste (scale) : {orig_scale:.2f}")

    # 2. Sélection de zones saines (loin des anomalies existantes et des bords)
    clean_mask = valid & (orig_scores < 1.5)
    clean_y, clean_x = np.where(clean_mask)
    rng = np.random.default_rng(seed)

    total_inject = n_moderate + n_strong
    injected_img = image.copy()
    injected_records = []
    chosen_centers: list[tuple[int, int]] = []

    attempts = 0
    while len(chosen_centers) < total_inject and attempts < 50_000:
        attempts += 1
        idx = int(rng.integers(0, len(clean_y)))
        cy, cx = int(clean_y[idx]), int(clean_x[idx])
        if cy < edge_margin + 10 or cy >= image.shape[0] - edge_margin - 10:
            continue
        if cx < edge_margin + 10 or cx >= image.shape[1] - edge_margin - 10:
            continue
        if not valid[cy - 2 : cy + 3, cx - 4 : cx + 5].all():
            continue
        if any(abs(cy - py) < 25 and abs(cx - px) < 25 for py, px in chosen_centers):
            continue

        is_strong = len(chosen_centers) >= n_moderate
        intensity_mult = 12.0 if is_strong else 6.0
        sign = 1.0 if (len(chosen_centers) % 2 == 0) else -1.0
        delta = sign * intensity_mult * orig_scale

        # Injection d'une strie de capteur 1x7 pixels (7 pixels >= min_region_size=5)
        injected_img[cy, cx - 3 : cx + 4] += delta
        chosen_centers.append((cy, cx))
        injected_records.append({
            "id": len(chosen_centers),
            "type": "forte_12xMAD" if is_strong else "moderee_6xMAD",
            "signe": "positive" if sign > 0 else "negative",
            "pixel_y": cy,
            "pixel_x": cx,
            "delta_injecte": round(delta, 2),
        })

    # 3. Détection sur l'image avec anomalies injectées
    new_scores, _, _ = compute_local_scores(injected_img, valid, window_size=window_size)

    for rec in injected_records:
        cy, cx = rec["pixel_y"], rec["pixel_x"]
        stripe_scores = new_scores[cy, cx - 3 : cx + 4]
        max_score = float(np.nanmax(stripe_scores))
        detected_pixels = int(np.sum(stripe_scores >= threshold))
        rec["score_max_detecte"] = round(max_score, 2)
        rec["pixels_detectes_sur_7"] = detected_pixels
        rec["detectee"] = max_score >= threshold and detected_pixels >= 5

    df_inj = pd.DataFrame(injected_records)
    recall_total = 100.0 * df_inj["detectee"].mean()
    recall_mod = 100.0 * df_inj.loc[df_inj["type"] == "moderee_6xMAD", "detectee"].mean()
    recall_str = 100.0 * df_inj.loc[df_inj["type"] == "forte_12xMAD", "detectee"].mean()

    summary = pd.DataFrame([{
        "bande": "B10",
        "methode": f"locale_{window_size}x{window_size}",
        "forme_injectee": "strie_1x7",
        "seuil_z": threshold,
        "temps_execution_sec": round(runtime_sec, 2),
        "anomalies_injectees": len(df_inj),
        "anomalies_detectees": int(df_inj["detectee"].sum()),
        "recall_global_pct": round(recall_total, 2),
        "recall_moderee_6xMAD_pct": round(recall_mod, 2),
        "recall_forte_12xMAD_pct": round(recall_str, 2),
    }])

    df_inj.to_csv(results_dir / "landsat_validation_injection_details.csv", index=False, encoding="utf-8")
    summary.to_csv(results_dir / "landsat_validation_injection_summary.csv", index=False, encoding="utf-8")
    print("\n=== Résumé Validation Injection Artificielle ===")
    print(summary.to_string(index=False))
    return summary


def run_cross_band_comparison(results_dir: Path, radius_m: float = 60.0) -> pd.DataFrame | None:
    print(f"\n[2/2] Comparaison croisée des bandes (rayon = {radius_m} m)...")
    b10_files = sorted(results_dir.glob("*_B10_anomalies.csv"))
    b5_files = sorted(results_dir.glob("*_B5_anomalies.csv"))
    b6_files = sorted(results_dir.glob("*_B6_anomalies.csv"))

    if not (b10_files and b5_files and b6_files):
        print("   -> Fichiers CSV B10, B5 ou B6 manquants dans results/.")
        return None

    b10 = pd.read_csv(b10_files[0])
    b5 = pd.read_csv(b5_files[0])
    b6 = pd.read_csv(b6_files[0])

    tree_b5 = cKDTree(b5[["x_source", "y_source"]].to_numpy())
    tree_b6 = cKDTree(b6[["x_source", "y_source"]].to_numpy())

    d_b5, _ = tree_b5.query(b10[["x_source", "y_source"]].to_numpy(), k=1)
    d_b6, _ = tree_b6.query(b10[["x_source", "y_source"]].to_numpy(), k=1)

    b10["presente_B5"] = d_b5 <= radius_m
    b10["presente_B6"] = d_b6 <= radius_m
    b10["nb_bandes"] = 1 + b10["presente_B5"].astype(int) + b10["presente_B6"].astype(int)
    b10["classification"] = np.where(
        b10["nb_bandes"] == 1,
        "unique_B10_suspecte",
        "multi_bandes_naturelle",
    )

    summary = pd.DataFrame([{
        "rayon_correspondance_m": radius_m,
        "total_anomalies_B10": len(b10),
        "unique_B10_suspecte": int((b10["nb_bandes"] == 1).sum()),
        "pct_unique_suspecte": round(100.0 * (b10["nb_bandes"] == 1).mean(), 2),
        "multi_bandes_naturelle": int((b10["nb_bandes"] >= 2).sum()),
        "pct_multi_bandes": round(100.0 * (b10["nb_bandes"] >= 2).mean(), 2),
        "presentes_sur_3_bandes": int((b10["nb_bandes"] == 3).sum()),
    }])

    b10.to_csv(results_dir / "landsat_cross_band_details.csv", index=False, encoding="utf-8")
    summary.to_csv(results_dir / "landsat_cross_band_summary.csv", index=False, encoding="utf-8")
    print("\n=== Résumé Comparaison Croisée (B10 vs B5 & B6) ===")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) > 1:
        zip_file = Path(sys.argv[1])
    else:
        candidates = list((project_root / "data").rglob("*.zip"))
        if not candidates:
            print('Usage : python validate_landsat.py "CHEMIN_VERS_TON_FICHIER.zip"')
            sys.exit(1)
        zip_file = candidates[0]

    run_synthetic_injection_test(zip_file, results_dir)
    run_cross_band_comparison(results_dir, radius_m=60.0)
    print(f"\nTerminé ! Tous les fichiers de validation sont dans : {results_dir}")

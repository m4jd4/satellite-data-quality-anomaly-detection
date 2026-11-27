"""Détection d'anomalies silencieuses dans une bande Landsat.

Lancer avec : python -m streamlit run silent_error_detection_M.py
"""

from __future__ import annotations

from pathlib import Path
import re
import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.path import Path as MatplotlibPath
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import shapefile
import streamlit as st
from rasterio.transform import xy
from rasterio import Affine
from rasterio.warp import transform as reproject_coordinates
from scipy.ndimage import find_objects, label, median_filter


st.set_page_config(page_title="Détection d'erreurs Landsat", layout="wide")


def list_zip_tiffs(uploaded_file) -> list[str]:
    """Liste les chemins TIFF dans le ZIP sans rien extraire."""
    uploaded_file.seek(0)
    with ZipFile(uploaded_file) as archive:
        return sorted(
            {
                m.filename
                for m in archive.infolist()
                if not m.is_dir() and m.filename.lower().endswith((".tif", ".tiff"))
            },
            key=str.lower,
        )


def extract_selected_members(uploaded_file, member_names: list[str], destination: Path) -> list[Path]:
    """Extrait uniquement les fichiers demandés, en bloquant tout chemin hors du dossier temporaire."""
    uploaded_file.seek(0)
    extracted: list[Path] = []
    root = destination.resolve()
    with ZipFile(uploaded_file) as archive:
        for name in member_names:
            target = (destination / name).resolve()
            if root not in target.parents and target != root:
                raise ValueError("Le ZIP contient un chemin non autorisé.")
            archive.extract(name, destination)
            extracted.append(target)
    return extracted


def read_band(path: Path, analysis_step: int) -> tuple[np.ndarray, object, object]:
    with rasterio.open(path) as src:
        height = max(1, int(np.ceil(src.height / analysis_step)))
        width = max(1, int(np.ceil(src.width / analysis_step)))
        image = src.read(1, out_shape=(height, width), resampling=Resampling.nearest, masked=True).astype("float32").filled(np.nan)
        affine = src.transform * Affine.scale(src.width / width, src.height / height)
        return image, affine, src.crs


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    """Médiane et échelle robuste (MAD), sans créer un tableau de scores supplémentaire."""
    center = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale


def qa_invalid_mask(qa_path: Path | None, expected_shape: tuple[int, int], exclude_water: bool) -> np.ndarray:
    """Exclut les bits Landsat QA_PIXEL : fill, nuage, ombre, cirrus et neige."""
    if qa_path is None:
        return np.zeros(expected_shape, dtype=bool)
    with rasterio.open(qa_path) as source:
        qa = source.read(1, out_shape=expected_shape, resampling=Resampling.nearest)
    if qa.shape != expected_shape:
        return np.zeros(expected_shape, dtype=bool)
    rejected_bits = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    if exclude_water:
        rejected_bits |= 1 << 7
    return (qa & rejected_bits) != 0


def local_residuals_by_blocks(image: np.ndarray, valid: np.ndarray, window_size: int, block_size: int = 1024) -> np.ndarray:
    """Calcule l'écart à la médiane locale par blocs avec un halo d'un pixel."""
    fill_value = float(np.nanmedian(image[valid]))
    height, width = image.shape
    residuals = np.full(image.shape, np.nan, dtype=np.float32)
    halo = window_size // 2
    for row_start in range(0, height, block_size):
        row_end = min(row_start + block_size, height)
        for col_start in range(0, width, block_size):
            col_end = min(col_start + block_size, width)
            halo_row_start, halo_row_end = max(0, row_start - halo), min(height, row_end + halo)
            halo_col_start, halo_col_end = max(0, col_start - halo), min(width, col_end + halo)
            tile = np.where(
                valid[halo_row_start:halo_row_end, halo_col_start:halo_col_end],
                image[halo_row_start:halo_row_end, halo_col_start:halo_col_end],
                fill_value,
            )
            local_median = median_filter(tile, size=window_size, mode="nearest")
            core_row_start, core_row_end = row_start - halo_row_start, row_end - halo_row_start
            core_col_start, core_col_end = col_start - halo_col_start, col_end - halo_col_start
            residuals[row_start:row_end, col_start:col_end] = (
                image[row_start:row_end, col_start:col_end]
                - local_median[core_row_start:core_row_end, core_col_start:core_col_end]
            )
    residuals[~valid] = np.nan
    return residuals


def detect_anomalies(image: np.ndarray, excluded: np.ndarray, threshold: float, method: str, window_size: int):
    valid = np.isfinite(image) & (image > 0) & ~excluded
    if not valid.any():
        raise ValueError("La bande ne contient aucun pixel exploitable.")

    values = image[valid]
    if method == "Écart local (conseillé)":
        score_image = local_residuals_by_blocks(image, valid, window_size)
        center, scale = robust_location_scale(score_image[valid])
        np.subtract(score_image, center, out=score_image)
        np.divide(score_image, scale, out=score_image)
        np.abs(score_image, out=score_image)
        score_image[~valid] = np.nan
        anomaly_mask = valid & (score_image >= threshold)
        unit = "écart au voisinage"
    else:
        center, scale = robust_location_scale(values)
        score_image = np.full(image.shape, np.nan, dtype=np.float32)
        np.subtract(image, center, out=score_image, where=valid)
        np.divide(score_image, scale, out=score_image, where=valid)
        np.abs(score_image, out=score_image, where=valid)
        anomaly_mask = valid & (score_image >= threshold)
        unit = "valeur de bande"

    labels, count = label(anomaly_mask, structure=np.ones((3, 3), dtype=int))
    return anomaly_mask, labels, count, score_image, center, scale, unit, valid


def geojson_bytes(results: pd.DataFrame) -> bytes:
    features = []
    for row in results.dropna(subset=["longitude", "latitude"]).to_dict("records"):
        properties = {key: value for key, value in row.items() if key not in {"longitude", "latitude"}}
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]}, "properties": properties})
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False).encode("utf-8")


def build_results(image, labels, region_count, score_image, affine, crs, min_region_size):
    columns = ["region_id", "pixel_x", "pixel_y", "pixels_dans_region", "valeur", "score_robuste", "x_source", "y_source", "longitude", "latitude"]
    if region_count == 0:
        return pd.DataFrame(columns=columns)

    counts = np.bincount(labels.ravel())
    slices = find_objects(labels)
    rows = []
    for region_id, sl in enumerate(slices, start=1):
        if sl is None or counts[region_id] < min_region_size:
            continue
        local_y, local_x = np.where(labels[sl] == region_id)
        y = local_y + sl[0].start
        x = local_x + sl[1].start
        best = int(np.nanargmax(score_image[y, x]))
        row, col = int(y[best]), int(x[best])
        x_coord, y_coord = xy(affine, row, col, offset="center")
        rows.append({
            "region_id": region_id,
            "pixel_x": col,
            "pixel_y": row,
            "pixels_dans_region": int(counts[region_id]),
            "valeur": float(image[row, col]),
            "score_robuste": float(score_image[row, col]),
            "x_source": float(x_coord),
            "y_source": float(y_coord),
            "longitude": np.nan,
            "latitude": np.nan,
        })

    df = pd.DataFrame(rows, columns=columns)
    if not df.empty and crs:
        lon, lat = reproject_coordinates(crs, "EPSG:4326", df["x_source"].tolist(), df["y_source"].tolist())
        df["longitude"] = lon
        df["latitude"] = lat
    return df.sort_values("score_robuste", ascending=False, ignore_index=True)


def plot_image(image, results, title):
    low, high = np.nanpercentile(image, [2, 98])
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.imshow(image, cmap="gray", vmin=low, vmax=high)
    if not results.empty:
        axis.scatter(results.pixel_x, results.pixel_y, marker="x", c="red", s=65, linewidths=1.8, label="Anomalies")
        axis.legend()
    axis.set(title=title, xlabel="Pixel X", ylabel="Pixel Y")
    return figure


def scene_footprint(image_shape, affine, crs):
    if crs is None:
        return None
    height, width = image_shape
    rows = [0, 0, height, height, 0]
    cols = [0, width, width, 0, 0]
    source_x, source_y = xy(affine, rows, cols, offset="ul")
    longitude, latitude = reproject_coordinates(crs, "EPSG:4326", source_x, source_y)
    return np.asarray(longitude), np.asarray(latitude)


def plot_morocco_map(footprint, results, shapefile_path: Path | None):
    figure, axis = plt.subplots(figsize=(10, 7))
    if shapefile_path and shapefile_path.exists():
        reader = shapefile.Reader(str(shapefile_path))
        for shape in reader.shapes():
            points = np.asarray(shape.points)
            for start, end in zip(list(shape.parts) + [len(points)], list(shape.parts[1:]) + [len(points)]):
                axis.plot(points[start:end, 0], points[start:end, 1], color="#5a5a5a", linewidth=0.6)
    if footprint is not None:
        longitude, latitude = footprint
        axis.fill(longitude, latitude, color="#3182bd", alpha=0.25, label="Emprise Landsat")
        axis.plot(longitude, latitude, color="#08519c", linewidth=1.5)
    if not results.empty:
        axis.scatter(results.longitude, results.latitude, marker="x", c="red", s=60, label="Anomalies")
    axis.set(title="Localisation de la scène et des anomalies", xlabel="Longitude", ylabel="Latitude")
    axis.grid(alpha=0.25)
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(loc="best")
    return figure


def filter_to_morocco(results: pd.DataFrame, shapefile_path: Path | None) -> tuple[pd.DataFrame, int]:
    if results.empty or shapefile_path is None or not shapefile_path.exists():
        return results, 0
    coordinates = results[["longitude", "latitude"]].to_numpy()
    known_location = np.isfinite(coordinates).all(axis=1)
    inside = np.zeros(len(results), dtype=bool)
    reader = shapefile.Reader(str(shapefile_path))
    for shape in reader.shapes():
        points = np.asarray(shape.points)
        parts = list(shape.parts) + [len(points)]
        for start, end in zip(parts[:-1], parts[1:]):
            if end - start >= 3:
                inside |= MatplotlibPath(points[start:end]).contains_points(coordinates)
    keep = inside | ~known_location
    return results.loc[keep].reset_index(drop=True), int((~keep).sum())


def spectral_band_members(member_names: list[str]) -> list[str]:
    """Conserve uniquement les bandes B1…B11 présentes dans le ZIP."""
    return [name for name in member_names if re.search(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", Path(name).name, re.IGNORECASE)]


def matching_qa_member(band_member: str, all_members: list[str]) -> str | None:
    prefix = re.sub(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", "", Path(band_member).name, flags=re.IGNORECASE)
    target = f"{prefix}_QA_PIXEL"
    return next((name for name in all_members if Path(name).stem.upper() == target.upper()), None)


st.title("🛰️ Détection d'erreurs silencieuses — Landsat")
st.caption("Détecte les valeurs qui s'écartent fortement de leur voisinage ou de la distribution globale.")

with st.sidebar:
    threshold = st.slider("Seuil robuste (z-score)", 2.0, 10.0, 4.0, 0.1)
    method = st.radio("Méthode", ["Écart local (conseillé)", "Distribution globale"])
    analysis_step = st.select_slider("Pas d'analyse (accélération)", options=[1, 2, 4, 8], value=1)
    window_size = st.select_slider("Voisinage local", options=[3, 5, 7, 9], value=3, disabled=method != "Écart local (conseillé)")
    min_region_size = st.number_input("Taille minimale d'une région (pixels analysés)", 1, 10_000, 5)
    edge_margin = st.number_input("Marge à exclure au bord (pixels source)", 0, 2_000, 150, 10)
    exclude_water = st.checkbox("Exclure eau / mer (QA_PIXEL)", value=True)

uploaded = st.file_uploader("Charger une archive ZIP Landsat", type="zip")
if uploaded is None:
    st.info("Ajoutez un ZIP Landsat pour commencer.")
    st.stop()

project_root = Path(__file__).resolve().parents[1]
country_shapes = list((project_root / "data" / "shapefiles" / "maroc").glob("*.shp"))
country_shape_path = country_shapes[0] if country_shapes else None

try:
    all_tiff_members = list_zip_tiffs(uploaded)
    if not all_tiff_members:
        st.error("Aucun fichier TIFF (.tif ou .TIF) trouvé dans cette archive.")
        st.stop()
    band_members = spectral_band_members(all_tiff_members)
    if not band_members:
        st.error("Aucune bande spectrale Landsat (B1 à B11) trouvée dans cette archive.")
        st.stop()

    lookup = {Path(name).name: name for name in band_members}
    selected_name = st.selectbox("Bande à analyser", list(lookup))
    selected_member = lookup[selected_name]
    qa_member = matching_qa_member(selected_member, all_tiff_members)

    with st.spinner("Extraction ciblée et détection des anomalies…"):
        with TemporaryDirectory(prefix="landsat_") as folder:
            members_to_extract = [selected_member] + ([qa_member] if qa_member else [])
            extracted_paths = extract_selected_members(uploaded, members_to_extract, Path(folder))
            band_path = extracted_paths[0]
            qa_path = extracted_paths[1] if qa_member else None

            image, affine, crs = read_band(band_path, int(analysis_step))
            excluded = qa_invalid_mask(qa_path, image.shape, exclude_water)
            raw_valid_pixels = int((np.isfinite(image) & (image > 0)).sum())
            qa_excluded_pixels = int(excluded.sum())
            margin = int(np.ceil(edge_margin / analysis_step))
            if margin:
                excluded[:margin, :] = True
                excluded[-margin:, :] = True
                excluded[:, :margin] = True
                excluded[:, -margin:] = True
            anomaly_mask, labels, count, score_image, center, scale, unit, valid = detect_anomalies(
                image, excluded, threshold, method, int(window_size)
            )
            results = build_results(image, labels, count, score_image, affine, crs, int(min_region_size))
            results, regions_outside_morocco = filter_to_morocco(results, country_shape_path)

            # Sauvegarde automatique CSV & GeoJSON dans results/
            results_dir = project_root / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            band_stem = Path(selected_name).stem
            auto_csv_path = results_dir / f"{band_stem}_anomalies.csv"
            auto_geojson_path = results_dir / f"{band_stem}_anomalies.geojson"
            results.to_csv(auto_csv_path, index=False, encoding="utf-8")
            auto_geojson_path.write_bytes(geojson_bytes(results))
except (ValueError, rasterio.errors.RasterioError, OSError) as error:
    st.error(f"Impossible d'analyser l'archive : {error}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Pixels exploitables", f"{valid.sum():,}")
col2.metric("Régions anormales", len(results))
col3.metric("Seuil appliqué", f"{threshold:.1f}")
col4, col5, col6 = st.columns(3)
col4.metric("Taux d'anomalies", f"{100 * anomaly_mask.sum() / valid.sum():.4f} %")
col5.metric("Valeurs min / max", f"{np.nanmin(image[valid]):.0f} / {np.nanmax(image[valid]):.0f}")
col6.metric("Score maximal", f"{np.nanmax(score_image):.2f}")
if qa_member:
    st.caption(
        f"QA_PIXEL : {qa_excluded_pixels:,} pixels exclus sur {raw_valid_pixels:,} avant le masque "
        f"(eau exclue : {'oui' if exclude_water else 'non'}). Pas d'analyse : {analysis_step}."
    )
else:
    st.caption("Masque qualité QA_PIXEL indisponible dans cette archive.")
if country_shape_path:
    st.caption(f"Filtre territorial Maroc (Sahara compris) : {regions_outside_morocco} région(s) hors territoire exclue(s).")

left, right = st.columns(2)
fig_orig = plot_image(image, pd.DataFrame(), f"Bande originale : {selected_name}")
fig_anom = plot_image(image, results, "Anomalies détectées")
auto_anom_png = results_dir / f"{band_stem}_anomalies.png"
fig_anom.savefig(auto_anom_png, dpi=150, bbox_inches="tight")
with left:
    st.pyplot(fig_orig, clear_figure=True)
with right:
    st.pyplot(fig_anom, clear_figure=True)

st.subheader("Anomalies et localisation")
st.success(
    f"Résultats sauvegardés automatiquement dans `{results_dir}` : "
    f"`{auto_csv_path.name}`, `{auto_geojson_path.name}` et les figures PNG."
)
st.download_button(
    "Télécharger les résultats CSV",
    results.to_csv(index=False).encode("utf-8"),
    f"{band_stem}_anomalies.csv",
    "text/csv",
)
st.download_button("Télécharger GeoJSON (QGIS)", geojson_bytes(results), f"{band_stem}_anomalies.geojson", "application/geo+json")

with st.expander("Validation du seuil"):
    sensitivity = pd.DataFrame({"seuil": [3, 4, 5], "pixels détectés": [int((score_image[valid] >= value).sum()) for value in [3, 4, 5]]})
    st.dataframe(sensitivity, hide_index=True, use_container_width=True)

footprint = scene_footprint(image.shape, affine, crs)
st.subheader("Carte du Maroc")
if footprint is not None:
    fig_map = plot_morocco_map(footprint, results, country_shape_path)
    fig_map.savefig(results_dir / f"{band_stem}_morocco_map.png", dpi=150, bbox_inches="tight")
    st.pyplot(fig_map, clear_figure=True)
else:
    st.warning("Le TIFF n'a pas de système de coordonnées : la carte est indisponible.")

if results.empty:
    st.success("Aucune anomalie ne dépasse le seuil choisi. Diminuez le seuil vers 3 si vous souhaitez une détection plus sensible.")
else:
    st.dataframe(results.round({"valeur": 3, "score_robuste": 3, "longitude": 6, "latitude": 6}), use_container_width=True)
    geographic = results.dropna(subset=["latitude", "longitude"])
    if not geographic.empty:
        st.subheader("Carte des anomalies")
        st.map(geographic.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])
    elif crs is None:
        st.warning("Le TIFF n'a pas de système de coordonnées : une localisation en longitude/latitude est impossible.")

with st.expander("Informations techniques"):
    st.write({"bande": selected_name, "CRS": str(crs), "méthode": method, "masque_QA_PIXEL": Path(qa_member).name if qa_member else "absent", "pixels_exclus_QA": int(excluded.sum()), "filtre_territorial": "Maroc, Sahara compris" if country_shape_path else "absent", "régions_hors_territoire_exclues": regions_outside_morocco, "référence_médiane": center, "échelle_robuste": scale, "unité_testée": unit})
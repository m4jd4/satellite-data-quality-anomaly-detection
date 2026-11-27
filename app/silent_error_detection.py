"""Silent radiometric anomaly detection for Landsat Level-1 bands.

Run with:
    python -m streamlit run app/silent_error_detection.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.path import Path as MatplotlibPath
import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.transform import xy
from rasterio.warp import transform as reproject_coordinates
from scipy.ndimage import find_objects, label, median_filter
import shapefile
import streamlit as st


st.set_page_config(page_title="Landsat Anomaly Detection", layout="wide")


def list_zip_tiffs(uploaded_file) -> list[str]:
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
    """Extract only requested archive members while preventing path traversal."""
    uploaded_file.seek(0)
    extracted: list[Path] = []
    root = destination.resolve()
    with ZipFile(uploaded_file) as archive:
        for name in member_names:
            target = (destination / name).resolve()
            if root not in target.parents and target != root:
                raise ValueError("Archive contains an unsafe file path.")
            archive.extract(name, destination)
            extracted.append(target)
    return extracted


def read_band(path: Path, analysis_step: int) -> tuple[np.ndarray, object, object]:
    with rasterio.open(path) as src:
        height = max(1, int(np.ceil(src.height / analysis_step)))
        width = max(1, int(np.ceil(src.width / analysis_step)))
        image = (
            src.read(1, out_shape=(height, width), resampling=Resampling.nearest, masked=True)
            .astype("float32")
            .filled(np.nan)
        )
        affine = src.transform * Affine.scale(src.width / width, src.height / height)
        return image, affine, src.crs


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return center, scale


def qa_invalid_mask(qa_path: Path | None, expected_shape: tuple[int, int], exclude_water: bool) -> np.ndarray:
    """Mask Landsat QA_PIXEL bits for fill, clouds, shadows, cirrus, snow, and optionally water."""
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


def local_residuals_by_blocks(
    image: np.ndarray,
    valid: np.ndarray,
    window_size: int,
    block_size: int = 1024,
) -> np.ndarray:
    """Compute local median residuals in tiles with a halo to keep memory usage low."""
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
        raise ValueError("No valid pixels found in the selected band.")

    values = image[valid]
    if method == "Local residual (recommended)":
        score_image = local_residuals_by_blocks(image, valid, window_size)
        center, scale = robust_location_scale(score_image[valid])
        np.subtract(score_image, center, out=score_image)
        np.divide(score_image, scale, out=score_image)
        np.abs(score_image, out=score_image)
        score_image[~valid] = np.nan
        anomaly_mask = valid & (score_image >= threshold)
        unit = "local neighborhood residual"
    else:
        center, scale = robust_location_scale(values)
        score_image = np.full(image.shape, np.nan, dtype=np.float32)
        np.subtract(image, center, out=score_image, where=valid)
        np.divide(score_image, scale, out=score_image, where=valid)
        np.abs(score_image, out=score_image, where=valid)
        anomaly_mask = valid & (score_image >= threshold)
        unit = "band value"

    labels, count = label(anomaly_mask, structure=np.ones((3, 3), dtype=int))
    return anomaly_mask, labels, count, score_image, center, scale, unit, valid


def geojson_bytes(results: pd.DataFrame) -> bytes:
    features = []
    for row in results.dropna(subset=["longitude", "latitude"]).to_dict("records"):
        properties = {key: value for key, value in row.items() if key not in {"longitude", "latitude"}}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
                "properties": properties,
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False).encode("utf-8")


def build_results(image, labels, region_count, score_image, affine, crs, min_region_size):
    columns = [
        "region_id",
        "pixel_x",
        "pixel_y",
        "region_pixels",
        "value",
        "robust_score",
        "x_source",
        "y_source",
        "longitude",
        "latitude",
    ]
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
        rows.append(
            {
                "region_id": region_id,
                "pixel_x": col,
                "pixel_y": row,
                "region_pixels": int(counts[region_id]),
                "value": float(image[row, col]),
                "robust_score": float(score_image[row, col]),
                "x_source": float(x_coord),
                "y_source": float(y_coord),
                "longitude": np.nan,
                "latitude": np.nan,
            }
        )

    df = pd.DataFrame(rows, columns=columns)
    if not df.empty and crs:
        lon, lat = reproject_coordinates(crs, "EPSG:4326", df["x_source"].tolist(), df["y_source"].tolist())
        df["longitude"] = lon
        df["latitude"] = lat
    return df.sort_values("robust_score", ascending=False, ignore_index=True)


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


def plot_footprint_map(footprint, results, shapefile_path: Path | None):
    figure, axis = plt.subplots(figsize=(10, 7))
    if shapefile_path and shapefile_path.exists():
        reader = shapefile.Reader(str(shapefile_path))
        for shape in reader.shapes():
            points = np.asarray(shape.points)
            for start, end in zip(list(shape.parts) + [len(points)], list(shape.parts[1:]) + [len(points)]):
                axis.plot(points[start:end, 0], points[start:end, 1], color="#5a5a5a", linewidth=0.6)
    if footprint is not None:
        longitude, latitude = footprint
        axis.fill(longitude, latitude, color="#3182bd", alpha=0.25, label="Landsat footprint")
        axis.plot(longitude, latitude, color="#08519c", linewidth=1.5)
    if not results.empty:
        axis.scatter(results.longitude, results.latitude, marker="x", c="red", s=60, label="Anomalies")
    axis.set(title="Scene Footprint and Detected Anomalies", xlabel="Longitude", ylabel="Latitude")
    axis.grid(alpha=0.25)
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(loc="best")
    return figure


def filter_to_boundary(results: pd.DataFrame, shapefile_path: Path | None) -> tuple[pd.DataFrame, int]:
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
    return [name for name in member_names if re.search(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", Path(name).name, re.IGNORECASE)]


def matching_qa_member(band_member: str, all_members: list[str]) -> str | None:
    prefix = re.sub(r"_B(?:[1-9]|1[01])\.TIF{1,2}$", "", Path(band_member).name, flags=re.IGNORECASE)
    target = f"{prefix}_QA_PIXEL"
    return next((name for name in all_members if Path(name).stem.upper() == target.upper()), None)


st.title("Landsat Silent Anomaly Detection")
st.caption("Detects localized radiometric outliers using local median residuals or global MAD statistics.")

with st.sidebar:
    region_mode = st.radio(
        "Geographic scope",
        ["Global (any region)", "Morocco (case study)"],
        index=0,
    )
    threshold = st.slider("Robust threshold (z-score)", 2.0, 10.0, 4.0, 0.1)
    method = st.radio("Method", ["Local residual (recommended)", "Global distribution"])
    analysis_step = st.select_slider("Subsampling step", options=[1, 2, 4, 8], value=1)
    window_size = st.select_slider(
        "Local window size",
        options=[3, 5, 7, 9],
        value=3,
        disabled=method != "Local residual (recommended)",
    )
    min_region_size = st.number_input("Minimum region size (pixels)", 1, 10_000, 5)
    edge_margin = st.number_input("Edge margin to mask (source pixels)", 0, 2_000, 150, 10)
    exclude_water = st.checkbox("Exclude water (QA_PIXEL)", value=True)

uploaded = st.file_uploader("Upload a Landsat ZIP archive", type="zip")
if uploaded is None:
    st.info("Upload a Landsat ZIP archive to start.")
    st.stop()

project_root = Path(__file__).resolve().parents[1]
use_morocco_filter = region_mode == "Morocco (case study)"
country_shape_path = None
if use_morocco_filter:
    country_shapes = list((project_root / "data" / "shapefiles" / "maroc").glob("*.shp"))
    country_shape_path = country_shapes[0] if country_shapes else None

try:
    all_tiff_members = list_zip_tiffs(uploaded)
    if not all_tiff_members:
        st.error("No TIFF (.tif / .tiff) files found in the archive.")
        st.stop()
    band_members = spectral_band_members(all_tiff_members)
    if not band_members:
        st.error("No Landsat spectral bands (B1-B11) found in the archive.")
        st.stop()

    lookup = {Path(name).name: name for name in band_members}
    selected_name = st.selectbox("Select band", list(lookup))
    selected_member = lookup[selected_name]
    qa_member = matching_qa_member(selected_member, all_tiff_members)

    with st.spinner("Extracting selected band and running detection..."):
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
            if use_morocco_filter and country_shape_path:
                results, regions_outside_boundary = filter_to_boundary(results, country_shape_path)
            else:
                regions_outside_boundary = 0

            results_dir = project_root / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            band_stem = Path(selected_name).stem
            auto_csv_path = results_dir / f"{band_stem}_anomalies.csv"
            auto_geojson_path = results_dir / f"{band_stem}_anomalies.geojson"
            results.to_csv(auto_csv_path, index=False, encoding="utf-8")
            auto_geojson_path.write_bytes(geojson_bytes(results))
except (ValueError, rasterio.errors.RasterioError, OSError) as error:
    st.error(f"Failed to process archive: {error}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Valid pixels", f"{valid.sum():,}")
col2.metric("Anomaly regions", len(results))
col3.metric("Threshold", f"{threshold:.1f}")
col4, col5, col6 = st.columns(3)
col4.metric("Anomaly rate", f"{100 * anomaly_mask.sum() / valid.sum():.4f}%")
col5.metric("Min / Max value", f"{np.nanmin(image[valid]):.0f} / {np.nanmax(image[valid]):.0f}")
col6.metric("Max score", f"{np.nanmax(score_image):.2f}")

if qa_member:
    st.caption(
        f"QA_PIXEL: {qa_excluded_pixels:,} pixels masked out of {raw_valid_pixels:,} "
        f"(water excluded: {'yes' if exclude_water else 'no'}). Step: {analysis_step}."
    )
else:
    st.caption("QA_PIXEL band not found in this archive.")

if use_morocco_filter:
    if country_shape_path:
        st.caption(f"Territorial filter (Morocco): {regions_outside_boundary} region(s) outside boundary excluded.")
    else:
        st.caption("Morocco case study selected, but no local shapefile was found.")

left, right = st.columns(2)
fig_orig = plot_image(image, pd.DataFrame(), f"Original band: {selected_name}")
fig_anom = plot_image(image, results, "Detected anomalies")
auto_anom_png = results_dir / f"{band_stem}_anomalies.png"
fig_anom.savefig(auto_anom_png, dpi=150, bbox_inches="tight")
with left:
    st.pyplot(fig_orig, clear_figure=True)
with right:
    st.pyplot(fig_anom, clear_figure=True)

st.subheader("Anomalies and Export")
st.success(
    f"Saved outputs to `{results_dir}`: "
    f"`{auto_csv_path.name}`, `{auto_geojson_path.name}`, and PNG figures."
)
st.download_button(
    "Download CSV",
    results.to_csv(index=False).encode("utf-8"),
    f"{band_stem}_anomalies.csv",
    "text/csv",
)
st.download_button(
    "Download GeoJSON (QGIS)",
    geojson_bytes(results),
    f"{band_stem}_anomalies.geojson",
    "application/geo+json",
)

with st.expander("Threshold sensitivity"):
    sensitivity = pd.DataFrame(
        {
            "threshold": [3, 4, 5],
            "flagged_pixels": [int((score_image[valid] >= value).sum()) for value in [3, 4, 5]],
        }
    )
    st.dataframe(sensitivity, hide_index=True, use_container_width=True)

footprint = scene_footprint(image.shape, affine, crs)
st.subheader("Regional Map" if use_morocco_filter else "Scene Footprint Map")
if footprint is not None:
    fig_map = plot_footprint_map(footprint, results, country_shape_path)
    map_suffix = "morocco_map" if use_morocco_filter else "footprint_map"
    fig_map.savefig(results_dir / f"{band_stem}_{map_suffix}.png", dpi=150, bbox_inches="tight")
    st.pyplot(fig_map, clear_figure=True)
else:
    st.warning("CRS metadata missing: map cannot be generated.")

if results.empty:
    st.success("No anomalies exceeded the selected threshold.")
else:
    st.dataframe(
        results.round({"value": 3, "robust_score": 3, "longitude": 6, "latitude": 6}),
        use_container_width=True,
    )
    geographic = results.dropna(subset=["latitude", "longitude"])
    if not geographic.empty:
        st.subheader("Interactive Map")
        st.map(geographic.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])
    elif crs is None:
        st.warning("CRS metadata missing: geographic coordinates unavailable.")

with st.expander("Technical metadata"):
    st.write(
        {
            "band": selected_name,
            "crs": str(crs),
            "geographic_scope": region_mode,
            "method": method,
            "qa_pixel_mask": Path(qa_member).name if qa_member else "none",
            "masked_pixels": int(excluded.sum()),
            "territorial_filter": "Morocco" if (use_morocco_filter and country_shape_path) else "none",
            "excluded_outside_territory": regions_outside_boundary,
            "median_reference": center,
            "robust_scale": scale,
            "metric_unit": unit,
        }
    )
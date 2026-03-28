"""
pipeline/data_fetch.py — Satellite Image Retrieval via Google Earth Engine
===========================================================================
Fetches Sentinel-2 (preferred) or Landsat-8 (fallback) satellite imagery
for a given bounding box and date range. Includes caching to avoid
redundant downloads.
"""

import os
import json
import hashlib
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

try:
    import ee
    EE_AVAILABLE = True
except ImportError:
    EE_AVAILABLE = False
    print("[WARNING] earthengine-api not installed. Install with: pip install earthengine-api")

# ─────────────────────────── Configuration ───────────────────────────

CACHE_DIR = Path("data/satellite_images")
MAX_CLOUD_COVER = 20  # Maximum cloud cover percentage
DEFAULT_SCALE = 10    # Sentinel-2 resolution in meters

# Bands to fetch
SENTINEL2_BANDS = ['B4', 'B3', 'B2']  # RGB
LANDSAT8_BANDS = ['B4', 'B3', 'B2']   # RGB

# ─────────────────────────── Earth Engine Init ───────────────────────

_ee_initialized = False
_ee_project = None


def initialize_ee(project_id: Optional[str] = None):
    """
    Initialize Google Earth Engine.

    Authentication methods (tried in order):
    1. Already authenticated (credentials cached from `earthengine authenticate`)
    2. Service account key file (via GEE_SERVICE_ACCOUNT_KEY env var)
    3. Interactive authentication (fallback)

    Args:
        project_id: Optional GEE project ID (or from GEE_PROJECT_ID env var)
    """
    global _ee_initialized, _ee_project

    # Allow re-init if project changed
    if _ee_initialized and _ee_project == (project_id or os.getenv("GEE_PROJECT_ID", "")):
        return

    if not EE_AVAILABLE:
        raise ImportError("earthengine-api is not installed. Run: pip install earthengine-api")

    project = project_id or os.getenv("GEE_PROJECT_ID", "")

    # Method 1: Try default credentials (from `earthengine authenticate`)
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        _ee_initialized = True
        _ee_project = project
        print("[GEE] Initialized with default credentials")
        return
    except Exception as e:
        print(f"[GEE] Default init failed: {e}")

    # Method 2: Service account key file
    sa_key_path = os.getenv("GEE_SERVICE_ACCOUNT_KEY", "")
    if sa_key_path and os.path.exists(sa_key_path):
        try:
            with open(sa_key_path) as f:
                key_data = json.load(f)
            credentials = ee.ServiceAccountCredentials(
                key_data.get("client_email", ""),
                sa_key_path
            )
            if project:
                ee.Initialize(credentials, project=project)
            else:
                ee.Initialize(credentials)
            _ee_initialized = True
            print("[GEE] Initialized with service account")
            return
        except Exception as e:
            print(f"[GEE] Service account init failed: {e}")

    # Method 3: Interactive authentication
    try:
        print("[GEE] Attempting interactive authentication...")
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        _ee_initialized = True
        print("[GEE] Initialized after interactive authentication")
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize Earth Engine: {e}\n"
            f"Options:\n"
            f"  1. Run 'earthengine authenticate' in terminal\n"
            f"  2. Set GEE_SERVICE_ACCOUNT_KEY env var to service account JSON path\n"
            f"  3. Set GEE_PROJECT_ID env var to your GEE project ID"
        )


# ─────────────────────────── Caching ─────────────────────────────────

def _cache_key(bbox: Dict, start_date: str, end_date: str,
               use_indices: bool = False) -> str:
    """Generate a unique cache key for a fetch request."""
    key_str = (
        f"{bbox['min_lat']:.6f}_{bbox['min_lon']:.6f}_{bbox['max_lat']:.6f}_"
        f"{bbox['max_lon']:.6f}_{start_date}_{end_date}_idx{int(use_indices)}"
    )
    return hashlib.md5(key_str.encode()).hexdigest()


def _load_from_cache(cache_key: str) -> Optional[np.ndarray]:
    """Load cached satellite image if available and valid."""
    cache_path = CACHE_DIR / f"{cache_key}.npy"
    meta_path = CACHE_DIR / f"{cache_key}_meta.json"

    if cache_path.exists():
        image = np.load(str(cache_path))
        # Reject cached images that are empty or too small
        if image.size < 100 or image.max() < 1e-6:
            print(f"[CACHE] Cached data {cache_key} is empty/invalid, ignoring")
            cache_path.unlink(missing_ok=True)
            if meta_path.exists():
                meta_path.unlink(missing_ok=True)
            return None
        print(f"[CACHE] Loading cached data: {cache_key}")
        meta = {}
        if meta_path.exists():
            with open(str(meta_path)) as f:
                meta = json.load(f)
        return image, meta

    return None


def _save_to_cache(cache_key: str, image: np.ndarray, meta: Dict):
    """Save satellite image to cache (only if image is valid)."""
    if image is None or image.size < 100 or image.max() < 1e-6:
        print(f"[CACHE] Skipping save — image is empty/invalid")
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(CACHE_DIR / f"{cache_key}.npy"), image)
    with open(str(CACHE_DIR / f"{cache_key}_meta.json"), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"[CACHE] Saved to cache: {cache_key}")


# ─────────────────────────── Sentinel-2 Fetch ────────────────────────

def mask_s2_clouds(image):
    scl = image.select("SCL")

    mask = (
        scl.eq(4)  # vegetation
        .Or(scl.eq(5))  # bare soil
        .Or(scl.eq(6))  # water
        .Or(scl.eq(7))  # unclassified
    )

    return image.updateMask(mask)


def fetch_sentinel2(bbox: Dict, start_date: str, end_date: str,
                    scale: int = DEFAULT_SCALE,
                    project_id: Optional[str] = None,
                    use_indices: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    Fetch Sentinel-2 imagery from Google Earth Engine.

    Args:
        use_indices: If True, append NDVI and NDWI (5 channels:
            B4, B3, B2, NDVI, NDWI). If False, RGB only (3 channels) — legacy behavior.
    """
    initialize_ee(project_id)

    region = ee.Geometry.Rectangle([
        bbox["min_lon"], bbox["min_lat"],
        bbox["max_lon"], bbox["max_lat"]
    ])

    # Fetch Sentinel-2 Surface Reflectance (harmonized collection)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
    )
    collection = collection.map(mask_s2_clouds)

    count = collection.size().getInfo()
    print(f"[GEE] Found {count} Sentinel-2 images for {start_date} to {end_date}")

    if count == 0:
        raise ValueError(
            f"No Sentinel-2 images found for the given region and date range. "
            f"Try expanding the date range or increasing cloud cover tolerance."
        )

    if use_indices:

        def _process(img):
            rgb = img.select(["B4", "B3", "B2"]).divide(10000)
            ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
            ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
            return rgb.addBands(ndvi).addBands(ndwi)
    else:

        def _process(img):
            return img.select(["B4", "B3", "B2"]).divide(10000)

    composite = collection.map(_process).median()
    image_array = _ee_image_to_numpy(
        composite, region, use_indices=use_indices, source="sentinel2"
    )

    band_names = (
        ['B4', 'B3', 'B2', 'NDVI', 'NDWI'] if use_indices else ['B4', 'B3', 'B2']
    )
    metadata = {
        "source": "Sentinel-2",
        "start_date": start_date,
        "end_date": end_date,
        "num_images": count,
        "scale": scale,
        "bbox": bbox,
        "timestamp": datetime.now().isoformat(),
        "band_names": band_names,
        "use_indices": use_indices,
    }

    return image_array, metadata


# ─────────────────────────── Landsat-8 Fetch (Fallback) ──────────────

def _mask_l8_clouds(image):
    """Mask clouds in Landsat-8 imagery."""
    qa = image.select('QA_PIXEL')
    cloud_mask = qa.bitwiseAnd(1 << 3).eq(0)
    shadow_mask = qa.bitwiseAnd(1 << 4).eq(0)
    return image.updateMask(cloud_mask.And(shadow_mask))


def fetch_landsat8(bbox: Dict, start_date: str, end_date: str,
                   scale: int = 30,
                   project_id: Optional[str] = None,
                   use_indices: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    Fetch Landsat-8 imagery as fallback when Sentinel-2 is unavailable.

    Args:
        bbox: Bounding box dict
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        scale: Spatial resolution in meters (Landsat is 30m)
        project_id: GEE Cloud Project ID
        use_indices: If True, append NDVI and NDWI (5 channels). Landsat uses
            SR_B5/SR_B4 for NDVI and SR_B3/SR_B5 for NDWI (no B8 band).

    Returns:
        Tuple of (image_array, metadata)
    """
    initialize_ee(project_id)

    region = ee.Geometry.Rectangle([
        bbox["min_lon"], bbox["min_lat"],
        bbox["max_lon"], bbox["max_lat"]
    ])

    collection = (
        ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt('CLOUD_COVER', MAX_CLOUD_COVER))
    )

    count = collection.size().getInfo()
    print(f"[GEE] Found {count} Landsat-8 images for {start_date} to {end_date}")

    if count == 0:
        raise ValueError("No Landsat-8 images found for the given region and date range.")

    if use_indices:

        def _process_l8_full(image):
            qa = image.select('QA_PIXEL')
            cloud_mask = qa.bitwiseAnd(1 << 3).eq(0)
            shadow_mask = qa.bitwiseAnd(1 << 4).eq(0)
            masked = image.updateMask(cloud_mask.And(shadow_mask))
            optical = masked.select(['SR_B4', 'SR_B3', 'SR_B2']).multiply(0.0000275).add(-0.2)
            ndvi = masked.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
            ndwi = masked.normalizedDifference(['SR_B3', 'SR_B5']).rename('NDWI')
            return optical.addBands(ndvi).addBands(ndwi)

        composite = collection.map(_process_l8_full).median()
        image_array = _ee_image_to_numpy(
            composite, region, use_indices=True, source="landsat8"
        )
        band_names = ['SR_B4', 'SR_B3', 'SR_B2', 'NDVI', 'NDWI']
    else:

        def _apply_scale(image):
            optical = image.select(['SR_B4', 'SR_B3', 'SR_B2']).multiply(0.0000275).add(-0.2)
            return image.addBands(optical, overwrite=True)

        collection = collection.map(_mask_l8_clouds)
        collection = collection.map(_apply_scale)
        composite = collection.median().select(['SR_B4', 'SR_B3', 'SR_B2'])
        image_array = _ee_image_to_numpy(
            composite, region, use_indices=False, source="landsat8"
        )
        band_names = ['SR_B4', 'SR_B3', 'SR_B2']

    metadata = {
        "source": "Landsat-8",
        "start_date": start_date,
        "end_date": end_date,
        "num_images": count,
        "scale": scale,
        "bbox": bbox,
        "timestamp": datetime.now().isoformat(),
        "band_names": band_names,
        "use_indices": use_indices,
    }

    return image_array, metadata


# ─────────────────────────── EE to NumPy ─────────────────────────────

def _download_thumb_png(url: str):
    """Download a getThumbURL PNG and return a PIL Image."""
    import urllib.request
    from PIL import Image
    import io

    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        img_data = response.read()
    return Image.open(io.BytesIO(img_data))


def _resize_to_match(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a 2D or HxWx1 array to (target_h, target_w) using bilinear."""
    from PIL import Image

    if arr.ndim == 2:
        pil_img = Image.fromarray(arr.astype(np.float32), mode='F')
    else:
        pil_img = Image.fromarray(arr[:, :, 0].astype(np.float32), mode='F')
    resized = pil_img.resize((target_w, target_h), Image.BILINEAR)
    out = np.array(resized, dtype=np.float32)
    if arr.ndim == 3:
        return out[:, :, np.newaxis]
    return out


def _ee_rgb_thumb_to_numpy(image, region, dimensions: int,
                           rgb_min: float, rgb_max: float) -> np.ndarray:
    """Single RGB thumbnail → (H, W, 3) float32 in [0, 1]."""
    url = image.getThumbURL({
        'region': region,
        'dimensions': dimensions,
        'min': rgb_min,
        'max': rgb_max,
        'format': 'png',
    })
    pil_img = _download_thumb_png(url).convert('RGB')
    rgb = np.array(pil_img).astype(np.float32) / 255.0
    return rgb


def _ee_index_thumb_to_numpy(image, region, dimensions: int,
                             band_name: str) -> np.ndarray:
    """
    Single-band index thumbnail (NDVI or NDWI) → (H, W) float32 in [-1, 1].
    Earth Engine maps [min, max] linearly to the PNG grayscale.
    """
    url = image.select(band_name).getThumbURL({
        'region': region,
        'dimensions': dimensions,
        'min': -1.0,
        'max': 1.0,
        'format': 'png',
    })
    pil_img = _download_thumb_png(url)
    if pil_img.mode != 'L':
        pil_img = pil_img.convert('L')
    gray = np.array(pil_img).astype(np.float32) / 255.0
    return gray * 2.0 - 1.0


def _ee_image_to_numpy(image, region, dimensions: int = 512,
                       use_indices: bool = False,
                       source: str = "sentinel2") -> np.ndarray:
    """
    Convert an Earth Engine image to a NumPy array via getThumbURL PNG downloads.

    Legacy path (use_indices=False): one RGB thumbnail, shape (H, W, 3).

    Extended path (use_indices=True): RGB + NDVI + NDWI thumbnails stacked to
    shape (H, W, 5) in order [R, G, B, NDVI, NDWI] (band names depend on source).
    """
    rgb_min = 0.0
    rgb_max = 0.3

    if not use_indices:
        try:
            rgb = _ee_rgb_thumb_to_numpy(image, region, dimensions, rgb_min, rgb_max)
            print(
                f"[GEE] output shape: {rgb.shape} | bands: [B4, B3, B2] (RGB) | "
                f"source={source}"
            )
            print(
                f"[GEE] Extracted Image via getThumbURL | shape: {rgb.shape} | "
                f"min: {rgb.min():.4f} | max: {rgb.max():.4f}"
            )
            return rgb
        except Exception as e:
            raise RuntimeError(f"Failed to download image via getThumbURL: {e}")

    # Five-channel: separate thumbs for RGB + NDVI + NDWI (PNG cannot encode 5 bands).
    try:
        if source == "sentinel2":
            rgb_img = image.select(['B4', 'B3', 'B2'])
        else:
            rgb_img = image.select(['SR_B4', 'SR_B3', 'SR_B2'])

        rgb = _ee_rgb_thumb_to_numpy(rgb_img, region, dimensions, rgb_min, rgb_max)
        h, w = rgb.shape[:2]

        ndvi = _ee_index_thumb_to_numpy(image, region, dimensions, 'NDVI')
        ndwi = _ee_index_thumb_to_numpy(image, region, dimensions, 'NDWI')

        if ndvi.shape != (h, w):
            ndvi = _resize_to_match(ndvi, h, w)
        if ndwi.shape != (h, w):
            ndwi = _resize_to_match(ndwi, h, w)

        stacked = np.stack([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], ndvi, ndwi],
                           axis=-1).astype(np.float32)

        if source == "sentinel2":
            band_label = "['B4', 'B3', 'B2', 'NDVI', 'NDWI']"
        else:
            band_label = "['SR_B4', 'SR_B3', 'SR_B2', 'NDVI', 'NDWI']"

        print(f"[GEE] output shape: {stacked.shape} | bands: {band_label} | source={source}")
        print(
            f"[GEE] Extracted multi-band stack | RGB min/max: {rgb.min():.4f} / {rgb.max():.4f} | "
            f"NDVI min/max: {ndvi.min():.4f} / {ndvi.max():.4f} | "
            f"NDWI min/max: {ndwi.min():.4f} / {ndwi.max():.4f}"
        )
        return stacked

    except Exception as e:
        raise RuntimeError(f"Failed to download multi-band image via getThumbURL: {e}")


# ─────────────────────────── Main Fetch Function ─────────────────────

def fetch_satellite_image(bbox: Dict, start_date: str, end_date: str,
                          use_cache: bool = True,
                          scale: int = DEFAULT_SCALE,
                          project_id: Optional[str] = None,
                          use_indices: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    Fetch satellite imagery with caching and fallback.

    Tries Sentinel-2 first, falls back to Landsat-8.

    Args:
        bbox: Bounding box dict
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        use_cache: Whether to use cached data
        scale: Spatial resolution in meters
        project_id: GEE Cloud Project ID
        use_indices: If True, return 5-channel array (RGB + NDVI + NDWI). If False,
            return 3-channel RGB only (default; backward compatible).

    Returns:
        Tuple of (image_array, metadata_dict)
    """
    # Check cache first
    if use_cache:
        key = _cache_key(bbox, start_date, end_date, use_indices)
        cached = _load_from_cache(key)
        if cached is not None:
            return cached

    # Try Sentinel-2 first
    try:
        print(f"[GEE] Fetching Sentinel-2 data... (use_indices={use_indices})")
        image, meta = fetch_sentinel2(
            bbox, start_date, end_date, scale, project_id, use_indices=use_indices
        )
    except (ValueError, Exception) as e:
        print(f"[GEE] Sentinel-2 failed: {e}")
        print(f"[GEE] Falling back to Landsat-8...")
        try:
            image, meta = fetch_landsat8(
                bbox, start_date, end_date, project_id=project_id, use_indices=use_indices
            )
        except Exception as e2:
            raise RuntimeError(
                f"Failed to fetch satellite data from both Sentinel-2 and Landsat-8:\n"
                f"  Sentinel-2: {e}\n"
                f"  Landsat-8: {e2}"
            )

    # Validate image
    if image is None or image.size == 0:
        raise ValueError("Received empty image from Earth Engine")

    # Save to cache
    if use_cache:
        key = _cache_key(bbox, start_date, end_date, use_indices)
        _save_to_cache(key, image, meta)

    return image, meta


# ─────────────────────────── Demo Data Generator ─────────────────────

def generate_demo_data(bbox: Dict, image_size: int = 512,
                       seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
    """
    Generate synthetic satellite-like imagery for demonstration/testing.

    Creates a realistic-looking multi-class image that VARIES BY LOCATION
    so different coordinates produce different terrain compositions.

    Args:
        bbox: Bounding box with min_lat, min_lon, max_lat, max_lon
        image_size: Size of generated image (square)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (image_array, metadata)
    """
    if seed is not None:
        np.random.seed(seed)

    image = np.zeros((image_size, image_size, 3), dtype=np.float32)

    # ── Derive terrain profile from coordinates ──
    center_lat = (bbox.get("min_lat", 0) + bbox.get("max_lat", 0)) / 2
    center_lon = (bbox.get("min_lon", 0) + bbox.get("max_lon", 0)) / 2
    abs_lat = abs(center_lat)

    # Terrain weights based on latitude (rough climate zones)
    if abs_lat < 15:
        # Tropical: dense forest, some water
        forest_weight = 0.45
        vegetation_weight = 0.25
        urban_weight = 0.10
        water_weight = 0.10
        barren_weight = 0.10
        base_color = (0.08, 0.30, 0.06)  # Deep green
    elif abs_lat < 30:
        # Subtropical / arid belt: barren, some agriculture
        forest_weight = 0.10
        vegetation_weight = 0.15
        urban_weight = 0.15
        water_weight = 0.05
        barren_weight = 0.55
        base_color = (0.55, 0.45, 0.30)  # Sandy
    elif abs_lat < 50:
        # Temperate: mixed, moderate urban, agriculture
        forest_weight = 0.20
        vegetation_weight = 0.30
        urban_weight = 0.25
        water_weight = 0.10
        barren_weight = 0.15
        base_color = (0.20, 0.35, 0.12)  # Green-brown
    else:
        # High latitude: tundra, sparse vegetation
        forest_weight = 0.10
        vegetation_weight = 0.15
        urban_weight = 0.05
        water_weight = 0.20
        barren_weight = 0.50
        base_color = (0.40, 0.42, 0.38)  # Gray-green

    # Coastal modifier: increase water near coasts (based on longitude bands)
    lon_mod = abs(center_lon) % 40
    if lon_mod < 8 or lon_mod > 32:
        water_weight = min(water_weight + 0.20, 0.50)
        barren_weight = max(barren_weight - 0.15, 0.02)

    def _make_blob(cx, cy, size_range, color, intensity=0.8):
        """Add a blob of color to the image."""
        h, w = image.shape[:2]
        Y, X = np.ogrid[:h, :w]
        radius = np.random.randint(size_range[0], size_range[1])
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        mask = dist < radius
        fade = np.clip(1 - dist / radius, 0, 1)[mask]
        for c in range(3):
            image[mask, c] = np.clip(
                image[mask, c] * (1 - fade * intensity) + color[c] * fade * intensity,
                0, 1
            )

    # ── Base terrain color (varies by climate zone) ──
    image[:, :, 0] = base_color[0] + np.random.rand(image_size, image_size) * 0.08
    image[:, :, 1] = base_color[1] + np.random.rand(image_size, image_size) * 0.10
    image[:, :, 2] = base_color[2] + np.random.rand(image_size, image_size) * 0.06

    # ── Add terrain features proportional to weights ──
    n_forest = max(1, int(forest_weight * 20))
    for _ in range(n_forest):
        cx, cy = np.random.randint(40, image_size - 40, 2)
        _make_blob(cx, cy, (25, 90), (0.02, 0.28, 0.02), 0.75)

    n_vegetation = max(1, int(vegetation_weight * 15))
    for _ in range(n_vegetation):
        cx, cy = np.random.randint(30, image_size - 30, 2)
        _make_blob(cx, cy, (20, 70), (0.35, 0.60, 0.15), 0.6)

    n_urban = max(1, int(urban_weight * 12))
    for _ in range(n_urban):
        cx, cy = np.random.randint(60, image_size - 60, 2)
        _make_blob(cx, cy, (15, 55), (0.60, 0.50, 0.48), 0.85)

    n_water = max(1, int(water_weight * 10))
    for _ in range(n_water):
        cx, cy = np.random.randint(40, image_size - 40, 2)
        _make_blob(cx, cy, (30, 100), (0.05, 0.15, 0.55), 0.9)

    n_barren = max(1, int(barren_weight * 10))
    for _ in range(n_barren):
        cx, cy = np.random.randint(40, image_size - 40, 2)
        _make_blob(cx, cy, (25, 80), (0.65, 0.55, 0.35), 0.65)

    # Slight noise for realism
    noise = np.random.randn(image_size, image_size, 3) * 0.02
    image = np.clip(image + noise, 0, 1)

    metadata = {
        "source": "synthetic_demo",
        "bbox": bbox,
        "image_size": image_size,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "terrain_profile": {
            "forest": forest_weight,
            "vegetation": vegetation_weight,
            "urban": urban_weight,
            "water": water_weight,
            "barren": barren_weight,
        },
        "timestamp": datetime.now().isoformat(),
    }

    return image, metadata


# ─────────────────────────── Demo Classification Generator ────────────

DEFAULT_CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

CLASS_COLORS_RGB = {
    "AnnualCrop":           (0.85, 0.65, 0.13),
    "Forest":               (0.0,  0.39, 0.0),
    "HerbaceousVegetation": (0.56, 0.93, 0.56),
    "Highway":              (0.50, 0.50, 0.50),
    "Industrial":           (0.86, 0.08, 0.24),
    "Pasture":              (0.60, 0.80, 0.20),
    "PermanentCrop":        (0.72, 0.53, 0.04),
    "Residential":          (1.0,  0.27, 0.0),
    "River":                (0.25, 0.41, 0.88),
    "SeaLake":              (0.0,  0.0,  0.80),
}


def generate_demo_classification(bbox: Dict, year: int,
                                  image_size: int = 512,
                                  seed: Optional[int] = None) -> Dict:
    """
    Generate complete classification results for demo mode.

    Instead of running synthetic images through the EfficientNet model
    (which can't classify synthetic blobs), this directly generates
    location-specific class maps based on lat/lon climate profiles.

    Year-over-year changes simulate urbanization trends.

    Args:
        bbox: Bounding box dict
        year: Year for temporal simulation
        image_size: Size of the classification map
        seed: Random seed

    Returns:
        Dict with class_map, distribution, grouped_distribution,
        class_names, confidence_mean, rgb_map, etc.
    """
    if seed is not None:
        np.random.seed(seed)

    center_lat = (bbox.get("min_lat", 0) + bbox.get("max_lat", 0)) / 2
    center_lon = (bbox.get("min_lon", 0) + bbox.get("max_lon", 0)) / 2
    abs_lat = abs(center_lat)

    # ── Location-based class probabilities ──
    # Index order: AnnualCrop, Forest, HerbVeg, Highway, Industrial,
    #              Pasture, PermanentCrop, Residential, River, SeaLake
    if abs_lat < 15:
        # Tropical → dense forest, vegetation
        probs = [0.05, 0.35, 0.20, 0.02, 0.02, 0.10, 0.08, 0.05, 0.08, 0.05]
    elif abs_lat < 25:
        # Subtropical → agriculture, some urban
        probs = [0.20, 0.10, 0.10, 0.05, 0.08, 0.15, 0.12, 0.12, 0.04, 0.04]
    elif abs_lat < 35:
        # Warm temperate → mixed urban/agriculture (Delhi, Lucknow etc.)
        probs = [0.15, 0.08, 0.12, 0.08, 0.10, 0.10, 0.10, 0.18, 0.05, 0.04]
    elif abs_lat < 50:
        # Temperate → balanced
        probs = [0.12, 0.20, 0.15, 0.06, 0.08, 0.12, 0.08, 0.10, 0.05, 0.04]
    else:
        # High latitude → sparse, water
        probs = [0.05, 0.15, 0.08, 0.03, 0.02, 0.10, 0.02, 0.05, 0.15, 0.35]

    # Coastal modifier → more water
    lon_mod = abs(center_lon) % 60
    if lon_mod < 10 or lon_mod > 50:
        probs[8] += 0.06  # River
        probs[9] += 0.08  # SeaLake
        probs[1] -= 0.07  # Less forest
        probs[0] -= 0.07  # Less crop

    # Year-based temporal change → gradual urbanization
    base_year = 2016
    urban_shift = (year - base_year) * 0.005  # 0.5% per year shift
    probs[7] += urban_shift       # Residential increases
    probs[4] += urban_shift * 0.5  # Industrial increases
    probs[1] -= urban_shift * 0.8  # Forest decreases
    probs[5] -= urban_shift * 0.7  # Pasture decreases

    # Normalize probabilities
    probs = np.array(probs, dtype=np.float64)
    probs = np.clip(probs, 0.01, 1.0)
    probs /= probs.sum()

    # ── Generate spatially coherent class map ──
    # Use Gaussian-blurred random noise per class to create spatial clusters
    map_size = image_size
    class_scores = np.zeros((map_size, map_size, len(DEFAULT_CLASS_NAMES)), dtype=np.float32)

    for i, p in enumerate(probs):
        # Random noise weighted by probability
        noise = np.random.randn(map_size, map_size).astype(np.float32) * p

        # Simple spatial smoothing via box filter (creates spatial clusters)
        # Using cumulative sum for efficient box filtering (no scipy needed)
        kernel_size = np.random.randint(20, 60)
        pad = kernel_size // 2
        padded = np.pad(noise, pad, mode='wrap')
        cumsum = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        smoothed = (
            cumsum[kernel_size:, kernel_size:]
            - cumsum[:-kernel_size, kernel_size:]
            - cumsum[kernel_size:, :-kernel_size]
            + cumsum[:-kernel_size, :-kernel_size]
        ) / (kernel_size * kernel_size)
        # Trim to original size
        smoothed = smoothed[:map_size, :map_size]
        class_scores[:, :, i] = smoothed + p * 2  # Bias by probability

    # Argmax to get class map
    class_map = np.argmax(class_scores, axis=2).astype(np.int32)

    # ── Compute distribution ──
    total_pixels = class_map.size
    distribution = {}
    for idx, name in enumerate(DEFAULT_CLASS_NAMES):
        count = np.sum(class_map == idx)
        distribution[name] = round((count / total_pixels) * 100, 2)

    # ── Grouped distribution ──
    grouped = {
        "Urban": sum(distribution.get(c, 0) for c in ["Highway", "Industrial", "Residential"]),
        "Forest": distribution.get("Forest", 0),
        "Vegetation": sum(distribution.get(c, 0) for c in
                          ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"]),
        "Water": sum(distribution.get(c, 0) for c in ["River", "SeaLake"]),
    }

    # ── RGB map ──
    h, w = class_map.shape
    rgb_map = np.zeros((h, w, 3), dtype=np.float32)
    for idx, name in enumerate(DEFAULT_CLASS_NAMES):
        mask = class_map == idx
        color = CLASS_COLORS_RGB.get(name, (0.5, 0.5, 0.5))
        rgb_map[mask] = color

    # Simulated confidence
    confidence = 0.75 + np.random.rand() * 0.15

    return {
        "class_map": class_map,
        "rgb_map": rgb_map,
        "distribution": distribution,
        "grouped_distribution": grouped,
        "class_names": DEFAULT_CLASS_NAMES,
        "confidence_mean": confidence,
        "confidence_min": confidence - 0.1,
        "predictions": class_map.flatten(),
        "confidences": np.full(class_map.size, confidence, dtype=np.float32),
    }

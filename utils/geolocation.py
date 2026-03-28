"""
utils/geolocation.py — Location Handling & Bounding Box Utilities
==================================================================
Handles geocoding location names to coordinates and computing
geographic bounding boxes for satellite image retrieval.
"""

import math
from typing import Tuple, Optional, Dict, Any

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable, GeocoderServiceError
from geopy.extra.rate_limiter import RateLimiter


# ─────────────────────────── Constants ───────────────────────────────

# Earth radius in kilometers
EARTH_RADIUS_KM = 6371.0

# Default region size in km (half-width of bounding box)
DEFAULT_REGION_SIZE_KM = 10.0


# ─────────────────────────── Geocoding ───────────────────────────────

def get_coordinates(location_name: str, timeout: int = 10) -> Tuple[float, float]:
    """
    Convert a location name (e.g., 'Delhi', 'Mumbai') to lat/lon coordinates.

    Args:
        location_name: Human-readable location name
        timeout: Geocoding request timeout in seconds

    Returns:
        Tuple of (latitude, longitude)

    Raises:
        ValueError: If location cannot be found
        ConnectionError: If geocoding service is unavailable
    """
    try:
        geolocator = Nominatim(user_agent="env_monitoring_v2", timeout=timeout)

        geocode = RateLimiter(
            geolocator.geocode,
            min_delay_seconds=1,
            max_retries=2,
            error_wait_seconds=2,
        )
        location = geocode(location_name)

        if location is None:
            raise ValueError(
                f"Could not find coordinates for '{location_name}'. "
                f"Try a more specific name (e.g., 'Delhi, India')"
            )

        lat, lon = location.latitude, location.longitude
        print(f"[GEO] '{location_name}' → ({lat:.6f}, {lon:.6f})")
        return lat, lon

    except ValueError:
        raise

    except GeocoderTimedOut:
        raise ConnectionError(
            f"Geocoding timed out for '{location_name}'. "
            f"Check your internet connection and try again."
        )
    except GeocoderUnavailable:
        raise ConnectionError(
            "Geocoding service is unavailable. Check your internet connection."
        )
    except GeocoderServiceError:
        raise ConnectionError(
            "Geocoding service rate-limited. Please wait a few seconds and try again."
        )


def validate_coordinates(lat: float, lon: float) -> bool:
    """
    Validate that coordinates are within valid geographic ranges.

    Args:
        lat: Latitude (-90 to 90)
        lon: Longitude (-180 to 180)

    Returns:
        True if valid

    Raises:
        ValueError: If coordinates are out of range
    """
    if not (-90 <= lat <= 90):
        raise ValueError(f"Latitude {lat} is out of range [-90, 90]")
    if not (-180 <= lon <= 180):
        raise ValueError(f"Longitude {lon} is out of range [-180, 180]")
    return True


# ─────────────────────────── Bounding Box ────────────────────────────

def get_bounding_box(lat: float, lon: float,
                     size_km: float = DEFAULT_REGION_SIZE_KM) -> Dict[str, float]:
    """
    Compute a geographic bounding box around a center point.

    Uses the Haversine formula approximation to convert km to degrees.

    Args:
        lat: Center latitude
        lon: Center longitude
        size_km: Half-width of the bounding box in km
                 (total width = 2 * size_km)

    Returns:
        Dict with keys: 'min_lat', 'max_lat', 'min_lon', 'max_lon',
                        'center_lat', 'center_lon', 'size_km'
    """
    validate_coordinates(lat, lon)

    if size_km <= 0:
        raise ValueError(f"Region size must be positive, got {size_km}")

    # Convert km offset to degree offset
    lat_offset = size_km / EARTH_RADIUS_KM * (180 / math.pi)
    lon_offset = size_km / (EARTH_RADIUS_KM * math.cos(math.radians(lat))) * (180 / math.pi)

    bbox = {
        "min_lat": lat - lat_offset,
        "max_lat": lat + lat_offset,
        "min_lon": lon - lon_offset,
        "max_lon": lon + lon_offset,
        "center_lat": lat,
        "center_lon": lon,
        "size_km": size_km,
    }

    print(f"[GEO] Bounding box: ({bbox['min_lat']:.4f}, {bbox['min_lon']:.4f}) → "
          f"({bbox['max_lat']:.4f}, {bbox['max_lon']:.4f}) [{size_km*2}×{size_km*2} km]")

    return bbox


def get_location_info(location_input: str,
                      lat: Optional[float] = None,
                      lon: Optional[float] = None,
                      size_km: float = DEFAULT_REGION_SIZE_KM) -> Dict[str, Any]:
    """
    Unified location resolver — accepts either name or coordinates.

    Args:
        location_input: Location name (used if lat/lon not provided)
        lat: Optional latitude (overrides location_input)
        lon: Optional longitude (overrides location_input)
        size_km: Region size in km

    Returns:
        Dict with location name, coordinates, and bounding box
    """
    # Determine coordinates
    if lat is not None and lon is not None:
        validate_coordinates(lat, lon)
        name = location_input or f"({lat:.4f}, {lon:.4f})"
    elif location_input:
        lat, lon = get_coordinates(location_input)
        name = location_input
    else:
        raise ValueError("Provide either a location name or lat/lon coordinates")

    # Compute bounding box
    bbox = get_bounding_box(lat, lon, size_km)

    return {
        "name": name,
        "latitude": lat,
        "longitude": lon,
        "bbox": bbox,
        "size_km": size_km,
    }


# ─────────────────────────── Utilities ───────────────────────────────

def bbox_to_ee_geometry(bbox: Dict[str, float]):
    """
    Convert bounding box dict to Earth Engine geometry.
    Import is deferred to avoid requiring ee when not needed.
    """
    import ee
    return ee.Geometry.Rectangle([
        bbox["min_lon"], bbox["min_lat"],
        bbox["max_lon"], bbox["max_lat"]
    ])


def bbox_area_sqkm(bbox: Dict[str, float]) -> float:
    """Approximate area of the bounding box in square kilometers."""
    lat_diff = bbox["max_lat"] - bbox["min_lat"]
    lon_diff = bbox["max_lon"] - bbox["min_lon"]
    avg_lat = (bbox["min_lat"] + bbox["max_lat"]) / 2

    # Approximate conversion
    lat_km = lat_diff * (EARTH_RADIUS_KM * math.pi / 180)
    lon_km = lon_diff * (EARTH_RADIUS_KM * math.cos(math.radians(avg_lat)) * math.pi / 180)

    return lat_km * lon_km

import math


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate Haversine distance in kilometers between two GPS coordinates."""
    r = 6371.0  # Earth's radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * r * math.asin(math.sqrt(a))


def _parse_finite_float(raw, field_name):
    if isinstance(raw, bool):
        return None, f"{field_name} must be a valid finite number"
    try:
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return None, f"{field_name} must be a valid finite number"
        value = float(raw)
    except (ValueError, TypeError):
        return None, f"{field_name} must be a valid finite number"
    if not math.isfinite(value):
        return None, f"{field_name} must be a finite number"
    return value, None


def _looks_like_number(text):
    try:
        float(text)
        return True
    except (ValueError, TypeError):
        return False


def validate_coordinates(lat_raw, lng_raw, required=True):
    """Validate a (latitude, longitude) pair.

    Returns (lat, lng, error_message). When required=False and both values are
    missing or blank, returns (None, None, None).
    """
    lat_missing = lat_raw is None or (isinstance(lat_raw, str) and lat_raw.strip() == "")
    lng_missing = lng_raw is None or (isinstance(lng_raw, str) and lng_raw.strip() == "")

    if lat_missing and lng_missing:
        if required:
            return None, None, "Valid latitude and longitude are required"
        return None, None, None

    if lat_missing != lng_missing:
        return None, None, "Both latitude and longitude must be provided together"

    lat, lat_err = _parse_finite_float(lat_raw, "Latitude")
    if lat_err:
        return None, None, lat_err

    lng, lng_err = _parse_finite_float(lng_raw, "Longitude")
    if lng_err:
        return None, None, lng_err

    if not (-90.0 <= lat <= 90.0):
        return None, None, "Latitude must be between -90 and 90"
    if not (-180.0 <= lng <= 180.0):
        return None, None, "Longitude must be between -180 and 180"

    return lat, lng, None


def parse_location_coordinates(location_str):
    """Extract and validate coordinates from a location string if it looks like one.

    Returns (lat, lng, error_message):
      - (None, None, None): empty or plain wording address (not coordinates).
      - (lat, lng, None): valid coordinate pair.
      - (None, None, message): invalid or incomplete coordinate pair.
    """
    if not isinstance(location_str, str):
        return None, None, None
    stripped = location_str.strip()
    if not stripped:
        return None, None, None

    parts = [p.strip() for p in stripped.split(",")]
    if len(parts) == 1:
        if _looks_like_number(parts[0]):
            return None, None, "Both latitude and longitude must be provided together"
        return None, None, None

    if len(parts) != 2:
        return None, None, None

    p0, p1 = parts
    if not _looks_like_number(p0) and not _looks_like_number(p1):
        return None, None, None

    return validate_coordinates(p0, p1, required=True)

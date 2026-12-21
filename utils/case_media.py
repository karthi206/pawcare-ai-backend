import os
from urllib.parse import urlparse

AUTH_CASE_PREFIX = "cld_auth:"
CASE_IMAGE_URL_TTL_SECONDS = 300  # 5 minutes


def is_authenticated_case_ref(value):
    return isinstance(value, str) and value.startswith(AUTH_CASE_PREFIX)


def format_authenticated_case_ref(public_id, fmt=""):
    clean_id = (public_id or "").strip()
    clean_fmt = (fmt or "").strip().lstrip(".").lower()
    if not clean_id:
        raise ValueError("public_id is required")
    return f"{AUTH_CASE_PREFIX}{clean_fmt}:{clean_id}"


def parse_authenticated_case_ref(value):
    if not is_authenticated_case_ref(value):
        return None
    rest = value[len(AUTH_CASE_PREFIX):]
    if ":" not in rest:
        return None
    fmt, public_id = rest.split(":", 1)
    public_id = public_id.strip()
    if not public_id:
        return None
    return public_id, fmt.strip().lower()


def is_safe_legacy_cloudinary_url(value):
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return (
        parsed.scheme == "https"
        and parsed.hostname == "res.cloudinary.com"
        and not parsed.username
    )


def extract_legacy_cloudinary_public_id(url, expected_cloud_name=None):
    """Extract (public_id, format) from a legacy public Cloudinary image URL.

    Returns None for non-Cloudinary URLs, mismatched cloud names, or URLs that
    are not plain public 'image/upload' delivery URLs.
    """
    if not is_safe_legacy_cloudinary_url(url):
        return None
    parsed = urlparse(url)
    segments = [s for s in parsed.path.split("/") if s]
    if len(segments) < 4:
        return None
    cloud_name, resource_type, delivery_type = segments[0], segments[1], segments[2]
    if expected_cloud_name and cloud_name != expected_cloud_name:
        return None
    if resource_type != "image" or delivery_type != "upload":
        return None

    tail = segments[3:]
    # Strip optional version segment (e.g. v1700000000)
    if tail and tail[0].startswith("v") and tail[0][1:].isdigit():
        tail = tail[1:]
    if not tail:
        return None

    joined = "/".join(tail)
    public_id, ext = os.path.splitext(joined)
    if not public_id:
        return None
    return public_id, ext.lstrip(".").lower()

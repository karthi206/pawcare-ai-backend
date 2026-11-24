import hashlib
from PIL import Image, ImageOps

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
ALLOWED_IMAGE_MIME_TYPES = {'image/png', 'image/jpeg', 'image/webp'}
MIN_IMAGE_DIMENSION = 64      # px
MAX_IMAGE_DIMENSION = 6000    # px


def allowed_extension(filename):
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def validate_image_file(file_storage):
    if not file_storage or not file_storage.filename:
        return False, "No file provided"

    if not allowed_extension(file_storage.filename):
        return False, "Unsupported file type. Allowed: PNG, JPG, JPEG, WEBP"

    if file_storage.mimetype and file_storage.mimetype not in ALLOWED_IMAGE_MIME_TYPES:
        return False, "Unsupported file type"

    try:
        file_storage.stream.seek(0)
        img = Image.open(file_storage.stream)
        img.verify()

        file_storage.stream.seek(0)
        img = Image.open(file_storage.stream)
        width, height = img.size
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            return False, f"Image too small (minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px)"
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            return False, f"Image too large (maximum {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}px)"

        file_storage.stream.seek(0)
    except Exception:
        return False, "File is not a valid image"

    return True, None


def strip_metadata_and_save(file_storage, destination_path):
    """
    Reads an uploaded image from file_storage, normalizes orientation
    according to EXIF orientation tag, strips all EXIF, GPS, and other metadata,
    saves the sanitized image to destination_path, and returns the SHA-256
    hash of the sanitized file bytes.
    """
    file_storage.stream.seek(0)
    with Image.open(file_storage.stream) as img:
        # Transpose image based on EXIF Orientation tag so pixels are physically oriented correctly
        transposed = ImageOps.exif_transpose(img)
        if transposed is None:
            transposed = img

        fmt = img.format or 'JPEG'
        fmt_upper = fmt.upper()
        if fmt_upper in ('JPG', 'JPEG'):
            save_format = 'JPEG'
            if transposed.mode not in ('RGB', 'L'):
                transposed = transposed.convert('RGB')
            # Save without passing exif, dropping all EXIF & GPS metadata
            transposed.save(destination_path, format=save_format, quality=95)
        elif fmt_upper == 'PNG':
            transposed.save(destination_path, format='PNG')
        elif fmt_upper == 'WEBP':
            transposed.save(destination_path, format='WEBP', quality=95)
        else:
            save_format = 'JPEG'
            if transposed.mode not in ('RGB', 'L'):
                transposed = transposed.convert('RGB')
            transposed.save(destination_path, format=save_format, quality=95)

    # Compute SHA-256 hash on the sanitized, stripped image file
    with open(destination_path, 'rb') as f:
        stripped_bytes = f.read()
    image_hash = hashlib.sha256(stripped_bytes).hexdigest()
    return image_hash

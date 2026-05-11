from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps
from werkzeug.utils import secure_filename


def allowed_image(filename, allowed_extensions):
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix in allowed_extensions


def save_validated_image(upload, config):
    if not allowed_image(upload.filename, config["ALLOWED_IMAGE_EXTENSIONS"]):
        raise ValueError("Unsupported image type.")
    upload_dir = Path(config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(upload.filename) or "upload"
    destination = upload_dir / f"{uuid4().hex}_{safe_name}"
    upload.save(destination)
    try:
        with Image.open(destination) as image:
            image.verify()
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise ValueError("Uploaded file is not a valid image.") from exc
    return destination


def compress_image(path, max_size=(1280, 1280), quality=84):
    try:
        image = Image.open(path)
        image = ImageOps.exif_transpose(image)
        image.thumbnail(max_size)
        image.save(path, optimize=True, quality=quality)
    except Exception:
        return

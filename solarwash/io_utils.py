"""In-memory image and ZIP archive loading, validation, hashing, and preprocessing."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from solarwash.schemas import LoadedImage

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_BATCH_IMAGES: int = 30
MAX_IMAGE_BYTES: int = 10 * 1024 * 1024
THUMBNAIL_MAX_PX: int = 480
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def is_valid_image_name(name: str) -> bool:
    """Return True if filename is a supported image and not a macOS/hidden entry."""
    if not name:
        return False
    posix_path = PurePosixPath(name.replace("\\", "/"))
    parts = posix_path.parts
    if not parts:
        return False
    if any(part == "__MACOSX" or part.startswith(".") for part in parts):
        return False
    return posix_path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


def make_thumbnail_bytes(
    img: Image.Image, max_px: int = THUMBNAIL_MAX_PX, quality: int = 82
) -> bytes:
    """Create JPEG thumbnail bytes in memory without mutating the source image."""
    thumb = img.copy()
    thumb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    if thumb.mode != "RGB":
        thumb = thumb.convert("RGB")
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def decode_and_normalize_image(
    raw_bytes: bytes,
    filename: str,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, bytes]:
    """Validate raw image bytes, apply EXIF orientation, convert to RGB, and build thumbnail."""
    if not raw_bytes:
        raise ValueError(f"{filename}: empty file.")
    if len(raw_bytes) > max_bytes:
        size_mb = len(raw_bytes) / (1024 * 1024)
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"{filename}: exceeds {limit_mb:.1f} MB limit ({size_mb:.1f} MB).")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb_img = oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"{filename}: unreadable or corrupt image ({exc}).") from exc

    thumb_bytes = make_thumbnail_bytes(rgb_img)
    return rgb_img, thumb_bytes


def _extract_zip_entries(
    zip_bytes: bytes,
    zip_name: str,
    max_bytes: int,
    remaining_slots: int,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Safely extract image payloads from an in-memory ZIP archive."""
    extracted: list[tuple[str, bytes]] = []
    warnings: list[str] = []

    if len(zip_bytes) > max_bytes * 6:
        warnings.append(
            f"{zip_name}: ZIP archive exceeds safe in-memory size limit and was skipped."
        )
        return extracted, warnings

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not is_valid_image_name(info.filename):
                    continue
                if len(extracted) >= remaining_slots:
                    warnings.append(
                        f"{zip_name}: batch limit reached; remaining archive images were skipped."
                    )
                    break
                if info.file_size > max_bytes:
                    warnings.append(
                        f"{info.filename}: uncompressed size exceeds "
                        f"{max_bytes / (1024 * 1024):.1f} MB limit."
                    )
                    continue
                with zf.open(info, mode="r") as member:
                    payload = member.read(max_bytes + 1)
                if len(payload) > max_bytes:
                    warnings.append(
                        f"{info.filename}: decompressed size exceeds "
                        f"{max_bytes / (1024 * 1024):.1f} MB limit."
                    )
                    continue
                extracted.append((Path(info.filename).name, payload))
    except zipfile.BadZipFile:
        warnings.append(f"{zip_name}: invalid or corrupt ZIP archive.")

    return extracted, warnings


def load_uploads(
    items: Sequence[tuple[str, bytes]],
    max_images: int = MAX_BATCH_IMAGES,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[list[LoadedImage], list[str]]:
    """Load uploaded images and ZIP archives into normalized in-memory LoadedImage objects."""
    loaded: list[LoadedImage] = []
    warnings: list[str] = []
    candidate_images: list[tuple[str, bytes]] = []

    for name, raw_bytes in items:
        if len(candidate_images) >= max_images:
            warnings.append(
                f"Batch capped at {max_images} images; additional files were ignored."
            )
            break

        ext = Path(name).suffix.lower()
        if ext == ".zip":
            remaining = max_images - len(candidate_images)
            zip_imgs, zip_warns = _extract_zip_entries(raw_bytes, name, max_bytes, remaining)
            warnings.extend(zip_warns)
            candidate_images.extend(zip_imgs)
            continue

        if not is_valid_image_name(name):
            warnings.append(
                f"{name}: unsupported file type (expected jpg, jpeg, png, webp, or zip)."
            )
            continue

        candidate_images.append((Path(name).name, raw_bytes))

    for idx, (filename, raw_bytes) in enumerate(candidate_images[:max_images], start=1):
        try:
            rgb_img, thumb_bytes = decode_and_normalize_image(
                raw_bytes, filename=filename, max_bytes=max_bytes
            )
        except ValueError as exc:
            warnings.append(str(exc))
            continue

        loaded.append(
            LoadedImage(
                panel_id=f"Panel-{idx:02d} ({filename})",
                filename=filename,
                image=rgb_img,
                width=rgb_img.width,
                height=rgb_img.height,
                raw_bytes=raw_bytes,
                thumbnail_bytes=thumb_bytes,
            )
        )

    if len(candidate_images) > max_images:
        warnings.append(f"Batch capped at {max_images} images; extra images were ignored.")

    return loaded, warnings


def compute_batch_hash(images: Sequence[LoadedImage]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a batch of loaded images."""
    hasher = hashlib.sha256()
    for item in images:
        file_digest = hashlib.sha256(item.raw_bytes).hexdigest()
        hasher.update(f"{item.filename}:{file_digest};".encode("utf-8"))
    return hasher.hexdigest()


def preprocess_image(
    img: Image.Image,
    input_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Resize RGB image to (1, 3, input_size, input_size) float32 normalized tensor."""
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean_arr) / std_arr
    chw = np.transpose(norm, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def preprocess_batch(
    imgs: Sequence[Image.Image],
    input_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Preprocess a sequence of PIL images into a contiguous (N, 3, H, W) float32 batch."""
    if not imgs:
        return np.empty((0, 3, input_size, input_size), dtype=np.float32)
    tensors = [preprocess_image(img, input_size=input_size, mean=mean, std=std)[0] for img in imgs]
    return np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)

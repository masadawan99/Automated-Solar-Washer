"""Unit tests for solarwash.io_utils."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from PIL import Image

from solarwash.io_utils import (
    MAX_BATCH_IMAGES,
    compute_batch_hash,
    is_valid_image_name,
    load_uploads,
    preprocess_batch,
    preprocess_image,
)


def _make_image_bytes(
    fmt: str = "JPEG",
    color: tuple[int, int, int] = (20, 60, 140),
    size: tuple[int, int] = (64, 48),
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_is_valid_image_name_filters_hidden_and_macosx() -> None:
    assert is_valid_image_name("panel1.jpg")
    assert is_valid_image_name("nested/folder/panel2.WEBP")
    assert not is_valid_image_name("__MACOSX/panel1.jpg")
    assert not is_valid_image_name("folder/.hidden.png")
    assert not is_valid_image_name(".DS_Store")
    assert not is_valid_image_name("notes.txt")


def test_load_uploads_handles_valid_corrupt_and_oversized() -> None:
    jpg_bytes = _make_image_bytes("JPEG")
    png_bytes = _make_image_bytes("PNG", color=(180, 140, 90))
    webp_bytes = _make_image_bytes("WEBP", color=(100, 140, 180))
    corrupt_bytes = b"not-an-image"

    loaded, warnings = load_uploads(
        [
            ("clean_a.jpg", jpg_bytes),
            ("dusty_b.png", png_bytes),
            ("panel_c.webp", webp_bytes),
            ("broken.jpg", corrupt_bytes),
            ("readme.txt", b"hello"),
        ],
        max_bytes=15000,
    )
    assert len(loaded) == 3
    assert len(warnings) == 2

    loaded2, warnings2 = load_uploads(
        [("clean_a.jpg", jpg_bytes), ("too_big.jpg", jpg_bytes)],
        max_bytes=len(jpg_bytes) - 1,
    )
    assert len(loaded2) == 0
    assert len(warnings2) == 2


def test_load_uploads_handles_exif_orientation() -> None:
    # EXIF Orientation=6 (90 deg CW rotation -> 80x40 becomes 40x80)
    img = Image.new("RGB", (80, 40), color=(10, 20, 30))
    exif = img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    loaded, warnings = load_uploads([("rotated.jpg", buf.getvalue())])
    assert not warnings
    assert len(loaded) == 1
    assert (loaded[0].width, loaded[0].height) == (40, 80)


def test_load_uploads_extracts_zip_safely_and_enforces_cap() -> None:
    jpg_bytes = _make_image_bytes("JPEG")
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("__MACOSX/._panel1.jpg", jpg_bytes)
        zf.writestr(".hidden/panel2.jpg", jpg_bytes)
        zf.writestr("rooftop/panel_a.jpg", jpg_bytes)
        zf.writestr("rooftop/panel_b.png", _make_image_bytes("PNG"))
        zf.writestr("rooftop/notes.txt", b"skip me")

    loaded, warnings = load_uploads([("batch.zip", zbuf.getvalue())])
    assert not warnings
    assert len(loaded) == 2
    assert loaded[0].panel_id == "Panel-01 (panel_a.jpg)"
    assert loaded[1].panel_id == "Panel-02 (panel_b.png)"

    # Cap enforcement
    many = [(f"p_{i}.jpg", jpg_bytes) for i in range(MAX_BATCH_IMAGES + 5)]
    capped, cap_warns = load_uploads(many)
    assert len(capped) == MAX_BATCH_IMAGES
    assert len(cap_warns) >= 1


def test_compute_batch_hash_and_preprocess() -> None:
    jpg_a = _make_image_bytes("JPEG", color=(10, 20, 30))
    jpg_b = _make_image_bytes("JPEG", color=(200, 180, 120))
    loaded, _ = load_uploads([("a.jpg", jpg_a), ("b.jpg", jpg_b)])

    h1 = compute_batch_hash(loaded)
    h2 = compute_batch_hash(loaded)
    assert h1 == h2 and len(h1) == 64

    tensor = preprocess_image(loaded[0].image)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()

    batch = preprocess_batch([x.image for x in loaded])
    assert batch.shape == (2, 3, 224, 224)
    assert batch.dtype == np.float32

"""Pure Pillow + NumPy handcrafted feature extraction shared with classical ML fallback."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

FEATURE_DIM: int = 272


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB array in [0, 1] with shape (H, W, 3) to CIE LAB (D65)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m.T
    # Normalize by D65 reference white
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    scaled = xyz / xyz_ref
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(scaled), (scaled / (3.0 * delta**2)) + (4.0 / 29.0))
    l_ch = 116.0 * f[..., 1] - 16.0
    a_ch = 500.0 * (f[..., 0] - f[..., 1])
    b_ch = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.float32)


def _normalized_hist(
    channel: np.ndarray, bins: int, value_range: tuple[float, float]
) -> np.ndarray:
    """Compute a probability-normalized 1D histogram for a single channel."""
    hist, _ = np.histogram(channel, bins=bins, range=value_range)
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 0.0 else hist


def extract_handcrafted_features(img: Image.Image) -> np.ndarray:
    """Extract a 272-dim HSV + LAB + chromaticity + HOG feature vector using Pillow and NumPy."""
    rgb_img = img.convert("RGB") if img.mode != "RGB" else img
    resized = rgb_img.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0

    feats: list[np.ndarray] = []

    # 1. RGB channel summary statistics (3 * 5 = 15)
    for c in range(3):
        ch = rgb[..., c]
        feats.append(
            np.array(
                [
                    ch.mean(),
                    ch.std(),
                    np.quantile(ch, 0.10),
                    np.quantile(ch, 0.50),
                    np.quantile(ch, 0.90),
                ],
                dtype=np.float32,
            )
        )

    # 2. HSV histograms (16 bins * 3) + mean/std (6) = 54
    hsv = np.asarray(resized.convert("HSV"), dtype=np.float32) / 255.0
    for c in range(3):
        ch = hsv[..., c]
        feats.append(_normalized_hist(ch, bins=16, value_range=(0.0, 1.0)))
        feats.append(np.array([ch.mean(), ch.std()], dtype=np.float32))

    # 3. CIE LAB histograms (16 bins * 3) + mean/std (6) = 54
    lab = _rgb_to_lab(rgb)
    lab_ranges = ((0.0, 100.0), (-110.0, 110.0), (-110.0, 110.0))
    for c, v_range in enumerate(lab_ranges):
        ch = lab[..., c]
        feats.append(_normalized_hist(ch, bins=16, value_range=v_range))
        feats.append(np.array([ch.mean(), ch.std()], dtype=np.float32))

    # 4. Luminance contrast & dust chromaticity cues = 10
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    q05, q25, q50, q75, q95 = np.quantile(gray, [0.05, 0.25, 0.50, 0.75, 0.95])
    contrast = float((q95 - q05) / (q95 + q05 + 1e-6))
    dust_chroma = (rgb[..., 0] - rgb[..., 2]) / (rgb[..., 0] + rgb[..., 1] + rgb[..., 2] + 1e-6)
    feats.append(
        np.array(
            [
                gray.mean(),
                gray.std(),
                q05,
                q25,
                q50,
                q75,
                q95,
                contrast,
                dust_chroma.mean(),
                dust_chroma.std(),
            ],
            dtype=np.float32,
        )
    )

    # 5. Spatial 4x4 grid HOG (8 bins * 16 cells = 128) + global HOG (8) + grad stats (3) = 139
    gray_64_img = resized.resize((64, 64), Image.Resampling.BILINEAR).convert("L")
    gray_64 = np.asarray(gray_64_img, dtype=np.float32) / 255.0
    gx = np.zeros_like(gray_64)
    gy = np.zeros_like(gray_64)
    gx[:, 1:-1] = gray_64[:, 2:] - gray_64[:, :-2]
    gy[1:-1, :] = gray_64[2:, :] - gray_64[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang / np.pi * 8.0).astype(np.int32), 0, 7)

    cell_hists = np.zeros((4, 4, 8), dtype=np.float32)
    cell_size = 16
    for r in range(4):
        for c in range(4):
            r0, r1 = r * cell_size, (r + 1) * cell_size
            c0, c1 = c * cell_size, (c + 1) * cell_size
            cell_bins = bin_idx[r0:r1, c0:c1].ravel()
            cell_mags = mag[r0:r1, c0:c1].ravel()
            hist = np.bincount(cell_bins, weights=cell_mags, minlength=8).astype(np.float32)
            norm_val = float(np.linalg.norm(hist))
            if norm_val > 1e-6:
                hist /= norm_val
            cell_hists[r, c] = hist
    feats.append(cell_hists.ravel())

    global_hog = np.bincount(bin_idx.ravel(), weights=mag.ravel(), minlength=8).astype(np.float32)
    global_sum = float(global_hog.sum())
    if global_sum > 1e-6:
        global_hog /= global_sum
    feats.append(global_hog)
    feats.append(
        np.array([mag.mean(), mag.std(), np.quantile(mag, 0.90)], dtype=np.float32)
    )

    vec = np.concatenate(feats).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_batch_features(imgs: Sequence[Image.Image]) -> np.ndarray:
    """Extract (N, FEATURE_DIM) float32 feature matrix from a sequence of PIL images."""
    if not imgs:
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    return np.vstack([extract_handcrafted_features(img) for img in imgs]).astype(np.float32)

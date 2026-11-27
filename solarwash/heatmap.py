"""Zero-PyTorch patch-occlusion dust sensitivity heatmap using Pillow and NumPy."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from PIL import Image


class _BatchPredictor(Protocol):
    def predict_proba(self, img: Image.Image) -> float: ...
    def predict_batch(self, imgs: Sequence[Image.Image]) -> list[float]: ...


def _apply_yellow_red_colormap(mask: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] heatmap values to RGB yellow->orange->red palette."""
    m = np.clip(mask, 0.0, 1.0)
    r = np.full_like(m, 255.0)
    g = 230.0 * (1.0 - m) + 30.0 * m
    b = 40.0 * (1.0 - m)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def generate_dust_heatmap(
    img: Image.Image,
    detector: _BatchPredictor,
    grid_size: int = 5,
    base_prob: float | None = None,
    alpha: float = 0.50,
    eval_size: int = 224,
) -> tuple[Image.Image, np.ndarray]:
    """Generate a smooth yellow-to-red dust sensitivity overlay via batched patch occlusion."""
    if grid_size < 2:
        raise ValueError("grid_size must be >= 2")

    rgb_orig = img.convert("RGB") if img.mode != "RGB" else img
    if base_prob is None:
        base_prob = float(detector.predict_proba(rgb_orig))

    work_img = rgb_orig.resize((eval_size, eval_size), Image.Resampling.BILINEAR)
    work_arr = np.asarray(work_img, dtype=np.uint8)
    mean_color = np.round(work_arr.mean(axis=(0, 1))).astype(np.uint8)

    y_edges = np.linspace(0, eval_size, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, eval_size, grid_size + 1, dtype=int)

    occluded_imgs: list[Image.Image] = []
    for gy in range(grid_size):
        y0, y1 = int(y_edges[gy]), int(y_edges[gy + 1])
        for gx in range(grid_size):
            x0, x1 = int(x_edges[gx]), int(x_edges[gx + 1])
            masked = work_arr.copy()
            masked[y0:y1, x0:x1] = mean_color
            occluded_imgs.append(Image.fromarray(masked, mode="RGB"))

    occ_probs = np.asarray(detector.predict_batch(occluded_imgs), dtype=np.float32)
    drops = np.maximum(0.0, float(base_prob) - occ_probs).reshape(grid_size, grid_size)

    max_drop = float(drops.max())
    if max_drop > 1e-6:
        norm_grid = drops / max_drop
    else:
        norm_grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    # Attenuate heatmap on clean panels so low-probability panels do not falsely glow red.
    confidence_scale = float(np.clip(base_prob / 0.50, 0.10, 1.0))
    scaled_grid = np.clip(norm_grid * confidence_scale, 0.0, 1.0)

    mask_img = Image.fromarray((scaled_grid * 255.0).astype(np.uint8), mode="L")
    upsampled = mask_img.resize(rgb_orig.size, Image.Resampling.BICUBIC)
    mask_full = np.asarray(upsampled, dtype=np.float32) / 255.0
    mask_full = np.clip(mask_full, 0.0, 1.0)

    heat_rgb = _apply_yellow_red_colormap(mask_full)
    orig_arr = np.asarray(rgb_orig, dtype=np.float32)
    pixel_alpha = (alpha * mask_full)[..., None]
    blended = np.clip(orig_arr * (1.0 - pixel_alpha) + heat_rgb * pixel_alpha, 0.0, 255.0)
    overlay_img = Image.fromarray(blended.astype(np.uint8), mode="RGB")

    return overlay_img, scaled_grid

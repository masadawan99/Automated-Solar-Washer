"""Unit tests for solarwash.heatmap and solarwash.report."""

from __future__ import annotations

import csv
import io

import numpy as np
from PIL import Image, ImageDraw

from solarwash.decision import DEFAULT_ECONOMICS, evaluate_array
from solarwash.heatmap import generate_dust_heatmap
from solarwash.io_utils import make_thumbnail_bytes
from solarwash.report import build_csv_bytes, build_pdf_bytes
from solarwash.schemas import PanelInference


class _PatchSensitiveMockDetector:
    """Mock detector that scores higher p_dust when brown dust pixels appear in top-left."""

    def __init__(self) -> None:
        self.batch_calls = 0

    def predict_proba(self, img: Image.Image) -> float:
        return self.predict_batch([img])[0]

    def predict_batch(self, imgs: list[Image.Image]) -> list[float]:
        self.batch_calls += 1
        scores = []
        for im in imgs:
            arr = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
            # Brownish dust has R > B
            dust_signal = np.mean(np.maximum(0.0, arr[..., 0] - arr[..., 2]))
            scores.append(float(np.clip(dust_signal * 2.0, 0.0, 1.0)))
        return scores


def test_generate_dust_heatmap_bounds_and_single_batch_call() -> None:
    img = Image.new("RGB", (320, 240), color=(20, 50, 140))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 120, 100], fill=(180, 130, 70))  # simulated brown dust patch

    detector = _PatchSensitiveMockDetector()
    overlay, grid = generate_dust_heatmap(img, detector, grid_size=5)

    assert overlay.size == img.size
    assert overlay.mode == "RGB"
    assert grid.shape == (5, 5)
    assert np.isfinite(grid).all()
    assert float(grid.min()) >= 0.0 and float(grid.max()) <= 1.0
    # 1 call for base_prob + 1 batched call for 25 occluded patches
    assert detector.batch_calls == 2
    assert grid[0, 0] > grid[4, 4]


def test_build_csv_and_pdf_reports() -> None:
    img = Image.new("RGB", (200, 150), color=(40, 80, 160))
    thumb = make_thumbnail_bytes(img)
    inferences = [
        PanelInference(
            panel_id="Panel-01 (rooftop_α.jpg)",
            filename="rooftop_α.jpg",
            width=200,
            height=150,
            p_dust=0.84,
            inference_ms=15.2,
            thumbnail_bytes=thumb,
        ),
        PanelInference(
            panel_id="Panel-02 (rooftop_clean.jpg)",
            filename="rooftop_clean.jpg",
            width=200,
            height=150,
            p_dust=0.12,
            inference_ms=14.8,
            thumbnail_bytes=thumb,
        ),
    ]
    audit = evaluate_array(
        inferences,
        threshold=0.50,
        batch_hash="deadbeef12345678",
        economics_cfg=DEFAULT_ECONOMICS,
    )

    csv_bytes = build_csv_bytes(audit)
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(rows) == 2
    assert list(rows[0].keys()) == [
        "panel_id",
        "filename",
        "p_dust",
        "needs_wash",
        "severity",
        "action",
        "threshold_used",
        "array_verdict",
    ]
    assert rows[0]["needs_wash"] == "True"
    assert rows[1]["needs_wash"] == "False"

    pdf_bytes = build_pdf_bytes(audit, inferences)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500

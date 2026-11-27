"""High-level batch analysis and array evaluation orchestration."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from solarwash.decision import evaluate_array
from solarwash.io_utils import compute_batch_hash
from solarwash.schemas import ArrayAuditResult, LoadedImage, PanelInference


def analyze_batch(
    loaded_images: Sequence[LoadedImage],
    detector: Any,
    batch_hash: str | None = None,
) -> tuple[str, list[PanelInference]]:
    """Run batched model inference once and return (batch_hash, list[PanelInference])."""
    resolved_hash = batch_hash or compute_batch_hash(loaded_images)
    if not loaded_images:
        return resolved_hash, []

    t0 = time.perf_counter()
    probs = detector.predict_batch([item.image for item in loaded_images])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_panel_ms = elapsed_ms / max(1, len(loaded_images))

    inferences = [
        PanelInference(
            panel_id=item.panel_id,
            filename=item.filename,
            width=item.width,
            height=item.height,
            p_dust=float(prob),
            inference_ms=round(per_panel_ms, 2),
            thumbnail_bytes=item.thumbnail_bytes,
        )
        for item, prob in zip(loaded_images, probs, strict=True)
    ]
    return resolved_hash, inferences


__all__ = ["analyze_batch", "evaluate_array", "ArrayAuditResult", "PanelInference"]

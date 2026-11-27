"""Dataclass contracts for SolarWash inspection, inference, and reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass
class LoadedImage:
    """Validated RGB image loaded from an upload, ZIP archive, camera, or demo pack."""

    panel_id: str
    filename: str
    image: Image.Image
    width: int
    height: int
    raw_bytes: bytes
    thumbnail_bytes: bytes


@dataclass
class PanelInference:
    """Model inference result for a single solar panel image."""

    panel_id: str
    filename: str
    width: int
    height: int
    p_dust: float
    inference_ms: float
    thumbnail_bytes: bytes


@dataclass
class PanelDecision:
    """Thresholded cleaning decision and severity tier for a single panel."""

    panel_id: str
    filename: str
    p_dust: float
    needs_wash: bool
    severity: str  # "HEAVY_DUST" | "MODERATE_DUST" | "BORDERLINE" | "CLEAN"
    action: str  # "Wash Panel" | "Inspect / Monitor" | "No Action"


@dataclass
class ArrayAuditResult:
    """Array-level audit summary, per-panel decisions, and optional ROI estimate."""

    batch_hash: str
    total_panels: int
    wash_count: int
    clean_count: int
    dusty_ratio: float
    avg_soiling_prob: float
    threshold_used: float
    array_verdict: str  # "WASH_NOW" | "SPOT_CLEAN" | "WAIT"
    verdict_summary: str
    panel_decisions: list[PanelDecision]
    economics: dict[str, Any] | None

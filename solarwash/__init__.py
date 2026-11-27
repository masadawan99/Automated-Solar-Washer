"""Automated Solar Wash Sensor (SolarWash) pure-Python + ONNX runtime package."""

from solarwash.decision import DEFAULT_ECONOMICS, evaluate_array
from solarwash.features import extract_batch_features, extract_handcrafted_features
from solarwash.heatmap import generate_dust_heatmap
from solarwash.inference import SolarWashDetector
from solarwash.io_utils import load_uploads, preprocess_batch, preprocess_image
from solarwash.pipeline import analyze_batch
from solarwash.report import build_csv_bytes, build_pdf_bytes
from solarwash.schemas import ArrayAuditResult, LoadedImage, PanelDecision, PanelInference

__all__ = [
    "ArrayAuditResult",
    "DEFAULT_ECONOMICS",
    "LoadedImage",
    "PanelDecision",
    "PanelInference",
    "SolarWashDetector",
    "analyze_batch",
    "build_csv_bytes",
    "build_pdf_bytes",
    "evaluate_array",
    "extract_batch_features",
    "extract_handcrafted_features",
    "generate_dust_heatmap",
    "load_uploads",
    "preprocess_batch",
    "preprocess_image",
]

"""Streamlit Cloud-parity verification gate (RAM < 450 MB, zero torch/cv2, latency, PDF/CSV)."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Ensure project root is importable when invoked as `python scripts/smoke_test_cloud_parity.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solarwash.decision import DEFAULT_ECONOMICS, evaluate_array  # noqa: E402
from solarwash.features import extract_batch_features  # noqa: E402
from solarwash.heatmap import generate_dust_heatmap  # noqa: E402
from solarwash.inference import SolarWashDetector  # noqa: E402
from solarwash.io_utils import load_uploads  # noqa: E402
from solarwash.pipeline import analyze_batch  # noqa: E402
from solarwash.report import build_csv_bytes, build_pdf_bytes  # noqa: E402

FORBIDDEN_CLOUD_MODULES = ("torch", "torchvision", "timm", "transformers", "cv2")


def assert_zero_forbidden_packages() -> None:
    """Verify heavy ML or OpenCV packages are not installed in the Cloud runtime venv."""
    found = [mod for mod in FORBIDDEN_CLOUD_MODULES if importlib.util.find_spec(mod) is not None]
    if found:
        raise AssertionError(
            f"Forbidden Streamlit Cloud packages detected in environment: {found}"
        )


def _build_synthetic_demo_uploads() -> list[tuple[str, bytes]]:
    uploads: list[tuple[str, bytes]] = []
    for idx in range(6):
        is_dusty = idx % 2 == 1
        base_color = (180, 140, 85) if is_dusty else (22, 56, 150)
        img = Image.new("RGB", (320, 240), color=base_color)
        draw = ImageDraw.Draw(img)
        if is_dusty:
            draw.rectangle([30, 30, 220, 180], fill=(195, 155, 95))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        uploads.append((f"synthetic_{'dusty' if is_dusty else 'clean'}_{idx}.jpg", buf.getvalue()))
    return uploads


def _build_synthetic_classical_dir(tmp_dir: Path) -> Path:
    clean_imgs = [Image.new("RGB", (128, 128), color=(20, 50, 150 + i * 8)) for i in range(4)]
    dusty_imgs = [Image.new("RGB", (128, 128), color=(185 + i * 6, 145, 80)) for i in range(4)]
    x_train = extract_batch_features(clean_imgs + dusty_imgs)
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    pipe.fit(x_train, y_train)
    joblib.dump(pipe, tmp_dir / "best_classical_pipeline.pkl")
    (tmp_dir / "classical_config.json").write_text(
        json.dumps({"arch": "synthetic_cloud_parity_check", "threshold": 0.50}),
        encoding="utf-8",
    )
    return tmp_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-ram-mb", type=float, default=450.0)
    parser.add_argument("--max-per-image-ms", type=float, default=500.0)
    parser.add_argument("--max-batch-s", type=float, default=3.0)
    parser.add_argument(
        "--synthetic-check",
        action="store_true",
        help="Verify runtime/RAM/PDF/CSV parity with synthetic model before Kaggle weights exist.",
    )
    args = parser.parse_args()

    assert_zero_forbidden_packages()
    print("[PASS] Zero forbidden packages (torch, torchvision, timm, transformers, cv2).")

    # Confirm app.py compiles cleanly without syntax errors
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    compile(app_src, str(ROOT / "app.py"), "exec")
    print("[PASS] app.py compiles cleanly.")

    t_boot = time.perf_counter()
    if args.synthetic_check:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _build_synthetic_classical_dir(Path(tmp))
            detector = SolarWashDetector(model_dir=model_dir)
            raw_items = _build_synthetic_demo_uploads()
    else:
        detector = SolarWashDetector.from_hub_or_local()
        demo_dir = ROOT / "assets" / "demo_rooftop"
        demo_files = sorted(
            p for p in demo_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not demo_files:
            raise RuntimeError(
                f"No demo images in {demo_dir}. Run scripts/build_demo_pack.py first."
            )
        raw_items = [(p.name, p.read_bytes()) for p in demo_files]

    boot_s = time.perf_counter() - t_boot
    loaded, warnings = load_uploads(raw_items)
    if warnings:
        print(f"[Info] Upload warnings: {warnings}")
    if not loaded:
        raise RuntimeError("No valid images loaded during smoke test.")

    t_batch = time.perf_counter()
    batch_hash, inferences = analyze_batch(loaded, detector)
    batch_s = time.perf_counter() - t_batch
    per_img_ms = (batch_s * 1000.0) / len(loaded)

    audit = evaluate_array(
        inferences,
        threshold=detector.default_threshold,
        batch_hash=batch_hash,
        economics_cfg=DEFAULT_ECONOMICS,
    )
    overlay, grid = generate_dust_heatmap(
        loaded[0].image, detector, grid_size=5, base_prob=inferences[0].p_dust
    )
    assert overlay.size == loaded[0].image.size and grid.shape == (5, 5)

    csv_bytes = build_csv_bytes(audit)
    pdf_bytes = build_pdf_bytes(audit, inferences)
    assert len(csv_bytes) > 50
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1000

    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    print(f"Backend: {detector.backend} ({detector.arch})")
    print(
        f"Cold boot/load: {boot_s:.2f}s | Batch ({len(loaded)} imgs): "
        f"{batch_s:.3f}s ({per_img_ms:.1f} ms/img)"
    )
    print(f"Peak RSS RAM: {rss_mb:.1f} MB (limit < {args.max_ram_mb:.0f} MB)")
    print(f"CSV bytes: {len(csv_bytes)} | PDF bytes: {len(pdf_bytes)}")

    assert rss_mb < args.max_ram_mb, f"RAM {rss_mb:.1f} MB exceeded {args.max_ram_mb} MB"
    assert per_img_ms < args.max_per_image_ms, (
        f"Per-image latency {per_img_ms:.1f} ms exceeded {args.max_per_image_ms} ms"
    )
    assert batch_s < args.max_batch_s, f"Demo batch {batch_s:.2f}s exceeded {args.max_batch_s}s"
    print("[PASS] Streamlit Cloud-parity smoke test succeeded.")


if __name__ == "__main__":
    main()

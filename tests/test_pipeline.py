"""End-to-end pipeline, ONNX Runtime, and classical joblib integration tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from solarwash.features import extract_batch_features
from solarwash.inference import SolarWashDetector
from solarwash.io_utils import load_uploads
from solarwash.pipeline import analyze_batch, evaluate_array


def _img_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (128, 128), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _CountingMockDetector:
    def __init__(self) -> None:
        self.calls = 0

    def predict_batch(self, imgs: list[Image.Image]) -> list[float]:
        self.calls += 1
        out = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32) / 255.0
            out.append(float(np.clip(arr[..., 0].mean(), 0.0, 1.0)))
        return out


def test_pipeline_caches_inference_across_threshold_changes() -> None:
    uploads = [
        ("clean.jpg", _img_bytes((20, 40, 180))),
        ("dusty.jpg", _img_bytes((210, 170, 110))),
    ]
    loaded, warns = load_uploads(uploads)
    assert not warns

    det = _CountingMockDetector()
    batch_hash, inferences = analyze_batch(loaded, det)
    assert det.calls == 1
    assert len(inferences) == 2

    audit_low = evaluate_array(inferences, threshold=0.20, batch_hash=batch_hash)
    audit_high = evaluate_array(inferences, threshold=0.70, batch_hash=batch_hash)
    assert det.calls == 1  # No re-inference when threshold moves
    assert audit_low.threshold_used == 0.20
    assert audit_high.threshold_used == 0.70


def test_real_onnxruntime_detector_from_directory(tmp_path: Path) -> None:
    # Build a tiny valid 2-class ONNX graph: ReduceMean over (H,W) -> MatMul -> Add -> logits (N, 2)
    x_info = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [None, 3, 224, 224])
    y_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2])

    # Weight matrix (3, 2): class 0 favors blue (ch 2), class 1 favors red (ch 0)
    w_const = helper.make_tensor(
        "W",
        TensorProto.FLOAT,
        [3, 2],
        [-1.0, 2.0, 0.0, 0.5, 2.0, -1.0],
    )
    b_const = helper.make_tensor("B", TensorProto.FLOAT, [2], [0.0, 0.0])

    n_gap = helper.make_node("GlobalAveragePool", inputs=["pixel_values"], outputs=["gap"])
    n_flat = helper.make_node("Flatten", inputs=["gap"], outputs=["flat"], axis=1)
    n_mm = helper.make_node("MatMul", inputs=["flat", "W"], outputs=["mm"])
    n_add = helper.make_node("Add", inputs=["mm", "B"], outputs=["logits"])

    graph = helper.make_graph(
        [n_gap, n_flat, n_mm, n_add],
        "tiny_solarwash",
        [x_info],
        [y_info],
        initializer=[w_const, b_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "solarwash_int8.onnx")
    (tmp_path / "model_config.json").write_text(
        json.dumps(
            {
                "arch": "tiny_onnx_test",
                "input_size": 224,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "threshold": 0.45,
            }
        ),
        encoding="utf-8",
    )

    detector = SolarWashDetector(model_dir=tmp_path)
    assert detector.backend == "onnx_int8"
    assert detector.default_threshold == 0.45

    clean_img = Image.new("RGB", (128, 128), color=(20, 40, 220))
    dusty_img = Image.new("RGB", (128, 128), color=(220, 160, 40))
    p_clean, p_dusty = detector.predict_batch([clean_img, dusty_img])
    assert 0.0 <= p_clean < p_dusty <= 1.0


def test_real_classical_joblib_fallback(tmp_path: Path) -> None:
    clean_imgs = [Image.new("RGB", (128, 128), color=(20, 40, 180 + i * 5)) for i in range(4)]
    dusty_imgs = [Image.new("RGB", (128, 128), color=(190 + i * 5, 145, 75)) for i in range(4)]
    x_train = extract_batch_features(clean_imgs + dusty_imgs)
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pipe.fit(x_train, y_train)
    joblib.dump(pipe, tmp_path / "best_classical_pipeline.pkl")
    (tmp_path / "classical_config.json").write_text(
        json.dumps({"arch": "logreg_handcrafted", "threshold": 0.52}),
        encoding="utf-8",
    )

    detector = SolarWashDetector(model_dir=tmp_path)
    assert detector.backend == "classical_joblib"
    assert detector.default_threshold == 0.52
    probs = detector.predict_batch([clean_imgs[0], dusty_imgs[0]])
    assert probs[0] < 0.5 < probs[1]

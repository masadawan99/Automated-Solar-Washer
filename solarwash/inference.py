"""ONNX INT8 runtime, Hugging Face Hub loader, and classical joblib fallback."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

from solarwash.features import extract_batch_features
from solarwash.io_utils import IMAGENET_MEAN, IMAGENET_STD, preprocess_batch

DEFAULT_HF_REPO_ID = "death-schythe/solarwash-models"

DEFAULT_CONFIG: dict[str, Any] = {
    "arch": "deit_small_patch16_224",
    "input_size": 224,
    "mean": list(IMAGENET_MEAN),
    "std": list(IMAGENET_STD),
    "threshold": 0.50,
    "model_format": "onnx_int8",
}


def _read_st_secret(key: str) -> str | None:
    """Safely read a Streamlit secret when running inside Streamlit."""
    try:
        import streamlit as st

        val = st.secrets.get(key)
        return str(val).strip() if val else None
    except Exception:
        return None


def resolve_runtime_settings() -> dict[str, str | None]:
    """Resolve local model dir, HF repo ID, and optional HF token without failing."""
    local_dir = _read_st_secret("LOCAL_MODEL_DIR") or os.environ.get("LOCAL_MODEL_DIR")

    hf_repo_id = (
        _read_st_secret("SOLARWASH_HF_REPO_ID")
        or os.environ.get("SOLARWASH_HF_REPO_ID")
        or _read_st_secret("HF_REPO_ID")
        or os.environ.get("HF_REPO_ID")
    )
    if not hf_repo_id:
        hf_user = _read_st_secret("HF_USER") or os.environ.get("HF_USER")
        if hf_user:
            hf_repo_id = f"{hf_user}/solarwash-models"
    if not hf_repo_id:
        hf_repo_id = DEFAULT_HF_REPO_ID

    hf_token = (
        _read_st_secret("HF_TOKEN")
        or _read_st_secret("HF_TOKEN_streamlitt")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HF_TOKEN_streamlitt")
    )
    return {
        "local_dir": local_dir,
        "hf_repo_id": hf_repo_id,
        "hf_token": hf_token,
    }


def _logits_to_probs(outputs: np.ndarray) -> np.ndarray:
    """Convert raw ONNX logits/probabilities into 1D Dusty probabilities in [0, 1]."""
    arr = np.asarray(outputs, dtype=np.float32)
    if arr.ndim == 1:
        probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))
    elif arr.ndim == 2 and arr.shape[1] == 1:
        logits = arr[:, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    elif arr.ndim == 2 and arr.shape[1] >= 2:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exp_vals = np.exp(np.clip(shifted, -40.0, 40.0))
        softmax = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        probs = softmax[:, 1]
    else:
        raise ValueError(f"Unsupported ONNX output shape: {arr.shape}")
    return np.clip(probs, 0.0, 1.0)


def _download_hf_file(repo_id: str, filename: str, token: str | None) -> Path:
    """Download a file from HF Hub, falling back to anonymous download if a token fails."""
    try:
        path_str = hf_hub_download(repo_id=repo_id, filename=filename, token=token or None)
        return Path(path_str)
    except Exception:
        if token:
            path_str = hf_hub_download(repo_id=repo_id, filename=filename, token=None)
            return Path(path_str)
        raise


class SolarWashDetector:
    """Inference wrapper supporting ONNX INT8/FP32 and classical joblib pipelines."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        onnx_path: str | Path | None = None,
        classical_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
        backend: str | None = None,
    ) -> None:
        self._config: dict[str, Any] = dict(DEFAULT_CONFIG)
        if config:
            self._config.update(config)

        self._session: ort.InferenceSession | None = None
        self._input_name: str = "pixel_values"
        self._classical_model: Any = None
        self._backend: str = backend or ""

        if model_dir is not None:
            self._load_from_directory(Path(model_dir))
            return

        if onnx_path is not None:
            self._init_onnx(Path(onnx_path), backend=backend or "onnx_int8")
            return

        if classical_path is not None:
            self._init_classical(Path(classical_path))
            return

        raise ValueError("Provide model_dir, onnx_path, or classical_path.")

    def _load_from_directory(self, directory: Path) -> None:
        """Load ONNX INT8, ONNX FP32, or classical joblib model from a directory."""
        if not directory.exists():
            raise FileNotFoundError(f"Model directory does not exist: {directory}")

        config_path = directory / "model_config.json"
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as fh:
                self._config.update(json.load(fh))

        int8_path = directory / "solarwash_int8.onnx"
        fp32_path = directory / "solarwash_fp32.onnx"
        classical_path = directory / "best_classical_pipeline.pkl"
        classical_cfg_path = directory / "classical_config.json"

        if int8_path.exists():
            self._init_onnx(int8_path, backend="onnx_int8")
        elif fp32_path.exists():
            self._init_onnx(fp32_path, backend="onnx_fp32")
        elif classical_path.exists():
            if classical_cfg_path.exists() and not config_path.exists():
                with classical_cfg_path.open("r", encoding="utf-8") as fh:
                    self._config.update(json.load(fh))
            self._init_classical(classical_path)
        else:
            raise FileNotFoundError(
                f"No supported model artifacts found in {directory} "
                "(expected solarwash_int8.onnx, solarwash_fp32.onnx, "
                "or best_classical_pipeline.pkl)."
            )

    def _init_onnx(self, onnx_path: Path, backend: str) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._backend = backend

    def _init_classical(self, classical_path: Path) -> None:
        self._classical_model = joblib.load(classical_path)
        self._backend = "classical_joblib"
        self._config.setdefault("arch", "classical_handcrafted")

    @property
    def default_threshold(self) -> float:
        return float(self._config.get("threshold", 0.50))

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def arch(self) -> str:
        return str(self._config.get("arch", "unknown"))

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._config)

    def predict_batch(self, imgs: Sequence[Image.Image]) -> list[float]:
        """Predict Dusty probability in [0.0, 1.0] for each PIL image."""
        if not imgs:
            return []

        if self._session is not None:
            input_size = int(self._config.get("input_size", 224))
            mean = self._config.get("mean", IMAGENET_MEAN)
            std = self._config.get("std", IMAGENET_STD)
            batch_tensor = preprocess_batch(imgs, input_size=input_size, mean=mean, std=std)
            outputs = self._session.run(None, {self._input_name: batch_tensor})[0]
            probs = _logits_to_probs(outputs)
            return [float(p) for p in probs]

        if self._classical_model is not None:
            feats = extract_batch_features(imgs)
            if hasattr(self._classical_model, "predict_proba"):
                probs = self._classical_model.predict_proba(feats)[:, 1]
            else:
                scores = self._classical_model.decision_function(feats)
                probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
            return [float(np.clip(p, 0.0, 1.0)) for p in probs]

        raise RuntimeError("Detector is not initialized with an ONNX or classical model.")

    def predict_proba(self, img: Image.Image) -> float:
        """Predict Dusty probability in [0.0, 1.0] for a single PIL image."""
        return self.predict_batch([img])[0]

    @classmethod
    def from_hub_or_local(
        cls,
        local_dir: str | Path | None = None,
        hf_repo_id: str | None = None,
        hf_token: str | None = None,
    ) -> SolarWashDetector:
        """Resolve model from local directory first, then Hugging Face Hub."""
        settings = resolve_runtime_settings()
        candidate_dir = Path(local_dir or settings["local_dir"] or "./models")
        if candidate_dir.exists():
            has_model = any(
                (candidate_dir / fname).exists()
                for fname in (
                    "solarwash_int8.onnx",
                    "solarwash_fp32.onnx",
                    "best_classical_pipeline.pkl",
                )
            )
            if has_model:
                return cls(model_dir=candidate_dir)

        repo_id = hf_repo_id or settings["hf_repo_id"]
        token = hf_token if hf_token is not None else settings["hf_token"]
        if not repo_id:
            raise RuntimeError(
                "No local model found in './models' and no Hugging Face repo configured. "
                "Set HF_REPO_ID (or HF_USER) in .env / Streamlit secrets, or place "
                "solarwash_int8.onnx in './models'."
            )

        try:
            config_path = _download_hf_file(repo_id, "model_config.json", token)
            with config_path.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            onnx_path = _download_hf_file(repo_id, "solarwash_int8.onnx", token)
            return cls(onnx_path=onnx_path, config=cfg, backend="onnx_int8")
        except Exception as onnx_exc:
            try:
                cfg: dict[str, Any] = {}
                try:
                    c_path = _download_hf_file(repo_id, "classical_config.json", token)
                    with c_path.open("r", encoding="utf-8") as fh:
                        cfg = json.load(fh)
                except Exception:
                    pass
                pkl_path = _download_hf_file(repo_id, "best_classical_pipeline.pkl", token)
                return cls(classical_path=pkl_path, config=cfg, backend="classical_joblib")
            except Exception as cls_exc:
                raise RuntimeError(
                    f"Failed to load model from Hugging Face repo '{repo_id}'. "
                    f"ONNX error: {onnx_exc}. Classical fallback error: {cls_exc}"
                ) from cls_exc

# %% [markdown]
# # Automated Solar Wash Sensor (`SolarWash`) — NB03: Cross-Dataset Generalization & CPU Benchmark
#
# **Live Web App:** `<TO BE UPDATED AFTER STREAMLIT CLOUD DEPLOYMENT>`
#
# **External Evaluation Dataset:** [`pythonafroz/solar-panel-images`](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images) (`Clean` and `Dusty` folders only — strictly unseen benchmark).
#
# ### What This Notebook Verifies
# 1. Self-contained inline Pillow/NumPy preprocessing + `onnxruntime` CPU inference (**zero `import solarwash`**).
# 2. **Mandatory cross-dataset deduplication:** removes any external image whose SHA-256 or 64-bit `dHash` (Hamming `<= 4`) overlaps with the primary dataset (`train + val + test`).
# 3. Accuracy, Precision, Recall, F1, F2, ROC-AUC at `0.50` and tuned `tau*`, single-image & 10-image batch CPU latency, peak RSS RAM, and top failure cases.

# %%
# Cell 2: Standard Portable Environment Setup
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

IS_KAGGLE = os.path.exists("/kaggle/input")
IS_COLAB = "google.colab" in sys.modules
ENV_NAME = "KAGGLE" if IS_KAGGLE else ("COLAB" if IS_COLAB else "LOCAL")

if IS_KAGGLE:
    ROOT = Path("/kaggle/working")
elif IS_COLAB:
    ROOT = Path("/content")
    if (ROOT / "Automated-Solar-Washer").exists():
        ROOT = ROOT / "Automated-Solar-Washer"
else:
    cwd = Path.cwd().resolve()
    ROOT = cwd.parent if cwd.name == "notebooks" else cwd

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "docs" / "results"
DATA_DIR = ROOT / "data"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_PKGS = {
    "onnxruntime": "onnxruntime",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "huggingface_hub": "huggingface_hub",
    "kagglehub": "kagglehub",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "psutil": "psutil",
}
missing = [pip_name for mod_name, pip_name in REQUIRED_PKGS.items() if importlib.util.find_spec(mod_name) is None]
if missing:
    print(f"[{ENV_NAME}] Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import seaborn as sns
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def get_secret(keys: list[str], default: str | None = None) -> str | None:
    if IS_KAGGLE:
        try:
            from kaggle_secrets import UserSecretsClient

            client = UserSecretsClient()
            for k in keys:
                try:
                    val = client.get_secret(k)
                    if val:
                        return str(val).strip()
                except Exception:
                    pass
        except Exception:
            pass
    if IS_COLAB:
        try:
            from google.colab import userdata

            for k in keys:
                try:
                    val = userdata.get(k)
                    if val:
                        return str(val).strip()
                except Exception:
                    pass
        except Exception:
            pass
    for k in keys:
        val = os.environ.get(k)
        if val:
            return str(val).strip()
    return default


# NOTE: Intentionally ignore Kaggle's HF_REPO_ID secret (belongs to another project).
HF_USER = get_secret(["HF_USER"], default="")
HF_MODEL_REPO_ID = os.environ.get("SOLARWASH_HF_REPO_ID") or (f"{HF_USER}/solarwash-models" if HF_USER else "")
HF_READ_TOKEN = get_secret(["HF_TOKEN_streamlitt", "HF_TOKEN_kaggle", "HF_TOKEN"], default=None)

print(f"Environment: {ENV_NAME} | ROOT: {ROOT} | HF_MODEL_REPO_ID: {HF_MODEL_REPO_ID or '(not set)'}")


# %%
# Cell 3: Resolve External Dataset (Clean & Dusty ONLY) + Model Artifacts
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_clean_dusty_folders(base_dir: Path) -> tuple[Path | None, Path | None]:
    if not base_dir.exists():
        return None, None
    clean_dirs, dusty_dirs = [], []
    for p in base_dir.rglob("*"):
        if p.is_dir():
            nm = p.name.strip().lower()
            if nm == "clean":
                clean_dirs.append(p)
            elif nm in {"dusty", "dirty"}:
                dusty_dirs.append(p)
    if clean_dirs and dusty_dirs:
        clean_dirs.sort(key=lambda x: len(x.parts))
        dusty_dirs.sort(key=lambda x: len(x.parts))
        return clean_dirs[0], dusty_dirs[0]
    return None, None


def resolve_external_dataset() -> tuple[Path, Path]:
    for candidate in [DATA_DIR / "solar-panel-images", DATA_DIR / "external_solar_panel_images"]:
        c_dir, d_dir = find_clean_dusty_folders(candidate)
        if c_dir and d_dir:
            print(f"[External Data] Using local folder: {c_dir.parent}")
            return c_dir, d_dir

    if IS_KAGGLE:
        for sub in sorted(Path("/kaggle/input").iterdir()):
            if "solar-panel-images" in sub.name.lower() or "faulty" in sub.name.lower():
                c_dir, d_dir = find_clean_dusty_folders(sub)
                if c_dir and d_dir:
                    print(f"[External Data] Using Kaggle input: {c_dir.parent}")
                    return c_dir, d_dir

    try:
        import kagglehub

        print("[External Data] Downloading pythonafroz/solar-panel-images via kagglehub...")
        dl_path = Path(kagglehub.dataset_download("pythonafroz/solar-panel-images"))
        c_dir, d_dir = find_clean_dusty_folders(dl_path)
        if c_dir and d_dir:
            return c_dir, d_dir
    except Exception as exc:
        raise RuntimeError(
            "Could not locate pythonafroz/solar-panel-images (Clean & Dusty folders). "
            "Place them under ./data/solar-panel-images/ or attach the dataset on Kaggle."
        ) from exc

    raise RuntimeError("External dataset resolved, but Clean/Dusty folders were not found.")


def resolve_model_file(filename: str) -> Path:
    local_p = MODELS_DIR / filename
    if local_p.exists():
        return local_p
    if HF_MODEL_REPO_ID:
        dl = hf_hub_download(repo_id=HF_MODEL_REPO_ID, filename=filename, token=HF_READ_TOKEN or None)
        local_p.write_bytes(Path(dl).read_bytes())
        return local_p
    raise FileNotFoundError(f"Could not resolve {filename} locally or from {HF_MODEL_REPO_ID}.")


EXT_CLEAN_DIR, EXT_DUSTY_DIR = resolve_external_dataset()
ONNX_PATH = resolve_model_file("solarwash_int8.onnx")
CFG_PATH = resolve_model_file("model_config.json")
MODEL_CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
print(f"Loaded model config: arch={MODEL_CFG.get('arch')}, tau*={MODEL_CFG.get('threshold')}")


# %%
# Cell 4: Mandatory Cross-Dataset Deduplication (SHA-256 + dHash <= 4) Against Primary Dataset
def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def load_primary_hashes() -> tuple[set[str], list[int]]:
    manifest_p = MODELS_DIR / "split_manifest.csv"
    if not manifest_p.exists() and HF_MODEL_REPO_ID:
        try:
            dl = hf_hub_download(repo_id=HF_MODEL_REPO_ID, filename="split_manifest.csv", token=HF_READ_TOKEN or None)
            manifest_p.write_bytes(Path(dl).read_bytes())
        except Exception:
            pass
    if manifest_p.exists():
        mdf = pd.read_csv(manifest_p)
        shas = set(mdf["sha256"].astype(str).tolist())
        dhs = [int(str(x), 16) for x in mdf["dhash"].astype(str).tolist()]
        print(f"[Dedup] Loaded {len(shas)} primary hashes from split_manifest.csv.")
        return shas, dhs

    # Fallback: scan local primary dataset if present
    shas, dhs = set(), []
    primary_root = DATA_DIR / "solar-panel-dust-detection"
    if primary_root.exists():
        for p in primary_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                try:
                    shas.add(hashlib.sha256(p.read_bytes()).hexdigest())
                    with Image.open(p) as im:
                        dhs.append(compute_dhash(ImageOps.exif_transpose(im).convert("RGB")))
                except Exception:
                    pass
    print(f"[Dedup] Loaded {len(shas)} primary hashes from local folder.")
    return shas, dhs


primary_shas, primary_dhashes = load_primary_hashes()

raw_ext_count = 0
corrupt_ext = 0
overlap_exact = 0
overlap_near = 0
internal_dups = 0
seen_ext_shas: set[str] = set()
kept_ext_dhashes: list[int] = []
unique_records = []

for label, folder in [(0, EXT_CLEAN_DIR), (1, EXT_DUSTY_DIR)]:
    for p in sorted(folder.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            continue
        raw_ext_count += 1
        try:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            with Image.open(p) as im:
                im.load()
                im = ImageOps.exif_transpose(im).convert("RGB")
                dh = compute_dhash(im)
        except Exception:
            corrupt_ext += 1
            continue

        if sha in primary_shas:
            overlap_exact += 1
            continue
        if any((dh ^ p_dh).bit_count() <= 4 for p_dh in primary_dhashes):
            overlap_near += 1
            continue
        if sha in seen_ext_shas or any((dh ^ e_dh).bit_count() <= 4 for e_dh in kept_ext_dhashes):
            internal_dups += 1
            continue

        seen_ext_shas.add(sha)
        kept_ext_dhashes.append(dh)
        unique_records.append({"path": str(p), "filename": p.name, "label": label})

ext_df = pd.DataFrame(unique_records)
dedup_log = {
    "raw_external_clean_dusty": raw_ext_count,
    "corrupt_dropped": corrupt_ext,
    "removed_primary_exact_sha256": overlap_exact,
    "removed_primary_near_dhash": overlap_near,
    "removed_external_internal_dups": internal_dups,
    "unique_evaluated": len(ext_df),
    "unique_clean": int((ext_df["label"] == 0).sum()) if len(ext_df) else 0,
    "unique_dusty": int((ext_df["label"] == 1).sum()) if len(ext_df) else 0,
}
(RESULTS_DIR / "nb03_dedup_log.json").write_text(json.dumps(dedup_log, indent=2), encoding="utf-8")
print("=== NB03 Cross-Dataset Deduplication Log ===")
print(json.dumps(dedup_log, indent=2))


# %%
# Cell 5: Inline ONNX INT8 Inference, Metrics, CPU Latency & Peak RAM Benchmark
INPUT_SIZE = int(MODEL_CFG.get("input_size", 224))
MEAN = np.asarray(MODEL_CFG.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
STD = np.asarray(MODEL_CFG.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)
TAU_STAR = float(MODEL_CFG.get("threshold", 0.50))

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1
session = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name


def preprocess_inline(paths: list[str]) -> np.ndarray:
    tensors = []
    for p in paths:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
            tensors.append(np.transpose(arr, (2, 0, 1)))
    return np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)


def run_onnx_probs(tensor: np.ndarray) -> np.ndarray:
    logits = session.run(None, {INPUT_NAME: tensor})[0]
    if logits.ndim == 2 and logits.shape[1] >= 2:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(np.clip(shifted, -40.0, 40.0))
        return (exps / exps.sum(axis=1, keepdims=True))[:, 1]
    return 1.0 / (1.0 + np.exp(-np.clip(logits.ravel(), -40.0, 40.0)))


all_probs = []
all_paths = ext_df["path"].tolist()
for i in range(0, len(all_paths), 32):
    batch_np = preprocess_inline(all_paths[i : i + 32])
    all_probs.append(run_onnx_probs(batch_np))

ext_df["p_dust"] = np.concatenate(all_probs)
y_true = ext_df["label"].to_numpy(dtype=int)
probs = ext_df["p_dust"].to_numpy(dtype=float)

# Latency benchmarks
sample_1 = preprocess_inline(all_paths[:1])
sample_10 = preprocess_inline(all_paths[: min(10, len(all_paths))])
_ = run_onnx_probs(sample_1)  # warmup

t0 = time.perf_counter()
for _ in range(10):
    _ = run_onnx_probs(sample_1)
single_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

t1 = time.perf_counter()
_ = run_onnx_probs(sample_10)
batch10_ms = (time.perf_counter() - t1) * 1000.0
peak_rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)

eval_rows = []
for tag, tau in [("Threshold 0.50", 0.50), (f"Val-Tuned tau* ({TAU_STAR:.2f})", TAU_STAR)]:
    preds = (probs >= tau).astype(int)
    eval_rows.append(
        {
            "setting": tag,
            "threshold": round(tau, 4),
            "unique_n": len(ext_df),
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "f2": round(float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else 0.0,
            "single_img_ms": round(single_ms, 2),
            "batch10_ms": round(batch10_ms, 2),
            "peak_rss_mb": round(peak_rss_mb, 1),
        }
    )

eval_df = pd.DataFrame(eval_rows)
eval_df.to_csv(RESULTS_DIR / "nb03_cross_dataset_eval.csv", index=False)
print("\n=== NB03 CROSS-DATASET GENERALIZATION RESULTS ===")
print(eval_df.to_string(index=False))

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_true, (probs >= TAU_STAR).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrBr", xticklabels=["Clean", "Dusty"], yticklabels=["Clean", "Dusty"], ax=ax)
ax.set_title(f"NB03 Unseen External Dataset (n={len(ext_df)}, tau*={TAU_STAR:.2f})")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "nb03_confusion_matrix.png", dpi=150)
plt.close(fig)

# Top failure cases (false positives & false negatives)
ext_df["pred"] = (ext_df["p_dust"] >= TAU_STAR).astype(int)
fps = ext_df[(ext_df["label"] == 0) & (ext_df["pred"] == 1)].sort_values("p_dust", ascending=False).head(4)
fns = ext_df[(ext_df["label"] == 1) & (ext_df["pred"] == 0)].sort_values("p_dust", ascending=True).head(4)
failures = pd.concat([fps, fns], ignore_index=True)

if len(failures) > 0:
    cols = min(4, len(failures))
    rows_n = int(np.ceil(len(failures) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.5 * cols, 3.2 * rows_n))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, rec in zip(axes_arr, failures.to_dict("records")):
        with Image.open(rec["path"]) as im:
            ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
        lbl_str = "Clean" if rec["label"] == 0 else "Dusty"
        ax.set_title(f"True: {lbl_str} | p={rec['p_dust']:.2f}", fontsize=9)
        ax.axis("off")
    for ax in axes_arr[len(failures) :]:
        ax.axis("off")
    plt.suptitle("Top Cross-Dataset Failure Cases (Glare / Angle / Shadow / Bird-Drops)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "nb03_failure_cases.png", dpi=150)
    plt.close(fig)

print("[NB03] Cross-dataset evaluation complete.")

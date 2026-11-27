# %% [markdown]
# # Automated Solar Wash Sensor (`SolarWash`) — NB01: Data Hygiene & Classical ML (10-Fold CV)
#
# **Live Web App:** `<TO BE UPDATED AFTER STREAMLIT CLOUD DEPLOYMENT>`
#
# **Course:** AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus)
# **Primary Dataset:** [`hemanthsai7/solar-panel-dust-detection`](https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection) (`Clean` = 0, `Dusty` = 1, CC0 Public Domain)
#
# ### Notebook Portability & Run Mode
# - Runs top-to-bottom unmodified on **Kaggle**, **Google Colab**, or **Local CPU**.
# - `RUN_TRAINING = "auto"`: runs full 10-fold CV & model fitting when CUDA is available OR when saved artifacts (`models/best_classical_pipeline.pkl` and `docs/results/nb01_classical_comparison.csv`) are not yet present; on CPU-only re-runs with saved artifacts present, loads the saved pipeline and runs fast evaluation + parity verification (`< 2 min`).

# %%
# Cell 2: Standard Portable Environment Setup & Secret/Path Resolution
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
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

# Install ONLY missing packages (never pin or reinstall torch)
REQUIRED_PKGS = {
    "torch": "torch",
    "torchvision": "torchvision",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "huggingface_hub": "huggingface_hub",
    "kagglehub": "kagglehub",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "joblib": "joblib",
}
missing = [pip_name for mod_name, pip_name in REQUIRED_PKGS.items() if importlib.util.find_spec(mod_name) is None]
if missing:
    print(f"[{ENV_NAME}] Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torchvision.models as tv_models
import torchvision.transforms as T
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image, ImageOps
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RUN_TRAINING = "auto"  # "auto" | True | False


def get_secret(keys: list[str], default: str | None = None) -> str | None:
    """Safely read secrets from Kaggle, Colab userdata, or environment variables."""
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
HF_DATA_REPO_ID = os.environ.get("SOLARWASH_HF_DATA_REPO_ID") or (f"{HF_USER}/solarwash-data" if HF_USER else "")
HF_WRITE_TOKEN = get_secret(["HF_TOKEN_kaggle", "HF_TOKEN"], default=None)
HF_READ_TOKEN = get_secret(["HF_TOKEN_streamlitt", "HF_TOKEN_kaggle", "HF_TOKEN"], default=None)

print(f"Environment: {ENV_NAME} | ROOT: {ROOT}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"HF_MODEL_REPO_ID: {HF_MODEL_REPO_ID or '(not set)'} | HF_DATA_REPO_ID: {HF_DATA_REPO_ID or '(not set)'}")


# %%
# Cell 3: Data & Weights Resolvers (§3.4 Contract)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_clean_dusty_root(base_dir: Path) -> tuple[Path | None, Path | None]:
    """Recursively locate Clean and Dusty folders inside base_dir."""
    if not base_dir.exists():
        return None, None
    clean_dirs = []
    dusty_dirs = []
    for p in base_dir.rglob("*"):
        if p.is_dir():
            name = p.name.strip().lower()
            if name == "clean":
                clean_dirs.append(p)
            elif name in {"dusty", "dirty"}:
                dusty_dirs.append(p)
    if clean_dirs and dusty_dirs:
        # Prefer shallowest matching pair
        clean_dirs.sort(key=lambda x: len(x.parts))
        dusty_dirs.sort(key=lambda x: len(x.parts))
        return clean_dirs[0], dusty_dirs[0]
    return None, None


def resolve_primary_dataset() -> tuple[Path, Path, Path]:
    """Resolve primary dataset via ./data/ -> /kaggle/input/ -> HF data repo -> kagglehub."""
    # 1. Local ./data/
    for candidate in [DATA_DIR / "solar-panel-dust-detection", DATA_DIR]:
        c_dir, d_dir = find_clean_dusty_root(candidate)
        if c_dir and d_dir:
            print(f"[Data] Using local dataset: {c_dir.parent}")
            return c_dir.parent, c_dir, d_dir

    # 2. Kaggle /kaggle/input/
    if IS_KAGGLE:
        for sub in sorted(Path("/kaggle/input").iterdir()):
            if "solar-panel-images" in sub.name.lower():
                continue  # reserve external eval dataset for NB03
            c_dir, d_dir = find_clean_dusty_root(sub)
            if c_dir and d_dir:
                print(f"[Data] Using Kaggle input dataset: {c_dir.parent}")
                return c_dir.parent, c_dir, d_dir

    # 3. Public Hugging Face dataset mirror
    if HF_DATA_REPO_ID:
        try:
            print(f"[Data] Trying public HF dataset mirror: {HF_DATA_REPO_ID}")
            snap_dir = Path(
                snapshot_download(
                    repo_id=HF_DATA_REPO_ID,
                    repo_type="dataset",
                    local_dir=str(DATA_DIR / "hf_mirror"),
                    token=HF_READ_TOKEN or None,
                )
            )
            c_dir, d_dir = find_clean_dusty_root(snap_dir)
            if c_dir and d_dir:
                return c_dir.parent, c_dir, d_dir
        except Exception as exc:
            print(f"[Data] HF mirror unavailable ({exc}); falling back to kagglehub.")

    # 4. kagglehub fallback
    try:
        import kagglehub

        print("[Data] Downloading hemanthsai7/solar-panel-dust-detection via kagglehub...")
        dl_path = Path(kagglehub.dataset_download("hemanthsai7/solar-panel-dust-detection"))
        c_dir, d_dir = find_clean_dusty_root(dl_path)
        if c_dir and d_dir:
            return c_dir.parent, c_dir, d_dir
    except Exception as exc:
        raise RuntimeError(
            "Could not locate hemanthsai7/solar-panel-dust-detection. Place it under ./data/, "
            "attach it in Kaggle, or configure Kaggle credentials for kagglehub."
        ) from exc

    raise RuntimeError("Dataset resolved, but Clean/Dusty folders were not found.")


def resolve_hf_artifact(filename: str) -> Path | None:
    """Check ./models/ first, then try downloading from HF_MODEL_REPO_ID."""
    local_path = MODELS_DIR / filename
    if local_path.exists():
        return local_path
    if HF_MODEL_REPO_ID:
        try:
            dl = hf_hub_download(
                repo_id=HF_MODEL_REPO_ID,
                filename=filename,
                token=HF_READ_TOKEN or None,
            )
            dst = MODELS_DIR / filename
            dst.write_bytes(Path(dl).read_bytes())
            return dst
        except Exception:
            return None
    return None


def upload_artifacts_to_hf(file_paths: list[Path], repo_id: str, token: str | None) -> None:
    """Guarded upload of model/result artifacts to public HF Hub model repository."""
    if not repo_id or not token:
        print("[HF Upload] Skipped (HF_USER or Write HF_TOKEN not configured).")
        return
    try:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        for path in file_paths:
            if path.exists():
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=path.name,
                    repo_id=repo_id,
                    repo_type="model",
                )
                print(f"[HF Upload] Uploaded {path.name} -> {repo_id}")
    except Exception as exc:
        print(f"[HF Upload] Guarded skip after error: {exc}")


DATASET_ROOT, CLEAN_DIR, DUSTY_DIR = resolve_primary_dataset()


# %%
# Cell 4: Data Hygiene, Corrupt Filtering, SHA-256 + dHash Deduplication & Master 80/20 Split
def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) using Pillow."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def scan_and_deduplicate(clean_dir: Path, dusty_dir: Path) -> pd.DataFrame:
    """Scan Clean/Dusty folders, drop corrupt images, and deduplicate exact + near-duplicates."""
    raw_records = []
    corrupt_count = 0
    widths, heights = [], []

    for label, folder in [(0, clean_dir), (1, dusty_dir)]:
        files = sorted(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for p in files:
            try:
                raw_bytes = p.read_bytes()
                sha = hashlib.sha256(raw_bytes).hexdigest()
                with Image.open(p) as im:
                    im.load()
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    widths.append(im.width)
                    heights.append(im.height)
                    dh = compute_dhash(im)
                rel_path = str(p.relative_to(DATASET_ROOT)).replace("\\", "/")
                raw_records.append(
                    {
                        "rel_path": rel_path,
                        "abs_path": str(p),
                        "label": label,
                        "class_name": "Clean" if label == 0 else "Dusty",
                        "sha256": sha,
                        "dhash": f"{dh:016x}",
                        "dhash_int": dh,
                        "width": im.width,
                        "height": im.height,
                    }
                )
            except Exception:
                corrupt_count += 1

    raw_df = pd.DataFrame(raw_records)
    print(f"Raw images found: {len(raw_df)} (corrupt dropped: {corrupt_count})")
    print(f"Raw class counts:\n{raw_df['class_name'].value_counts()}")
    print(
        f"Image resolution stats: width median={np.median(widths):.0f} "
        f"[{np.min(widths)}..{np.max(widths)}], "
        f"height median={np.median(heights):.0f} [{np.min(heights)}..{np.max(heights)}]"
    )

    # Exact SHA-256 deduplication + near-duplicate dHash (Hamming <= 4)
    seen_sha: dict[str, int] = {}
    kept_rows = []
    kept_dhashes: list[tuple[int, int]] = []
    exact_dups = 0
    near_dups = 0
    cross_class_collisions = 0

    for row in raw_df.to_dict("records"):
        sha = row["sha256"]
        dh = row["dhash_int"]
        lbl = row["label"]

        if sha in seen_sha:
            exact_dups += 1
            if seen_sha[sha] != lbl:
                cross_class_collisions += 1
            continue

        is_near_dup = False
        for prev_dh, prev_lbl in kept_dhashes:
            if hamming_distance(dh, prev_dh) <= 4:
                is_near_dup = True
                if prev_lbl != lbl:
                    cross_class_collisions += 1
                break
        if is_near_dup:
            near_dups += 1
            continue

        seen_sha[sha] = lbl
        kept_dhashes.append((dh, lbl))
        kept_rows.append(row)

    clean_df = pd.DataFrame(kept_rows).drop(columns=["dhash_int"]).reset_index(drop=True)
    print(
        f"Post-dedup images: {len(clean_df)} | Removed exact={exact_dups}, "
        f"near(dHash<=4)={near_dups}, cross-class collisions={cross_class_collisions}"
    )
    print(f"Cleaned class counts:\n{clean_df['class_name'].value_counts()}")
    return clean_df


manifest_path = resolve_hf_artifact("split_manifest.csv")
dedup_df = scan_and_deduplicate(CLEAN_DIR, DUSTY_DIR)

if manifest_path is not None and manifest_path.exists():
    manifest_df = pd.read_csv(manifest_path)
    # Map absolute paths from current DATASET_ROOT
    path_lookup = dict(zip(dedup_df["rel_path"], dedup_df["abs_path"]))
    manifest_df["abs_path"] = manifest_df["rel_path"].map(path_lookup)
    if manifest_df["abs_path"].isna().any():
        print("[Split] Manifest paths did not fully match local folder; regenerating stratified split.")
        manifest_path = None
    else:
        print(f"[Split] Reusing existing split_manifest.csv ({len(manifest_df)} rows).")

if manifest_path is None or not manifest_path.exists():
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(sss.split(dedup_df, dedup_df["label"]))
    manifest_df = dedup_df.copy()
    manifest_df["split"] = "trainval"
    manifest_df.loc[test_idx, "split"] = "test"
    out_manifest = MODELS_DIR / "split_manifest.csv"
    manifest_df[["rel_path", "label", "class_name", "split", "sha256", "dhash"]].to_csv(
        out_manifest, index=False
    )
    print(f"[Split] Saved master split_manifest.csv -> {out_manifest}")

trainval_df = manifest_df[manifest_df["split"] == "trainval"].reset_index(drop=True)
test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
print(f"TrainVal: {len(trainval_df)} | Hold-out Test: {len(test_df)}")


# %%
# Cell 5: Self-Contained Feature Extraction (Track A: HSV+LAB+HOG, Track B: Frozen MobileNetV3)
def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m.T
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    scaled = xyz / xyz_ref
    delta = 6.0 / 29.0
    f = np.where(scaled > delta**3, np.cbrt(scaled), (scaled / (3.0 * delta**2)) + (4.0 / 29.0))
    l_ch = 116.0 * f[..., 1] - 16.0
    a_ch = 500.0 * (f[..., 0] - f[..., 1])
    b_ch = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.float32)


def _norm_hist(ch: np.ndarray, bins: int, vrange: tuple[float, float]) -> np.ndarray:
    hist, _ = np.histogram(ch, bins=bins, range=vrange)
    hist = hist.astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def extract_handcrafted_features(img: Image.Image) -> np.ndarray:
    """Exact 272-dim HSV+LAB+chromaticity+HOG extractor matching Streamlit runtime fallback."""
    rgb_img = img.convert("RGB") if img.mode != "RGB" else img
    resized = rgb_img.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    feats: list[np.ndarray] = []

    for c in range(3):
        ch = rgb[..., c]
        feats.append(
            np.array(
                [ch.mean(), ch.std(), np.quantile(ch, 0.10), np.quantile(ch, 0.50), np.quantile(ch, 0.90)],
                dtype=np.float32,
            )
        )

    hsv = np.asarray(resized.convert("HSV"), dtype=np.float32) / 255.0
    for c in range(3):
        ch = hsv[..., c]
        feats.append(_norm_hist(ch, 16, (0.0, 1.0)))
        feats.append(np.array([ch.mean(), ch.std()], dtype=np.float32))

    lab = _rgb_to_lab(rgb)
    for c, vr in enumerate(((0.0, 100.0), (-110.0, 110.0), (-110.0, 110.0))):
        ch = lab[..., c]
        feats.append(_norm_hist(ch, 16, vr))
        feats.append(np.array([ch.mean(), ch.std()], dtype=np.float32))

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    q05, q25, q50, q75, q95 = np.quantile(gray, [0.05, 0.25, 0.50, 0.75, 0.95])
    contrast = float((q95 - q05) / (q95 + q05 + 1e-6))
    dust_chroma = (rgb[..., 0] - rgb[..., 2]) / (rgb[..., 0] + rgb[..., 1] + rgb[..., 2] + 1e-6)
    feats.append(
        np.array(
            [gray.mean(), gray.std(), q05, q25, q50, q75, q95, contrast, dust_chroma.mean(), dust_chroma.std()],
            dtype=np.float32,
        )
    )

    gray_64 = np.asarray(resized.resize((64, 64), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32) / 255.0
    gx = np.zeros_like(gray_64)
    gy = np.zeros_like(gray_64)
    gx[:, 1:-1] = gray_64[:, 2:] - gray_64[:, :-2]
    gy[1:-1, :] = gray_64[2:, :] - gray_64[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang / np.pi * 8.0).astype(np.int32), 0, 7)

    cell_hists = np.zeros((4, 4, 8), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            cb = bin_idx[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].ravel()
            cm = mag[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].ravel()
            h = np.bincount(cb, weights=cm, minlength=8).astype(np.float32)
            nv = float(np.linalg.norm(h))
            if nv > 1e-6:
                h /= nv
            cell_hists[r, c] = h
    feats.append(cell_hists.ravel())

    gh = np.bincount(bin_idx.ravel(), weights=mag.ravel(), minlength=8).astype(np.float32)
    gs = float(gh.sum())
    if gs > 1e-6:
        gh /= gs
    feats.append(gh)
    feats.append(np.array([mag.mean(), mag.std(), np.quantile(mag, 0.90)], dtype=np.float32))

    return np.nan_to_num(np.concatenate(feats).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_track_a(paths: list[str]) -> np.ndarray:
    rows = []
    for p in paths:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rows.append(extract_handcrafted_features(im))
    return np.vstack(rows).astype(np.float32)


def extract_track_b_mobilenet(paths: list[str], batch_size: int = 32) -> np.ndarray:
    """Extract frozen MobileNetV3-Large pooled embeddings batched inside torch.no_grad()."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT
    backbone = tv_models.mobilenet_v3_large(weights=weights)
    backbone.classifier = torch.nn.Identity()
    backbone.eval().to(device)
    tf = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    chunks = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_tensors = []
            for p in paths[i : i + batch_size]:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    batch_tensors.append(tf(im))
            x = torch.stack(batch_tensors).to(device)
            emb = backbone(x).cpu().numpy().astype(np.float32)
            chunks.append(emb)
    return np.vstack(chunks)


# %%
# Cell 6: Metrics, Threshold Tuning, 10-Fold Stratified CV & Variation 1 vs Variation 2
def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    grid = np.linspace(0.15, 0.85, 71)
    f1_scores = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in grid]
    f2_scores = [fbeta_score(y_true, (probs >= t).astype(int), beta=2.0, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1_scores))]), float(grid[int(np.argmax(f2_scores))])


def build_classical_models() -> list[tuple[str, str, object]]:
    """Return (model_name, variation_label, sklearn_estimator) entries."""
    return [
        ("DummyClassifier (Majority)", "Baseline", DummyClassifier(strategy="most_frequent")),
        (
            "LogisticRegression",
            "Var 1: Unweighted",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, random_state=SEED))]),
        ),
        (
            "LogisticRegression",
            "Var 2: Balanced",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
                ]
            ),
        ),
        (
            "Calibrated LinearSVC",
            "Var 1: Unweighted",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", CalibratedClassifierCV(LinearSVC(max_iter=3000, random_state=SEED), cv=3)),
                ]
            ),
        ),
        (
            "Calibrated LinearSVC",
            "Var 2: Balanced",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(max_iter=3000, class_weight="balanced", random_state=SEED), cv=3
                        ),
                    ),
                ]
            ),
        ),
        ("GaussianNB", "Standard", Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())])),
        (
            "KNeighborsClassifier (k=7)",
            "Standard",
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7))]),
        ),
        (
            "RandomForestClassifier",
            "Var 1: Unweighted",
            RandomForestClassifier(n_estimators=250, random_state=SEED, n_jobs=-1),
        ),
        (
            "RandomForestClassifier",
            "Var 2: Balanced",
            RandomForestClassifier(
                n_estimators=250, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
            ),
        ),
    ]


y_trainval = trainval_df["label"].to_numpy(dtype=int)
y_test = test_df["label"].to_numpy(dtype=int)
train_paths = trainval_df["abs_path"].tolist()
test_paths = test_df["abs_path"].tolist()

existing_pkl = resolve_hf_artifact("best_classical_pipeline.pkl")
existing_csv = RESULTS_DIR / "nb01_classical_comparison.csv"

should_train = (
    RUN_TRAINING is True
    or (RUN_TRAINING == "auto" and (torch.cuda.is_available() or existing_pkl is None or not existing_csv.exists()))
)

if should_train:
    print("[NB01] Running full Track A & Track B feature extraction + 10-Fold Stratified CV...")
    t0 = time.perf_counter()
    X_tr_a = extract_track_a(train_paths)
    X_te_a = extract_track_a(test_paths)
    X_tr_b = extract_track_b_mobilenet(train_paths)
    X_te_b = extract_track_b_mobilenet(test_paths)
    print(f"Features ready in {time.perf_counter() - t0:.1f}s | Track A={X_tr_a.shape} | Track B={X_tr_b.shape}")

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    results_rows = []
    fitted_models: dict[str, tuple[object, float, np.ndarray]] = {}

    for track_name, X_tr, X_te in [
        ("Track A (Handcrafted HSV+LAB+HOG)", X_tr_a, X_te_a),
        ("Track B (Frozen MobileNetV3)", X_tr_b, X_te_b),
    ]:
        for model_name, variation, base_est in build_classical_models():
            est_cv = clone(base_est)
            oof_probs = cross_val_predict(
                est_cv, X_tr, y_trainval, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            cv_m = compute_metrics(y_trainval, oof_probs, threshold=0.50)
            tau_f1, tau_f2 = tune_threshold(y_trainval, oof_probs)

            est_full = clone(base_est).fit(X_tr, y_trainval)
            test_probs = est_full.predict_proba(X_te)[:, 1]
            te_m_05 = compute_metrics(y_test, test_probs, threshold=0.50)
            te_m_tau = compute_metrics(y_test, test_probs, threshold=tau_f1)

            key = f"{track_name} | {model_name} ({variation})"
            fitted_models[key] = (est_full, tau_f1, test_probs)

            results_rows.append(
                {
                    "track": track_name,
                    "model": model_name,
                    "variation": variation,
                    "cv10_acc": round(cv_m["accuracy"], 4),
                    "cv10_f1": round(cv_m["f1"], 4),
                    "cv10_roc_auc": round(cv_m["roc_auc"], 4),
                    "tau_star_f1": round(tau_f1, 2),
                    "tau_f2": round(tau_f2, 2),
                    "test_acc_05": round(te_m_05["accuracy"], 4),
                    "test_prec_05": round(te_m_05["precision"], 4),
                    "test_rec_05": round(te_m_05["recall"], 4),
                    "test_f1_05": round(te_m_05["f1"], 4),
                    "test_f2_05": round(te_m_05["f2"], 4),
                    "test_roc_auc": round(te_m_05["roc_auc"], 4),
                    "test_acc_tau": round(te_m_tau["accuracy"], 4),
                    "test_f1_tau": round(te_m_tau["f1"], 4),
                    "test_f2_tau": round(te_m_tau["f2"], 4),
                }
            )

    comp_df = pd.DataFrame(results_rows).sort_values(by=["test_f1_tau", "test_roc_auc"], ascending=False)
    comp_df.to_csv(RESULTS_DIR / "nb01_classical_comparison.csv", index=False)

    # Save best Track A pipeline (zero-torch Streamlit Cloud fallback)
    track_a_df = comp_df[
        (comp_df["track"].str.startswith("Track A")) & (~comp_df["model"].str.contains("Dummy"))
    ]
    best_a_row = track_a_df.iloc[0]
    best_a_key = f"{best_a_row['track']} | {best_a_row['model']} ({best_a_row['variation']})"
    best_a_pipe, best_a_tau, _ = fitted_models[best_a_key]
    joblib.dump(best_a_pipe, MODELS_DIR / "best_classical_pipeline.pkl")
    (MODELS_DIR / "classical_config.json").write_text(
        json.dumps(
            {
                "arch": f"{best_a_row['model']} ({best_a_row['variation']})",
                "track": "Track A Handcrafted",
                "threshold": float(best_a_row["tau_star_f1"]),
                "test_f1": float(best_a_row["test_f1_tau"]),
                "test_accuracy": float(best_a_row["test_acc_tau"]),
                "test_roc_auc": float(best_a_row["test_roc_auc"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_overall = comp_df.iloc[0]
    print("\n=== BEST CLASSICAL MODEL (NB01) ===")
    print(best_overall.to_dict())

    # Plot Var 1 vs Var 2 comparison
    var_df = comp_df[comp_df["variation"].str.startswith("Var ")].copy()
    fig, ax = plt.subplots(figsize=(11, 5))
    var_df["label"] = var_df["track"].str.slice(0, 7) + " - " + var_df["model"]
    sns.barplot(data=var_df, x="label", y="cv10_f1", hue="variation", ax=ax)
    ax.set_title("10-Fold CV F1: Variation 1 (Unweighted) vs Variation 2 (Class-Balanced)")
    ax.set_ylabel("10-Fold Stratified CV F1")
    ax.set_xlabel("")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "nb01_var1_vs_var2.png", dpi=150)
    plt.close(fig)

    # Confusion matrices for best Track A & best Track B models
    best_b_row = comp_df[comp_df["track"].str.startswith("Track B")].iloc[0]
    best_b_key = f"{best_b_row['track']} | {best_b_row['model']} ({best_b_row['variation']})"
    _, best_b_tau, best_b_probs = fitted_models[best_b_key]
    _, _, best_a_probs = fitted_models[best_a_key]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, title, probs, tau in [
        (axes[0], f"Best Track A: {best_a_row['model']}", best_a_probs, float(best_a_row["tau_star_f1"])),
        (axes[1], f"Best Track B: {best_b_row['model']}", best_b_probs, float(best_b_row["tau_star_f1"])),
    ]:
        cm = confusion_matrix(y_test, (probs >= tau).astype(int))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Clean", "Dusty"],
            yticklabels=["Clean", "Dusty"],
            ax=ax,
        )
        ax.set_title(f"{title}\n(tau={tau:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "nb01_confusion_matrices.png", dpi=150)
    plt.close(fig)

    upload_artifacts_to_hf(
        [
            MODELS_DIR / "best_classical_pipeline.pkl",
            MODELS_DIR / "classical_config.json",
            MODELS_DIR / "split_manifest.csv",
            RESULTS_DIR / "nb01_classical_comparison.csv",
        ],
        repo_id=HF_MODEL_REPO_ID,
        token=HF_WRITE_TOKEN,
    )
else:
    print("[NB01] CPU-only fast evaluation mode (RUN_TRAINING='auto', artifacts present).")
    comp_df = pd.read_csv(existing_csv)
    cfg_path = resolve_hf_artifact("classical_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {"threshold": 0.50}
    pipe = joblib.load(existing_pkl)
    X_te_a = extract_track_a(test_paths)
    probs = pipe.predict_proba(X_te_a)[:, 1]
    fresh_m = compute_metrics(y_test, probs, threshold=float(cfg.get("threshold", 0.50)))
    print(f"Fresh Track A hold-out evaluation: {fresh_m}")
    print(f"Logged Track A F1={cfg.get('test_f1')} | Fresh F1={fresh_m['f1']:.4f}")
    assert abs(float(cfg.get("test_f1", fresh_m["f1"])) - fresh_m["f1"]) < 0.02, "Metric parity drift!"

display_cols = ["track", "model", "variation", "cv10_f1", "test_acc_tau", "test_f1_tau", "test_f2_tau", "test_roc_auc"]
print(comp_df[display_cols].to_string(index=False))

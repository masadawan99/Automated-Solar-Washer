# %% [markdown]
# # Automated Solar Wash Sensor (`SolarWash`) — NB02: Zero-Shot CLIP, Fine-Tuned CNNs/ViT & ONNX INT8 Export
#
# **Live Web App:** `<TO BE UPDATED AFTER STREAMLIT CLOUD DEPLOYMENT>`
#
# **Course:** AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus)
# **Primary Dataset:** [`hemanthsai7/solar-panel-dust-detection`](https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection) (`Clean` = 0, `Dusty` = 1)
#
# ### Models Evaluated
# 1. **Zero-shot Vision-Language Transformer:** `openai/clip-vit-base-patch32`
# 2. **Fine-tuned CNNs (`timm`):** `mobilenetv3_large_100`, `efficientnet_b0`
# 3. **Fine-tuned Vision Transformer (`timm`):** `deit_small_patch16_224`
# 4. **Deployment Export:** Winning model exported to ONNX FP32 + ONNX INT8 (`quantize_dynamic`) with hold-out test parity verification.
#
# ### Notebook Portability & Run Mode
# - `RUN_TRAINING = "auto"`: trains on CUDA (`CUDA_VISIBLE_DEVICES=0` for clean single-T4 `fp16` training); on CPU-only machines loads saved `*.pth` weights from `./models/` or Hugging Face Hub and runs evaluation + ONNX parity checks (`< 15 min`).

# %%
# Cell 2: Standard Portable Environment Setup (CUDA_VISIBLE_DEVICES=0 before importing torch)
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Pin single GPU before importing torch to avoid Kaggle T4 x2 DataParallel crashes
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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
    "timm": "timm",
    "transformers": "transformers",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "huggingface_hub": "huggingface_hub",
    "kagglehub": "kagglehub",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
}
missing = [pip_name for mod_name, pip_name in REQUIRED_PKGS.items() if importlib.util.find_spec(mod_name) is None]
if missing:
    print(f"[{ENV_NAME}] Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

RUN_TRAINING = "auto"  # "auto" | True | False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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
HF_DATA_REPO_ID = os.environ.get("SOLARWASH_HF_DATA_REPO_ID") or (f"{HF_USER}/solarwash-data" if HF_USER else "")
HF_WRITE_TOKEN = get_secret(["HF_TOKEN_kaggle", "HF_TOKEN"], default=None)
HF_READ_TOKEN = get_secret(["HF_TOKEN_streamlitt", "HF_TOKEN_kaggle", "HF_TOKEN"], default=None)

print(f"Environment: {ENV_NAME} | Device: {DEVICE} | ROOT: {ROOT}")
print(f"HF_MODEL_REPO_ID: {HF_MODEL_REPO_ID or '(not set)'}")


# %%
# Cell 3: Data & Weights Resolvers (§3.4 Contract)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_clean_dusty_root(base_dir: Path) -> tuple[Path | None, Path | None]:
    if not base_dir.exists():
        return None, None
    clean_dirs, dusty_dirs = [], []
    for p in base_dir.rglob("*"):
        if p.is_dir():
            name = p.name.strip().lower()
            if name == "clean":
                clean_dirs.append(p)
            elif name in {"dusty", "dirty"}:
                dusty_dirs.append(p)
    if clean_dirs and dusty_dirs:
        clean_dirs.sort(key=lambda x: len(x.parts))
        dusty_dirs.sort(key=lambda x: len(x.parts))
        return clean_dirs[0], dusty_dirs[0]
    return None, None


def resolve_primary_dataset() -> tuple[Path, Path, Path]:
    for candidate in [DATA_DIR / "solar-panel-dust-detection", DATA_DIR]:
        c_dir, d_dir = find_clean_dusty_root(candidate)
        if c_dir and d_dir:
            return c_dir.parent, c_dir, d_dir

    if IS_KAGGLE:
        for sub in sorted(Path("/kaggle/input").iterdir()):
            if "solar-panel-images" in sub.name.lower():
                continue
            c_dir, d_dir = find_clean_dusty_root(sub)
            if c_dir and d_dir:
                return c_dir.parent, c_dir, d_dir

    if HF_DATA_REPO_ID:
        try:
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

    import kagglehub

    dl_path = Path(kagglehub.dataset_download("hemanthsai7/solar-panel-dust-detection"))
    c_dir, d_dir = find_clean_dusty_root(dl_path)
    if c_dir and d_dir:
        return c_dir.parent, c_dir, d_dir
    raise RuntimeError("Primary dataset Clean/Dusty folders not found.")


def resolve_hf_artifact(filename: str) -> Path | None:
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


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def load_or_build_manifest(dataset_root: Path, clean_dir: Path, dusty_dir: Path) -> pd.DataFrame:
    # Build lookup of all files under clean_dir / dusty_dir
    rel_to_abs = {}
    for folder in (clean_dir, dusty_dir):
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel = str(p.relative_to(dataset_root)).replace("\\", "/")
                rel_to_abs[rel] = str(p)

    manifest_path = resolve_hf_artifact("split_manifest.csv")
    if manifest_path and manifest_path.exists():
        df = pd.read_csv(manifest_path)
        df["abs_path"] = df["rel_path"].map(rel_to_abs)
        if not df["abs_path"].isna().any():
            print(f"[Split] Loaded shared split_manifest.csv ({len(df)} rows).")
            return df

    # Deterministic dedup + 80/20 split fallback (identical logic to NB01)
    rows = []
    seen_sha, kept_dhashes = set(), []
    for label, folder in [(0, clean_dir), (1, dusty_dir)]:
        for p in sorted(folder.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            try:
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                with Image.open(p) as im:
                    im.load()
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    dh = compute_dhash(im)
            except Exception:
                continue
            if sha in seen_sha:
                continue
            if any((dh ^ prev).bit_count() <= 4 for prev in kept_dhashes):
                continue
            seen_sha.add(sha)
            kept_dhashes.append(dh)
            rel = str(p.relative_to(dataset_root)).replace("\\", "/")
            rows.append(
                {
                    "rel_path": rel,
                    "abs_path": str(p),
                    "label": label,
                    "class_name": "Clean" if label == 0 else "Dusty",
                    "sha256": sha,
                    "dhash": f"{dh:016x}",
                }
            )
    df = pd.DataFrame(rows)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    _, test_idx = next(sss.split(df, df["label"]))
    df["split"] = "trainval"
    df.loc[test_idx, "split"] = "test"
    df[["rel_path", "label", "class_name", "split", "sha256", "dhash"]].to_csv(
        MODELS_DIR / "split_manifest.csv", index=False
    )
    return df


DATASET_ROOT, CLEAN_DIR, DUSTY_DIR = resolve_primary_dataset()
manifest_df = load_or_build_manifest(DATASET_ROOT, CLEAN_DIR, DUSTY_DIR)

trainval_df = manifest_df[manifest_df["split"] == "trainval"].reset_index(drop=True)
test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)

sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
tr_idx, val_idx = next(sss_val.split(trainval_df, trainval_df["label"]))
train_df = trainval_df.iloc[tr_idx].reset_index(drop=True)
val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

print(f"Splits -> Train: {len(train_df)} | Val: {len(val_df)} | Hold-out Test: {len(test_df)}")


# %%
# Cell 4: Datasets, Safe Train Augmentations & Metric Helpers
class SolarDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: T.Compose) -> None:
        self.paths = df["abs_path"].tolist()
        self.labels = df["label"].to_numpy(dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = self.transform(im)
        return x, int(self.labels[idx])


# Strictly NO heavy hue/saturation jitter so brown dust cues remain intact
train_tf = T.Compose(
    [
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)
eval_tf = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

train_loader = DataLoader(SolarDataset(train_df, train_tf), batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(SolarDataset(val_df, eval_tf), batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(SolarDataset(test_df, eval_tf), batch_size=32, shuffle=False, num_workers=2)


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
    f1s = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in grid]
    f2s = [fbeta_score(y_true, (probs >= t).astype(int), beta=2.0, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))]), float(grid[int(np.argmax(f2s))])


@torch.no_grad()
def predict_torch_model(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


# %%
# Cell 5: Zero-Shot CLIP Evaluation (No Fine-Tuning)
@torch.no_grad()
def evaluate_zero_shot_clip(df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
    model_id = "openai/clip-vit-base-patch32"
    print(f"[CLIP] Evaluating zero-shot {model_id} on {len(df)} images...")
    processor = CLIPProcessor.from_pretrained(model_id)
    clip_model = CLIPModel.from_pretrained(model_id).to(DEVICE)
    clip_model.eval()
    prompts = ["a photo of a clean solar panel", "a photo of a dusty dirty solar panel"]

    probs_list = []
    paths = df["abs_path"].tolist()
    for i in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
        inputs = processor(text=prompts, images=imgs, return_tensors="pt", padding=True).to(DEVICE)
        outputs = clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[:, 1].cpu().numpy()
        probs_list.append(probs)
    return np.concatenate(probs_list)


y_val_true = val_df["label"].to_numpy(dtype=int)
y_test_true = test_df["label"].to_numpy(dtype=int)

clip_val_probs = evaluate_zero_shot_clip(val_df)
clip_tau, clip_tau_f2 = tune_threshold(y_val_true, clip_val_probs)
clip_test_probs = evaluate_zero_shot_clip(test_df)
print(
    f"[CLIP] Test @0.50: {compute_metrics(y_test_true, clip_test_probs, 0.50)} | "
    f"@{clip_tau:.2f}: {compute_metrics(y_test_true, clip_test_probs, clip_tau)}"
)


# %%
# Cell 6: Fine-Tuning or Loading CNNs & Vision Transformer (timm)
TRAIN_SPECS = [
    ("mobilenetv3_large_100", "CNN (MobileNetV3-Large)", 8, 3e-4),
    ("efficientnet_b0", "CNN (EfficientNet-B0)", 8, 3e-4),
    ("deit_small_patch16_224", "Vision Transformer (DeiT-Small)", 10, 1e-4),
]

should_train = RUN_TRAINING is True or (RUN_TRAINING == "auto" and torch.cuda.is_available())
print(f"[NB02] Training mode active: {should_train} (RUN_TRAINING={RUN_TRAINING}, CUDA={torch.cuda.is_available()})")

comparison_rows = []
val_m_05 = compute_metrics(y_test_true, clip_test_probs, 0.50)
val_m_tau = compute_metrics(y_test_true, clip_test_probs, clip_tau)
comparison_rows.append(
    {
        "model": "openai/clip-vit-base-patch32",
        "family": "Zero-Shot VLM",
        "tau_star": round(clip_tau, 2),
        "tau_f2": round(clip_tau_f2, 2),
        "test_acc_05": round(val_m_05["accuracy"], 4),
        "test_prec_05": round(val_m_05["precision"], 4),
        "test_rec_05": round(val_m_05["recall"], 4),
        "test_f1_05": round(val_m_05["f1"], 4),
        "test_f2_05": round(val_m_05["f2"], 4),
        "test_roc_auc": round(val_m_05["roc_auc"], 4),
        "test_acc_tau": round(val_m_tau["accuracy"], 4),
        "test_f1_tau": round(val_m_tau["f1"], 4),
        "test_f2_tau": round(val_m_tau["f2"], 4),
    }
)

test_prob_store: dict[str, np.ndarray] = {"CLIP Zero-Shot": clip_test_probs}
model_val_taus: dict[str, float] = {"openai/clip-vit-base-patch32": clip_tau}


def train_or_load_timm(arch: str, epochs: int, lr: float) -> tuple[nn.Module, float, float]:
    ckpt_name = f"{arch}_best.pth"
    ckpt_path = MODELS_DIR / ckpt_name

    if not should_train:
        resolved = resolve_hf_artifact(ckpt_name)
        if resolved is None or not resolved.exists():
            raise RuntimeError(
                f"RUN_TRAINING='auto' on CPU could not find {ckpt_name} in ./models/ or HF Hub."
            )
        model = timm.create_model(arch, pretrained=False, num_classes=2).to(DEVICE)
        model.load_state_dict(torch.load(resolved, map_location=DEVICE))
        _, val_probs = predict_torch_model(model, val_loader)
        tau_f1, tau_f2 = tune_threshold(y_val_true, val_probs)
        print(f"[{arch}] Loaded saved weights from {resolved} (val tau*={tau_f1:.2f})")
        return model, tau_f1, tau_f2

    model = timm.create_model(arch, pretrained=True, num_classes=2).to(DEVICE)
    # Mild class balance weighting if dataset is imbalanced
    pos_count = int((train_df["label"] == 1).sum())
    neg_count = int((train_df["label"] == 0).sum())
    w_pos = (neg_count / max(1, pos_count)) if pos_count > 0 else 1.0
    class_weights = torch.tensor([1.0, min(3.0, max(0.33, w_pos))], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    patience, wait = 4, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(y)
        scheduler.step()

        _, val_probs = predict_torch_model(model, val_loader)
        val_m = compute_metrics(y_val_true, val_probs, threshold=0.50)
        print(
            f"[{arch}] Epoch {epoch:02d}/{epochs:02d} | loss={total_loss/len(train_df):.4f} "
            f"| val_f1={val_m['f1']:.4f} | val_auc={val_m['roc_auc']:.4f}"
        )
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            torch.save(model.state_dict(), ckpt_path)
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"[{arch}] Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    _, val_probs = predict_torch_model(model, val_loader)
    tau_f1, tau_f2 = tune_threshold(y_val_true, val_probs)
    return model, tau_f1, tau_f2


trained_models: dict[str, nn.Module] = {}
for arch, family, epochs, lr in TRAIN_SPECS:
    mdl, tau_f1, tau_f2 = train_or_load_timm(arch, epochs=epochs, lr=lr)
    trained_models[arch] = mdl
    model_val_taus[arch] = tau_f1
    _, te_probs = predict_torch_model(mdl, test_loader)
    test_prob_store[arch] = te_probs

    m05 = compute_metrics(y_test_true, te_probs, 0.50)
    mtau = compute_metrics(y_test_true, te_probs, tau_f1)
    comparison_rows.append(
        {
            "model": arch,
            "family": family,
            "tau_star": round(tau_f1, 2),
            "tau_f2": round(tau_f2, 2),
            "test_acc_05": round(m05["accuracy"], 4),
            "test_prec_05": round(m05["precision"], 4),
            "test_rec_05": round(m05["recall"], 4),
            "test_f1_05": round(m05["f1"], 4),
            "test_f2_05": round(m05["f2"], 4),
            "test_roc_auc": round(m05["roc_auc"], 4),
            "test_acc_tau": round(mtau["accuracy"], 4),
            "test_f1_tau": round(mtau["f1"], 4),
            "test_f2_tau": round(mtau["f2"], 4),
        }
    )

comp_df = pd.DataFrame(comparison_rows).sort_values(by=["test_f1_tau", "test_roc_auc"], ascending=False)
comp_df.to_csv(RESULTS_DIR / "nb02_vision_comparison.csv", index=False)
print("\n=== VISION MODELS COMPARISON (HOLD-OUT TEST) ===")
print(comp_df.to_string(index=False))

# Select winning fine-tuned architecture
ft_df = comp_df[comp_df["family"] != "Zero-Shot VLM"]
best_row = ft_df.iloc[0]
BEST_ARCH = str(best_row["model"])
BEST_TAU = float(best_row["tau_star"])
BEST_MODEL = trained_models[BEST_ARCH]
print(
    f"\n>>> WINNING MODEL: {BEST_ARCH} (Test F1@tau={best_row['test_f1_tau']:.4f}, "
    f"Acc={best_row['test_acc_tau']:.4f}, ROC-AUC={best_row['test_roc_auc']:.4f}, tau*={BEST_TAU:.2f})"
)


# %%
# Cell 7: ONNX FP32 Export + ONNX INT8 Dynamic Quantization + Parity Verification
def benchmark_onnx_session(onnx_path: Path, test_imgs_np: np.ndarray) -> tuple[np.ndarray, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    probs_all = []
    t0 = time.perf_counter()
    for i in range(0, len(test_imgs_np), 32):
        logits = sess.run(None, {inp_name: test_imgs_np[i : i + 32]})[0]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(np.clip(shifted, -40.0, 40.0))
        probs_all.append((exps / exps.sum(axis=1, keepdims=True))[:, 1])
    ms_per_img = ((time.perf_counter() - t0) * 1000.0) / max(1, len(test_imgs_np))
    return np.concatenate(probs_all), ms_per_img


# Prepare CPU numpy test batch for ONNX parity check
test_np_list = []
for p in test_df["abs_path"].tolist():
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        test_np_list.append(np.transpose(arr, (2, 0, 1)))
test_imgs_np = np.ascontiguousarray(np.stack(test_np_list, axis=0), dtype=np.float32)

fp32_path = MODELS_DIR / "solarwash_fp32.onnx"
int8_path = MODELS_DIR / "solarwash_int8.onnx"

BEST_MODEL_CPU = BEST_MODEL.to("cpu").eval()
dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
export_kwargs = {
    "export_params": True,
    "opset_version": 17,
    "do_constant_folding": True,
    "input_names": ["pixel_values"],
    "output_names": ["logits"],
    "dynamic_axes": {"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
}
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    export_kwargs["dynamo"] = False

torch.onnx.export(BEST_MODEL_CPU, dummy_input, str(fp32_path), **export_kwargs)
onnx.checker.check_model(str(fp32_path))

fp32_probs, fp32_ms = benchmark_onnx_session(fp32_path, test_imgs_np)
fp32_m = compute_metrics(y_test_true, fp32_probs, threshold=BEST_TAU)

# Quantize dynamically; for ViT/CNN try MatMul/Gemm first if full quantization shifts F1
quantize_dynamic(
    model_input=str(fp32_path),
    model_output=str(int8_path),
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul", "Gemm"] if "deit" in BEST_ARCH or "vit" in BEST_ARCH else None,
)
int8_probs, int8_ms = benchmark_onnx_session(int8_path, test_imgs_np)
int8_m = compute_metrics(y_test_true, int8_probs, threshold=BEST_TAU)

if fp32_m["f1"] - int8_m["f1"] > 0.015:
    print("[ONNX] Quantization drift > 0.015 F1; retrying MatMul-only INT8 quantization.")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    int8_probs, int8_ms = benchmark_onnx_session(int8_path, test_imgs_np)
    int8_m = compute_metrics(y_test_true, int8_probs, threshold=BEST_TAU)

fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
int8_mb = int8_path.stat().st_size / (1024 * 1024)
max_prob_diff = float(np.max(np.abs(fp32_probs - int8_probs)))

parity_df = pd.DataFrame(
    [
        {"variant": "ONNX FP32", "size_mb": round(fp32_mb, 2), "cpu_ms_per_img": round(fp32_ms, 2), **fp32_m},
        {"variant": "ONNX INT8", "size_mb": round(int8_mb, 2), "cpu_ms_per_img": round(int8_ms, 2), **int8_m},
    ]
)
print(f"\n=== ONNX FP32 vs INT8 PARITY (max |delta_p| = {max_prob_diff:.4f}) ===")
print(parity_df.to_string(index=False))

model_config = {
    "arch": BEST_ARCH,
    "input_size": 224,
    "mean": IMAGENET_MEAN,
    "std": IMAGENET_STD,
    "threshold": round(BEST_TAU, 4),
    "model_format": "onnx_int8",
    "size_mb": round(int8_mb, 2),
    "cpu_ms_per_img": round(int8_ms, 2),
    "test_metrics": {k: round(v, 4) for k, v in int8_m.items()},
}
(MODELS_DIR / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")


# %%
# Cell 8: Plots (ROC/PR Curves & FP32 vs INT8 Parity), Demo Rooftop Zip & HF Hub Upload
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, probs in test_prob_store.items():
    fpr, tpr, _ = roc_curve(y_test_true, probs)
    auc_v = roc_auc_score(y_test_true, probs)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_v:.3f})")
    prec, rec, _ = precision_recall_curve(y_test_true, probs)
    ap_v = average_precision_score(y_test_true, probs)
    axes[1].plot(rec, prec, label=f"{name} (AP={ap_v:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_title("Hold-Out Test ROC Curves")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=8)

axes[1].set_title("Hold-Out Test Precision-Recall Curves")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "nb02_roc_pr_curves.png", dpi=150)
plt.close(fig)

# FP32 vs INT8 parity chart
fig, ax = plt.subplots(figsize=(7, 4))
melt_df = parity_df.melt(id_vars=["variant"], value_vars=["accuracy", "f1", "roc_auc"], var_name="metric", value_name="score")
sns.barplot(data=melt_df, x="metric", y="score", hue="variant", ax=ax)
ax.set_ylim(0.0, 1.05)
ax.set_title(f"ONNX FP32 ({fp32_mb:.1f} MB) vs INT8 ({int8_mb:.1f} MB) Parity")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "nb02_fp32_vs_int8_parity.png", dpi=150)
plt.close(fig)

# Package 8 hold-out test sample images (4 Clean + 4 Dusty) into demo_rooftop.zip
demo_zip = MODELS_DIR / "demo_rooftop.zip"
clean_samples = test_df[test_df["label"] == 0].head(4)
dusty_samples = test_df[test_df["label"] == 1].head(4)
with zipfile.ZipFile(demo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for prefix, subset in [("clean", clean_samples), ("dusty", dusty_samples)]:
        for i, row in enumerate(subset.to_dict("records"), start=1):
            with Image.open(row["abs_path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((640, 640), Image.Resampling.LANCZOS)
                import io

                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82)
                zf.writestr(f"demo_{prefix}_{i:02d}.jpg", buf.getvalue())
print(f"Created {demo_zip} ({demo_zip.stat().st_size / 1024:.1f} KB)")

artifacts_to_push = [
    int8_path,
    MODELS_DIR / "model_config.json",
    MODELS_DIR / "split_manifest.csv",
    demo_zip,
    RESULTS_DIR / "nb02_vision_comparison.csv",
    *[MODELS_DIR / f"{arch}_best.pth" for arch, _, _, _ in TRAIN_SPECS],
]
upload_artifacts_to_hf(artifacts_to_push, repo_id=HF_MODEL_REPO_ID, token=HF_WRITE_TOKEN)

# Final parity check against shipped CSV
shipped_df = pd.read_csv(RESULTS_DIR / "nb02_vision_comparison.csv")
logged_row = shipped_df[shipped_df["model"] == BEST_ARCH].iloc[0]
assert abs(float(logged_row["test_f1_tau"]) - int8_m["f1"]) < 0.02, "INT8 parity drift exceeded 0.02!"
print("[NB02] Parity check PASSED.")

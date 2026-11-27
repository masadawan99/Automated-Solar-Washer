# Automated Solar Wash Sensor (`SolarWash`) — Agent Execution Plan

> **How to use this document:** Drop this `plan.md` into the root of a **brand-new, empty Git repository** and hand it to your coding agent as its master specification and phase-wise runbook.
> The agent MUST work phase-by-phase, run every verification check before moving on, and pause at every **`[HUMAN CHECKPOINT]`** to ask the user for required inputs, credentials, or Kaggle/browser actions.

---

## 1. Mission, Course Rubric & Hard Constraints

| Item | Specification |
| --- | --- |
| **Project Title** | **Automated Solar Wash Sensor (`SolarWash`)** — Wash vs. No-Wash Solar Panel Inspection & Cleaning Decision Assistant |
| **Course** | AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus, Fall 2026 — Dr. Rao Muhammad Adeel Nawab) |
| **Deadline** | **Sunday, November 29, 2026 at 23:59** (5%/day late penalty; 0 marks after 3 days) |
| **Core Problem** | Rooftop and commercial solar owners in dusty climates (e.g., Lahore/Pakistan) lose 15–30% daily generation from dust accumulation, yet over-washing wastes water, labor, and risks panel wear. `SolarWash` takes single or batch rooftop panel photos (or camera captures), predicts per-panel soiling probability, highlights dust zones visually, renders an array-level **Wash Now / Spot-Clean / Wait** decision with an instant sensitivity slider, and exports a downloadable **Cleaning Inspection Report (CSV + PDF)**. |
| **Unstructured Data** | **Images** (RGB solar panel photos) — binary classification (`Clean` = 0, `Dusty / Wash Needed` = 1) |
| **Primary Dataset (Full)** | Kaggle [`hemanthsai7/solar-panel-dust-detection`](https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection) (`Clean` vs. `Dusty`, full dataset used after exact/near-duplicate cleaning) |
| **External Eval Dataset (Bonus)** | Kaggle [`pythonafroz/solar-panel-images`](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images) (`Clean` & `Dusty` folders only) used strictly as an **unseen cross-dataset generalization benchmark** (NB03) |
| **Training Compute** | Kaggle Notebooks — CPU (NB01) & GPU T4 x2 with `CUDA_VISIBLE_DEVICES=0` (NB02) |
| **Deployment Target** | **Streamlit Community Cloud (`share.streamlit.io`)** — $0 budget, CPU-only, **Python 3.12**, **ZERO `torch` in `requirements.txt`**, peak RAM `< 450 MB` |
| **Model Hosting** | **Hugging Face Hub** model repo (`<HF_USER>/solarwash-models`), downloaded once at startup via `@st.cache_resource` |
| **Deployment Strategy (Important)** | Deploy from a **public GitHub repo** on the user's own Streamlit Community Cloud account (free unlimited public apps). The Hugging Face model repo (`<HF_USER>/solarwash-models`) is **public** (no token needed to read); `HF_TOKEN` (Write) is only used inside notebooks to upload weights and is never required to run the app or notebooks. **Phase 5** includes a strict local **Streamlit Cloud-parity smoke test** before pushing. |
| **Notebook Portability (Critical)** | Every notebook (`01`, `02`, `03`) must run top-to-bottom unmodified on **Local (Windows/Linux, CPU-only), Google Colab (CPU or T4), or Kaggle (CPU or T4)** because the instructor may re-run them in any of those environments (see **§3.4**). |
| **Public Data Mirror** | Public Hugging Face dataset repo (`<HF_USER>/solarwash-data`) holding both datasets (full primary dataset + only `Clean`/`Dusty` folders of `pythonafroz/solar-panel-images`) plus `split_manifest.csv`. The agent must first verify both Kaggle dataset licenses permit redistribution; if either forbids redistribution, fall back to `kagglehub.dataset_download` for that dataset (and print a clear message if Kaggle login is required). |
| **Originality Rule** | This repository must be completely original in architecture, module names, UI styling, and prose—never copy code or text from any other student's Assignment 4 project. |

### Course Rubric Checklist (All 5 Items Mandatory)
1. **Unstructured data problem:** Solar panel RGB image classification (`Clean` vs. `Dusty`).
2. **Full dataset:** Download and use the full `hemanthsai7/solar-panel-dust-detection` dataset (after documented deduplication to prevent train/test leakage).
3. **Techniques applied:** Feature extraction (handcrafted Color/HOG + frozen CNN embeddings), Pre-trained Zero-Shot Vision-Language Transformer (`CLIP`), and Fine-tuned CNNs + Vision Transformer (`DeiT` / `ViT`).
4. **Apply, evaluate & compare:** 10-fold Stratified CV for Classical ML (Variation 1 unweighted vs. Variation 2 balanced + `DummyClassifier`) and stratified train/val/test comparison for Pre-trained/Fine-tuned Vision models; report Accuracy, Precision, Recall, F1, F2, and ROC-AUC, and explicitly name the best model.
5. **Cloud deployment & submission:** Deployed public `*.streamlit.app` URL placed at the **very top markdown cell** of the main Jupyter notebook(s); upload code, dataset, and trained model files (`.onnx` + `.pkl`) to Google Classroom.

---

## 2. System Architecture & Product Contract

### 2.1 Data Flow

```mermaid
flowchart TD
    A["Streamlit UI (Single Photo, Batch Upload, ZIP, Phone Camera, or Demo Rooftop)"] --> B["Validate & Normalize RGB Images (PIL, max 30 images/batch, max 10 MB/image)"]
    B --> C["Compute Batch SHA-256 Hash"]
    C --> D{"batch_hash in st.session_state?"}
    D -- Yes --> I["Reuse Cached Raw Panel Scores (Zero Re-Inference)"]
    D -- No --> E["Resize 224x224 + ImageNet Normalize (NumPy)"]
    E --> F["ONNX Runtime INT8 Vision Model (or joblib Classical Fallback)"]
    F --> G["Per-Panel Soiling Probability p_dust in [0, 1]"]
    G --> H["Optional Lightweight Patch-Occlusion Dust Heatmap (On Demand / Flagged Panels)"]
    H --> I
    J["Sensitivity Slider τ (default = val-tuned τ* from model_config.json) + Array Policy"] --> K["Instant Re-Decision: WASH if p_dust >= τ else NO WASH"]
    I --> K
    K --> L["Array Decision Engine: WASH ARRAY NOW / SPOT-CLEAN / WAIT + Optional ROI Estimator"]
    L --> M["Outputs: Verdict Banner, Annotated Panel Gallery, Dust Heatmap, Metrics Table, CSV & PDF Report Download"]
```

### 2.2 Core Design Principles
- **Zero PyTorch in Cloud Runtime:** Export the winning vision model to **ONNX INT8** (`onnxruntime` + `pillow` + `numpy` only). Expected model size: **~10–30 MB** (MobileNetV3/EfficientNet/Swin-tiny) or **~25 MB** (DeiT-small INT8). Expected container peak RAM: **~200–350 MB** (well inside Streamlit Cloud's ~1 GB practical ceiling).
- **Instant Threshold Re-Evaluation:** Store `list[PanelInference]` in `st.session_state` keyed by `batch_hash`. Moving the cleaning sensitivity slider (`Water-Saver Mode` ↔ `Balanced τ*` ↔ `Max-Output Mode`) re-runs only `evaluate_array(...)` in **< 5 ms** without re-running ONNX inference.
- **Zero-PyTorch Visual Dust Heatmap:** Provide an on-demand lightweight **4×4 or 6×6 patch-occlusion sensitivity map** using the same ONNX session (16–36 small batched forward passes take ~0.4–1.0 s on CPU for a selected panel) blended onto the original photo so the user sees *where* dust is concentrated—without needing PyTorch or Grad-CAM dependencies in deployment.
- **Array-Level Decision Logic (Solving the Real Problem):**
  - Per panel: `needs_wash = (p_dust >= threshold)`.
  - Array verdict:
    - `dusty_ratio >= 0.40` (or single panel flagged) → 🔴 **WASH RECOMMENDED NOW**
    - `0 < dusty_ratio < 0.40` (multi-panel batch) → 🟡 **SPOT-CLEAN FLAGGED PANELS**
    - `dusty_ratio == 0.0` → 🟢 **NO WASH NEEDED — SAVE WATER**
  - **Sidebar Economics / PKR Savings Calculator (Required — Never Cut):** User enters **Array Size (kW)**, **Electricity Tariff (PKR/kWh, default `60`)**, **Wash Cost (PKR, default `2000`)**, **Peak Sun Hours/day (default `4.5`, user-editable)**, and **Assumed Soiling Loss % (default `15%`, user-editable)**. App outputs **Est. Daily kWh Lost**, **Est. Daily PKR Lost**, and **Payback Days (`wash_cost / daily_pkr_lost`)**, all clearly labeled as engineering estimates, with unit tests covering edge cases in `tests/test_decision.py`.
- **Privacy & Ephemeral Handling:** Uploaded/captured photos are processed purely in RAM (`io.BytesIO`), never persisted to disk, and cleared when a new batch is uploaded (stated visibly in the UI).

### 2.3 Internal API Contract (`solarwash/schemas.py`)

```python
from dataclasses import dataclass

@dataclass
class PanelInference:
    panel_id: str          # e.g., "Panel-01 (rooftop_a.jpg)"
    filename: str
    width: int
    height: int
    p_dust: float          # Probability of Dusty / Wash Needed in [0.0, 1.0]
    inference_ms: float
    thumbnail_bytes: bytes # JPEG bytes (max 480px) for fast UI & PDF rendering

@dataclass
class PanelDecision:
    panel_id: str
    filename: str
    p_dust: float
    needs_wash: bool
    severity: str          # "HEAVY_DUST" (>=0.80) | "MODERATE_DUST" (>=τ) | "BORDERLINE" (>=τ-0.10) | "CLEAN"
    action: str            # "Wash Panel" | "Inspect / Monitor" | "No Action"

@dataclass
class ArrayAuditResult:
    batch_hash: str
    total_panels: int
    wash_count: int
    clean_count: int
    dusty_ratio: float
    avg_soiling_prob: float
    threshold_used: float
    array_verdict: str     # "WASH_NOW" | "SPOT_CLEAN" | "WAIT"
    verdict_summary: str
    panel_decisions: list[PanelDecision]
    economics: dict | None # Optional payback_days, est_daily_loss_pkr, est_daily_loss_kwh
```

---

## 3. ML Experiments & Evaluation Specification

### 3.1 Data Hygiene & Split Protocol (Zero Leakage)
1. **Recursive Folder Discovery:** Scan the attached Kaggle dataset recursively for folders matching `clean` / `dusty` (case-insensitive); log exact raw image counts, unreadable/corrupt files dropped, and image resolution distributions.
2. **Exact + Near-Duplicate Removal:** Compute SHA-256 (exact) and 64-bit perceptual hash (`dHash` via Pillow, Hamming distance `<= 4`) across the entire dataset **before splitting**. Remove duplicates (especially cross-class collisions) and log exact pre/post counts.
3. **Master Stratified Split (`seed=42`):**
   - Split cleaned full dataset into **80% Train-Val** and **20% Hold-out Test** (`StratifiedShuffleSplit`, `random_state=42`). Save `split_manifest.csv` (`rel_path,label,split`) so **NB01 and NB02 evaluate on the exact same 20% hold-out test set**!
   - **NB01 (Classical ML):** Runs **10-fold Stratified CV** on the 80% Train-Val set (plus refits on full 80% Train-Val and scores on the 20% Test set).
   - **NB02 (Deep Learning / Transformers):** Splits the 80% Train-Val into **85/15 Train/Val** (68% / 12% / 20% overall) with data augmentation applied **strictly to the training split only** (`RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter(brightness=0.15, contrast=0.15)` — *avoid heavy saturation/hue shifts that could disguise brown dust as clean blue glass!*).

### 3.2 Metrics & Threshold Policy
- Report **Accuracy** (rubric requirement), **Precision**, **Recall**, **F1**, **F2** (recall-weighted for Dusty class), and **ROC-AUC** for every model.
- Include **`DummyClassifier(strategy="most_frequent")`** to demonstrate the Accuracy Trap on any class imbalance.
- Tune default deployment threshold **`τ*`** on out-of-fold CV probabilities (NB01) and the validation split (NB02) maximizing **F1** (and report **F2** as well so the user understands the water-saving vs. energy-saving trade-off). Save `τ*` in `model_config.json`.
- **Explicitly name the single best model** with justification (accuracy + F1 + ONNX CPU latency/size).

### 3.3 Notebooks Matrix

| Notebook (authored as Jupytext `.py` → `.ipynb`) | Compute | Models & Variations | Artifacts Exported |
| --- | --- | --- | --- |
| `notebooks/01_classical_cv.ipynb` | Kaggle CPU or T4 | **Baselines:** `DummyClassifier`. **Track A (Handcrafted Features):** HSV+LAB color histograms + brightness/contrast stats + HOG texture. **Track B (Pre-trained Feature Extractor):** Frozen `MobileNetV3-Large` embeddings (`torchvision`). **Classifiers (10-fold Stratified CV):** `LogisticRegression`, `Calibrated LinearSVC`, `GaussianNB`, `KNeighborsClassifier`, `RandomForestClassifier`. Compare **Variation 1 (Unweighted)** vs. **Variation 2 (`class_weight='balanced'`)** on LR, LinearSVC, RF. | `docs/results/nb01_classical_comparison.csv`, Var 1 vs. Var 2 bar chart, confusion matrices, `split_manifest.csv`, `best_classical_pipeline.pkl` + `classical_config.json` pushed to HF Hub |
| `notebooks/02_vision_transformers_onnx.ipynb` | Kaggle GPU T4 (`CUDA_VISIBLE_DEVICES=0`) | **Zero-shot (no fine-tuning):** `openai/clip-vit-base-patch32` (`"a photo of a clean solar panel"` vs. `"a photo of a dusty dirty solar panel"`). **Fine-tuned CNNs (`timm`):** `mobilenetv3_large_100`, `efficientnet_b0`. **Fine-tuned Vision Transformer (`timm`/HF):** `deit_small_patch16_224` (and `vit_base_patch16_224` if time allows). Export best model to **ONNX FP32** and **ONNX INT8** (`quantize_dynamic`); verify FP32 vs. INT8 parity on hold-out test set. | `docs/results/nb02_vision_comparison.csv`, ROC/PR curves, FP32 vs. INT8 parity table, `solarwash_int8.onnx` + `model_config.json` pushed to HF Hub |
| `notebooks/03_cross_dataset_eval.ipynb` | Local CPU or Kaggle CPU (Bonus — not a rubric requirement) | Evaluates the exact deployed `solarwash_int8.onnx` runtime via **inline ONNX runtime code (self-contained, no `import solarwash`)** on unseen `Clean` + `Dusty` photos from `pythonafroz/solar-panel-images`. **Mandatory dedup step:** before scoring, remove any external image whose SHA-256 or dHash (Hamming `<= 4`) matches any image in the main dataset (train + val + test), log the removed count, and evaluate only on the remaining unique images. Benchmarks CPU inference speed & peak RAM. | `docs/results/nb03_cross_dataset_eval.csv`, dedup log, failure-case summary (glare, angle, shadow, bird-drops) |

### 3.4 Notebook Portability Contract (Local CPU / Google Colab / Kaggle)
Every notebook (`01`, `02`, `03`) MUST satisfy all rules below so the instructor can re-run them top-to-bottom without edits on any machine:
1. **Cell 1 & Cell 2 Standard Header:**
   - **Cell 1 (Markdown):** Live Streamlit Cloud URL (`**Live Web App:** https://<app>.streamlit.app`), project summary, and quick run mode note.
   - **Cell 2 (Environment Setup):** Detect runtime (`IS_KAGGLE = os.path.exists('/kaggle/input')`, `IS_COLAB = 'google.colab' in sys.modules`, else `LOCAL`). Check and `pip install` **only missing packages** from `requirements-notebooks.txt` (with an inline fallback package list in the cell if run standalone in Colab). **Never pin or reinstall `torch`** (Colab/Kaggle ship pre-installed `torch`, and pinning triggers a ~2 GB reinstall).
2. **Data Resolver Order:** Resolve dataset paths relative to a detected `ROOT` (`/kaggle/working`, `/content`, or repo root):
   - `./data/<dataset>/` (shipped in the Classroom zip) →
   - `/kaggle/input/...` (recursive search for `clean`/`dusty` folders) →
   - `huggingface_hub.snapshot_download(repo_id="<HF_USER>/solarwash-data", repo_type="dataset")` (public mirror, zero login) →
   - `kagglehub.dataset_download(...)` fallback (if license prevents mirroring; print clear message if Kaggle credentials are required).
3. **Weights Resolver Order:** Look in `./models/` first (shipped in Classroom zip), then download from the public `<HF_USER>/solarwash-models` HF Hub repo.
4. **`RUN_TRAINING = "auto"` Mode:**
   - `"auto"` (default): train from scratch only when `torch.cuda.is_available()` is `True` (Kaggle T4 / Colab T4); on CPU-only machines, load the submitted trained weights (`models/*.pth` for every fine-tuned model + `solarwash_int8.onnx` / `best_classical_pipeline.pkl`) and re-run evaluation + comparison tables only. Users can still force `RUN_TRAINING = True` or `False`.
5. **Self-Contained Execution:** Notebooks must **never** `import solarwash` (in Colab a `.ipynb` is often opened standalone without the repo). NB03 inlines its own image preprocessing (resize `224x224`, ImageNet `mean`/`std` read from `model_config.json`) and `onnxruntime` inference.
6. **Guarded HF Hub Uploads:** Only attempt `HfApi().upload_file(...)` if a Write `HF_TOKEN` is found (Kaggle Secrets, Colab `userdata`, or env var), wrapped in `try/except` with a clean skipped-upload message when absent. Always save all trained weights and CSV/PNG outputs locally under `./models/` and `./docs/results/` (or `/kaggle/working/` on Kaggle).
7. **Reproducibility & Parity Check:** Fix all random seeds (`42`), ship `split_manifest.csv` and always reuse it when present, and end every notebook with a verification cell that compares freshly computed metrics against the shipped `docs/results/*.csv` and prints any deltas.
8. **CPU Runtime Budget:** In default `RUN_TRAINING = "auto"` on a plain laptop CPU, **each notebook must finish in under 15 minutes** (CLIP zero-shot + test evaluation are CPU-feasible; in NB01, `MobileNetV3` frozen embedding extraction must run batched inside `torch.no_grad()`).
9. **Relative Path Discipline:** All file reads/writes must resolve against `ROOT` (auto-detected from `cwd` / repo root), with zero hardcoded user paths.

---

## 4. Target Repository Structure

```text
solar-wash-sensor/
├── plan.md                             # This execution plan
├── README.md                           # Setup, architecture, results summary, deployment guide
├── app.py                              # Streamlit Cloud entry point
├── requirements.txt                    # Streamlit Cloud runtime ONLY (ZERO torch!)
├── requirements-dev.txt                # Local dev/test deps (pytest, jupytext, psutil, etc.)
├── requirements-notebooks.txt          # Notebook deps (torch, torchvision, timm, transformers, onnx, kagglehub, etc.)
├── pyproject.toml                      # pytest & ruff/lint configuration
├── .env.example                        # HF_REPO_ID, HF_TOKEN template for local runs
├── .gitignore                          # Excludes .venv*, .env, data/, models/, *.onnx, *.pkl, *.pth, __pycache__
├── .streamlit/
│   └── config.toml                     # maxUploadSize=25, solar theme, headless=true
├── solarwash/                          # Modular, pure-Python + ONNX runtime package
│   ├── __init__.py
│   ├── schemas.py                      # PanelInference, PanelDecision, ArrayAuditResult dataclasses
│   ├── io_utils.py                     # Image/ZIP loading, validation, RGB normalization, SHA-256
│   ├── features.py                     # Handcrafted HSV/LAB/HOG extractor (shared with classical fallback)
│   ├── inference.py                    # ONNX INT8 runtime + HF Hub loader + joblib fallback
│   ├── heatmap.py                      # Zero-PyTorch patch-occlusion dust-zone heatmap overlay
│   ├── decision.py                     # Instant threshold re-evaluation, array verdict, ROI estimator
│   ├── report.py                       # CSV & formatted PDF Cleaning Inspection Report (fpdf2)
│   └── pipeline.py                     # High-level analyze_batch() and evaluate_array() orchestration
├── assets/
│   └── demo_rooftop/                   # 6–8 lightweight sample solar photos (clean + dusty) for 1-click demo
├── notebooks/
│   ├── 01_classical_cv.py / .ipynb     # Top markdown cell MUST hold live Streamlit Cloud URL!
│   ├── 02_vision_transformers_onnx.py / .ipynb
│   └── 03_cross_dataset_eval.py / .ipynb
├── scripts/
│   ├── smoke_test_cloud_parity.py      # Automated RAM (<450 MB), latency, secrets & PDF/CSV check
│   ├── build_demo_pack.py              # Resizes sample test images into assets/demo_rooftop/
│   └── upload_data_mirror.py           # Checks licenses & uploads datasets + split_manifest.csv to public HF dataset repo
├── data/                               # Git-ignored locally, but SHIPPED in Classroom zip (main + Clean/Dusty external)
├── models/                             # Git-ignored locally, but SHIPPED in Classroom zip (*.pth, solarwash_int8.onnx, model_config.json, *.pkl)
├── docs/
│   └── results/                        # Saved CSV tables & PNG plots for report/slides
└── tests/
    ├── test_io_utils.py
    ├── test_decision.py
    ├── test_heatmap_and_report.py
    └── test_pipeline.py
```

### Runtime `requirements.txt` (Strictly NO `torch`, NO `timm`, NO `transformers`)
```text
streamlit>=1.50.0
onnxruntime>=1.19.0
huggingface_hub>=0.25.0
pillow>=10.4.0
numpy>=1.26.0
pandas>=2.2.0
scikit-learn>=1.5.0
joblib>=1.4.0
fpdf2>=2.7.9
```
*(Note: Keep `opencv-python` OUT of `requirements.txt` to avoid Linux `libGL.so` errors on Streamlit Cloud; use `Pillow` + `NumPy` for all image resizing, normalization, and heatmap alpha-blending!)*

---

## 5. Phase-by-Phase Execution Playbook

> **Agent Operating Rules:**
> 1. Execute one phase at a time in order.
> 2. Never skip a `[VERIFICATION]` step.
> 3. Whenever a **`[HUMAN CHECKPOINT]`** is reached, summarize what was completed, list the exact actions/inputs needed from the user, and wait for confirmation before proceeding.
> 4. Author all notebooks in Jupytext percent-format `.py` files first and regenerate `.ipynb` with `jupytext --to ipynb`.

---

### Phase 0 — Kickoff, Clarification & Repo Scaffolding
**Goal:** Confirm user accounts/environment and create a clean Python 3.12 repo skeleton.

- **`[HUMAN CHECKPOINT 0 — Ask User First]`**
  Ask the user to confirm:
  1. **Deployment account & public repo:** Confirm deploying from a **public GitHub repo on your own Streamlit Community Cloud account** (selected default — free unlimited public apps) and provide the GitHub repo URL/name once created.
  2. **Hugging Face Hub repos & token:** Confirm your HF username and create two **public** HF repos (`<HF_USER>/solarwash-models` and `<HF_USER>/solarwash-data`) plus one **Write token** (used only during training/mirroring to upload artifacts; readers need no token).
  3. **Python 3.12 availability:** Confirm whether Python 3.12 is installed locally (`py -3.12 --version` on Windows) so local testing matches Streamlit Cloud Python 3.12.
- **`[AGENT TASKS]`**
  1. Initialize Git (if not already initialized) and create `.gitignore`, `pyproject.toml`, `.env.example`, `requirements.txt`, `requirements-dev.txt`, and `.streamlit/config.toml`.
  2. Create local Python 3.12 `.venv` and install `requirements.txt` + `requirements-dev.txt`.
  3. Create empty directory structure (`solarwash/`, `notebooks/`, `scripts/`, `tests/`, `docs/results/`, `assets/demo_rooftop/`).
- **`[VERIFICATION]`**
  - Run `.venv` python version check (`3.12.x`) and `pip list` confirming `torch` is NOT in `requirements.txt`.

---

### Phase 1 — Core Runtime Package (`solarwash/`) & Unit Tests
**Goal:** Build and test the complete inference, heatmap, decision, and PDF/CSV reporting backend using a clean mockable interface *before* waiting on Kaggle training.

- **`[AGENT TASKS]`**
  1. Implement `solarwash/schemas.py` with the dataclasses from §2.3.
  2. Implement `solarwash/io_utils.py`:
     - Accept uploaded images (`jpg`, `jpeg`, `png`, `webp`) and `.zip` archives (safe extraction in memory, ignoring `__MACOSX`/hidden files, cap at 30 images per batch, 10 MB per image).
     - Auto-apply EXIF orientation (`ImageOps.exif_transpose`), convert to `RGB`, compute batch SHA-256, and preprocess to `(1, 3, 224, 224)` `float32` using mean/std loaded from `model_config.json`.
  3. Implement `solarwash/inference.py`:
     - `SolarWashDetector` class supporting: (a) **ONNX INT8** (`onnxruntime.InferenceSession` with `CPUExecutionProvider`, `intra_op_num_threads=2`), (b) **`joblib` classical fallback**, and (c) optional local model directory override (`LOCAL_MODEL_DIR` env var) for offline testing.
     - Automatically fetches `solarwash_int8.onnx` and `model_config.json` from Hugging Face Hub using `HF_REPO_ID` and optional `HF_TOKEN` (supports both public & private HF repos, reading `st.secrets` or `.env`).
     - Exposes `predict_proba(rgb_pil_image) -> float`, `predict_batch(pil_images) -> list[float]`, and `default_threshold: float`.
  4. Implement `solarwash/heatmap.py`:
     - Pure Pillow + NumPy **patch-occlusion dust sensitivity map** (`grid_size=5` → 25 occluded copies scored in 1 batched ONNX call!).
     - Measures drop in `p_dust` when each patch is masked with the image's mean color, upsamples smoothly via bicubic interpolation, applies a yellow-to-red translucent colormap (pure NumPy, zero OpenCV/matplotlib dependency needed at runtime), and alpha-blends onto the panel photo.
  5. Implement `solarwash/decision.py`:
     - Pure deterministic `evaluate_array(inferences, threshold, economics_cfg=None) -> ArrayAuditResult`.
     - Computes `WASH_NOW`, `SPOT_CLEAN`, or `WAIT`, per-panel severity tiers, and transparent rule-of-thumb payback days when economics inputs are provided.
  6. Implement `solarwash/report.py`:
     - `build_csv_bytes(audit: ArrayAuditResult) -> bytes`
     - `build_pdf_bytes(audit: ArrayAuditResult, inferences: list[PanelInference]) -> bytes` using `fpdf2` (includes header, summary KPIs, verdict banner, economics table if enabled, per-panel table with thumbnails, and clear disclaimer).
  7. Implement `solarwash/pipeline.py` wiring `analyze_batch(...)` and `evaluate_array(...)`.
  8. Write comprehensive unit tests (`tests/test_io_utils.py`, `tests/test_decision.py`, `tests/test_heatmap_and_report.py`, `tests/test_pipeline.py`) with a deterministic mock detector covering ZIP extraction, corrupt file handling, threshold re-evaluation, heatmap bounds, and valid PDF/CSV byte output.
- **`[VERIFICATION]`**
  - Run `pytest -v` — 100% pass rate before moving to Phase 2.

---

### Phase 2 — Portable Training & Export Notebooks (NB01 & NB02)
**Goal:** Author reproducible, leak-free, portable notebooks (§3.4) that run on Kaggle, Colab, and Local CPU, satisfy every Assignment 4 ML rubric item, and export quantized ONNX + `.pth` weights + classical fallback to `./models/` and Hugging Face Hub.

- **`[AGENT TASKS]`**
  1. Write `requirements-notebooks.txt` (`torch`, `torchvision`, `timm`, `transformers`, `scikit-learn`, `scikit-image`, `pillow`, `onnx`, `onnxruntime`, `huggingface_hub`, `kagglehub`, `pandas`, `matplotlib`, `seaborn`, `jupytext`, `nbconvert`, `ipykernel`).
  2. Implement the **§3.4 Notebook Portability Contract** (auto env detection, non-torch-pinning missing-package installer, `./data/` → `/kaggle/input/` → public HF dataset → `kagglehub` data resolver, `./models/` → public HF weights resolver, `RUN_TRAINING = "auto"`, guarded HF upload, `ROOT`-relative paths, and shipped-results parity check) in both NB01 and NB02.
  3. Write `notebooks/01_classical_cv.py` and convert to `.ipynb`:
     - Top markdown cell placeholder for the live Streamlit Cloud URL (`**Live Web App:** <TO BE FILLED IN PHASE 7>`).
     - Auto-discovers `hemanthsai7/solar-panel-dust-detection` via the §3.4 resolver.
     - Runs SHA-256 + `dHash` deduplication and writes `split_manifest.csv` (80/20 stratified split, `seed=42`).
     - Extracts **Track A (Handcrafted HSV+LAB+HOG)** and **Track B (Frozen MobileNetV3-Large embeddings, batched inside `torch.no_grad()`)**.
     - Runs **10-fold Stratified CV** comparing `DummyClassifier`, `LogisticRegression`, `Calibrated LinearSVC`, `GaussianNB`, `KNeighborsClassifier`, and `RandomForestClassifier` (Variation 1 unweighted vs. Variation 2 `class_weight='balanced'`).
     - Evaluates all models on the 20% hold-out test set, plots Var 1 vs. Var 2 comparison + confusion matrices, saves `docs/results/nb01_classical_comparison.csv`, tunes classical `τ*` on OOF probabilities, saves `best_classical_pipeline.pkl`, `classical_config.json`, and `split_manifest.csv` to `./models/`, and pushes to HF Hub if `HF_TOKEN` is set.
  4. Write `notebooks/02_vision_transformers_onnx.py` and convert to `.ipynb`:
     - Pins `CUDA_VISIBLE_DEVICES=0` when CUDA is available (clean single-T4 `fp16` training, zero `DataParallel` crashes); respects `RUN_TRAINING = "auto"`.
     - Loads the **exact same `split_manifest.csv`**.
     - Evaluates **Zero-shot `openai/clip-vit-base-patch32`** on the 20% test set.
     - Fine-tunes `mobilenetv3_large_100`, `efficientnet_b0`, and **`deit_small_patch16_224`** (Vision Transformer) using `timm` + cosine LR + early stopping on validation F1 (safe augmentations on train split only), saving each fine-tuned model's `.pth` weights to `./models/` (and pushing to HF Hub when `HF_TOKEN` is set) so CPU-only re-runs can load them directly.
     - Tunes `τ*` on the validation split; reports hold-out test metrics at both `0.5` and `τ*` (Accuracy, Precision, Recall, F1, F2, ROC-AUC).
     - Exports the winning model to **ONNX FP32** (`opset=17`), applies **ONNX INT8 dynamic quantization** (`quantize_dynamic`), runs an **FP32 vs. INT8 parity check** on the 20% test set, saves `solarwash_int8.onnx`, `model_config.json` (including `arch`, `input_size`, `mean`, `std`, `threshold`, `test_metrics`), and `docs/results/nb02_vision_comparison.csv` locally and pushes to HF Hub when `HF_TOKEN` is set.
     - Saves 6–8 small resized test-set sample images (4 Clean + 4 Dusty) into a downloadable `demo_rooftop.zip` output for `assets/demo_rooftop/`.
  5. Write and run `scripts/upload_data_mirror.py`: check licenses of both Kaggle datasets first; if redistribution is allowed, upload the primary dataset, `Clean`/`Dusty` folders of `pythonafroz/solar-panel-images`, and `split_manifest.csv` to `<HF_USER>/solarwash-data` (otherwise configure `kagglehub` fallback for any restricted dataset).
- **`[HUMAN CHECKPOINT 2 — Run on Kaggle & Verify Colab Portability]`**
  Provide the user exact step-by-step instructions to:
  1. Upload `notebooks/01_classical_cv.ipynb` to Kaggle, attach dataset `hemanthsai7/solar-panel-dust-detection`, enable Internet, attach Kaggle Secrets (`HF_REPO_ID`, `HF_TOKEN`), and run all cells.
  2. Upload `notebooks/02_vision_transformers_onnx.ipynb` to Kaggle (GPU T4 x2, Internet ON, same dataset & secrets) and run all cells.
  3. Download the output CSVs/plots/weights (`nb01_classical_comparison.csv`, `nb02_vision_comparison.csv`, PNG charts, `*.pth`, `solarwash_int8.onnx`, `model_config.json`, `best_classical_pipeline.pkl`, `split_manifest.csv`, `demo_rooftop.zip`) back into `docs/results/`, `models/`, and `assets/demo_rooftop/`, and confirm `<HF_USER>/solarwash-models` has all artifacts.
  4. **Portability Check (Kaggle CPU + Colab CPU):**
     - Re-run NB01 and NB02 on Kaggle with **Accelerator = None (CPU-only)** and **no Secrets** attached to confirm zero-token CPU evaluation works cleanly.
     - Open NB01 and NB02 in **Google Colab** directly from the public GitHub repo (CPU runtime, no secrets) and click **Run all**; report any errors back to the agent immediately.
- **`[VERIFICATION — Local Fresh-Venv Notebook Execution]`**
  - Create a fresh Python 3.12 venv (`.venv-nb`), install `requirements-notebooks.txt`, and execute each notebook top-to-bottom on local CPU with **no GPU and no `HF_TOKEN`** via:
    ```powershell
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_classical_cv.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_vision_transformers_onnx.ipynb
    ```
  - Assert zero errors, runtime **< 15 minutes per notebook**, and zero metric drift against `docs/results/*.csv`.

---

### Phase 3 — Streamlit Web Application (`app.py`)
**Goal:** Build a polished, responsive, mobile-friendly Streamlit app with instant threshold re-triage, visual dust heatmaps, economics estimator, and downloadable CSV + PDF reports.

- **`[AGENT TASKS]`**
  1. Populate `assets/demo_rooftop/` (using `scripts/build_demo_pack.py` on the test samples downloaded from Phase 2, keeping total folder `< 1 MB`).
  2. Build `app.py` with:
     - `@st.cache_resource` loading `SolarWashDetector` once at startup (displays active model name, INT8 status, and tuned default `τ*` in sidebar).
     - **4 input modes** via clean tabs: **Upload Photos / ZIP**, **Take Photo (`st.camera_input`)**, and **1-Click Demo Rooftop Batch** (6–8 real test-set panels so live presentations never fail!).
     - **Sidebar controls:**
       - Cleaning Sensitivity Slider (`0.05`–`0.95`, default `τ*`) with preset helper labels (`Max Output` / `Balanced τ*` / `Water Saver`).
       - Optional ROI Calculator expander (System Size kW, Tariff PKR/kWh, Wash Cost PKR).
       - Privacy note ("Photos stay in memory only and are never stored on disk or sent to third-party APIs").
     - **Main results dashboard:**
       - High-contrast **Array Verdict Banner** (`WASH ARRAY NOW` / `SPOT-CLEAN FLAGGED PANELS` / `WAIT — NO WASH NEEDED`) + KPI cards (`Panels Scanned`, `Wash Needed`, `% Dusty`, `Processing Time`).
       - Optional Economics Payback callout (clearly labeled as engineering estimate).
       - **Panel Inspection Grid** showing each photo, soiling probability bar, status badge, and an on-demand **"Inspect Dust Heatmap"** selector that renders original vs. dust-zone overlay side by side.
       - **Interactive Results Table** + **Download CSV** and **Download PDF Inspection Report** buttons.
- **`[VERIFICATION]`**
  - Launch `streamlit run app.py` locally, verify all tabs (Demo Batch, Single Upload, ZIP Upload, Slider instant update, Dust Heatmap generation, CSV + PDF downloads) work without errors or warnings.

---

### Phase 4 — Cross-Dataset Generalization Eval (NB03) & Results Consolidation
**Goal:** Measure real-world robustness on unseen rooftop photos from a *second* dataset (deduplicated against the main dataset) and compile final comparison tables for the report/slides.

- **`[AGENT TASKS]`**
  1. Write `notebooks/03_cross_dataset_eval.py` → `.ipynb` strictly following the **§3.4 Notebook Portability Contract** (self-contained inline preprocessing + `onnxruntime` inference, zero `import solarwash`, local/Kaggle/HF data & model resolution).
  2. Implement the **mandatory cross-dataset deduplication step**: hash (`SHA-256` and `dHash`, Hamming `<= 4`) all `Clean` + `Dusty` images from `pythonafroz/solar-panel-images` against all images in the primary dataset (`train + val + test`), log the removed duplicate count, and evaluate `solarwash_int8.onnx` strictly on the remaining unique images.
  3. Benchmark single-image & 10-image batch CPU latency + peak RAM.
  4. Generate a clean summary table in `README.md` and `docs/results/` combining NB01, NB02, and NB03 metrics, explicitly naming the winning model and discussing failure cases (sun glare, heavy cloud shadows, bird droppings, oblique camera angles).
- **`[VERIFICATION]`**
  - Execute `jupyter nbconvert --to notebook --execute --inplace notebooks/03_cross_dataset_eval.ipynb` inside `.venv-nb` (local CPU, no `HF_TOKEN`) and assert `< 15 min` runtime and zero errors.
  - Confirm `docs/results/` contains all CSVs and plots, and `pytest -v` still passes 100%.

---

### Phase 5 — Streamlit Cloud-Parity Verification Gate *(CRITICAL)*
**Goal:** Prove with 100% confidence that `app.py` will boot and run smoothly on Streamlit Community Cloud **before** touching the cloud host.

- **`[AGENT TASKS]`**
  1. Write `scripts/smoke_test_cloud_parity.py` that:
     - Imports `solarwash` and `app.py` dependencies and asserts **`torch`, `torchvision`, `timm`, `transformers`, and `cv2` are NOT installed** in the active environment.
     - Loads `SolarWashDetector` directly from Hugging Face Hub (simulating a cold container boot), measuring cold-start download + load time.
     - Runs inference on the full `assets/demo_rooftop/` batch + generates 1 dust heatmap + builds both CSV and PDF reports.
     - Measures **Peak RSS Memory via `psutil`** and asserts `peak_ram_mb < 450` (hard safety margin under Streamlit Cloud's ~1 GB limit) and `per_image_ms < 500`.
  2. Create a **clean, isolated Python 3.12 runtime-only venv** (`.venv-cloud`), install **ONLY** `requirements.txt` (plus `psutil` just for the check, or check via Windows `Get-Process`), and run `scripts/smoke_test_cloud_parity.py`.
  3. Test launching `streamlit run app.py` from `.venv-cloud` with `.streamlit/secrets.toml` (git-ignored!) containing `HF_REPO_ID` and `HF_TOKEN` to verify `st.secrets` resolution works identically to Streamlit Cloud.
  4. Verify `cloudflared` HTTPS fallback command (`cloudflared tunnel --url http://localhost:8501`) works for mobile camera testing if needed.
- **`[VERIFICATION]`**
  - Smoke test exits `0` with printed metrics: `Peak RAM < 450 MB`, `Zero torch imported`, `Demo batch < 3 s`, `PDF > 0 bytes`, `CSV valid`.

---

### Phase 6 — Streamlit Community Cloud Deployment & Live Test
**Goal:** Push to GitHub, deploy publicly on `share.streamlit.io`, and verify from an external device/incognito browser.

- **`[AGENT TASKS]`**
  1. Audit `git status` and `.gitignore` to guarantee **zero secrets** (`.env`, `.streamlit/secrets.toml`) and **zero huge datasets/weights** (`data/`, `*.onnx`, `*.pkl`) are tracked in Git.
  2. Commit clean codebase and push to the target GitHub repository.
- **`[HUMAN CHECKPOINT 6 — Deploy on share.streamlit.io]`**
  Guide the user step-by-step:
  1. Open <https://share.streamlit.io> → **Create app** → select the `solar-wash-sensor` GitHub repo (`main` branch, `app.py`).
  2. Click **Advanced settings** → explicitly select **Python 3.12** (Streamlit Cloud ignores `runtime.txt`).
  3. Under **Secrets**, paste:
     ```toml
     HF_REPO_ID = "<HF_USER>/solarwash-models"
     HF_TOKEN = "<your_hf_read_token>"
     ```
     *(If the HF model repo is public, `HF_TOKEN` is optional.)*
  4. Deploy and watch build logs until live.
  5. *(If deployed from a private repo on the friend's account)* Immediately open **App Settings → Sharing → set visibility to Public** so anyone with the URL can open it without logging in.
  6. Test the live `https://<app>.streamlit.app` URL in an **incognito browser** and on a **mobile phone** (test Demo Rooftop Batch, slider movement, Dust Heatmap, and PDF download).
  7. Paste the verified live `https://<app>.streamlit.app` URL back to the agent!

---

### Phase 7 — Final Packaging & Google Classroom Submission
**Goal:** Finalize notebooks with executed outputs and the live link at the very top, add `HOW_TO_RUN.md`, and prepare the exact self-contained Classroom upload bundle.

- **`[AGENT TASKS]`**
  1. Inject the verified live `https://<app>.streamlit.app` URL into the **very top markdown cell** of `notebooks/01_classical_cv.py`, `notebooks/02_vision_transformers_onnx.py`, and `notebooks/03_cross_dataset_eval.py` (and `README.md`), regenerate `.ipynb` files via `jupytext --to ipynb notebooks/*.py`, and re-execute in `.venv-nb` so every `.ipynb` is saved **with full executed outputs**.
  2. Create `HOW_TO_RUN.md` with concise 3-step instructions for re-running the notebooks on **Local CPU**, **Google Colab**, and **Kaggle**.
  3. Run a final `pytest -v` check.
  4. Generate a clean **Project Report draft** (`docs/project_report.md`) and **Slide Deck Outline** (`docs/slides_outline.md`) covering Problem, Dataset, Techniques, Model Comparison Table, Deployment, Live Demo Script (written so the friend can present effortlessly!), and Limitations/Roadmap.
  5. Assemble & verify the **Google Classroom Submission Checklist**:
     - Code (`app.py`, `solarwash/`, `requirements.txt`, `requirements-notebooks.txt`, `HOW_TO_RUN.md`, `notebooks/*.ipynb` saved **with executed outputs** and live Streamlit URL in cell #1).
     - `data/` containing both datasets (full primary `hemanthsai7/solar-panel-dust-detection` + `Clean`/`Dusty` folders only of `pythonafroz/solar-panel-images`) and `split_manifest.csv`.
     - `models/` containing trained weights (`*.pth`, `solarwash_int8.onnx`, `model_config.json`, `best_classical_pipeline.pkl`).
     - Report & presentation slides.
- **`[VERIFICATION]`**
  - Confirm cell #1 of `notebooks/01_classical_cv.ipynb` and `notebooks/02_vision_transformers_onnx.ipynb` visibly displays the working `https://<app>.streamlit.app` URL, and all `.ipynb` files contain executed cell outputs.

---

## 6. Cut-Line (If Running Low on Time Before Sun Nov 29 23:59)

Drop strictly in this order if time runs tight:
1. `vit_base_patch16_224` (keep `deit_small_patch16_224` as the Vision Transformer — smaller, faster, better on ~2.5k images anyway).
2. NB03 cross-dataset evaluation (`pythonafroz/solar-panel-images`).
3. Patch-occlusion dust heatmap overlay (keep clean annotated panel cards + confidence bars).
4. PDF report download (keep CSV report download).

**Never cut:** Deduplicated full dataset, NB01 Classical 10-fold CV comparison table (`DummyClassifier` + Var 1 vs. Var 2), NB02 Zero-shot CLIP + Fine-tuned CNN/ViT + ONNX INT8 export, **PKR savings calculator**, **Notebook portability (§3.4) + local `nbconvert` verification**, Phase 5 Cloud-parity smoke test, live public `*.streamlit.app` URL at the top of the main notebook.

---

## 7. Key Risks & Mitigations

| Risk | Mitigation |
| --- | --- |
| **Duplicate images causing inflated accuracy in Kaggle dataset** | Mandatory SHA-256 + `dHash` deduplication **before** the 80/20 split; log removed counts transparently in NB01. |
| **Instructor re-runs notebooks on local CPU, Colab, or Kaggle** | Enforce §3.4 portability contract (`RUN_TRAINING = "auto"`, `./data/` + `./models/` + public HF fallback, zero `torch` pin) and verify every notebook via local CPU `nbconvert --execute`. |
| **Private HF Hub or GitHub repo blocks instructor/Colab re-runs** | Keep GitHub repo, `<HF_USER>/solarwash-models`, and `<HF_USER>/solarwash-data` **public**; `HF_TOKEN` is used only for uploading artifacts. |
| **Cross-dataset image overlap inflates NB03 metrics** | Hash-deduplicate (`SHA-256` + `dHash`) `pythonafroz/solar-panel-images` against all splits of the primary dataset before scoring in NB03. |
| **Kaggle dataset license forbids HF mirror redistribution** | Verify dataset licenses in Phase 2 before mirroring; use `kagglehub.dataset_download` fallback for any restricted dataset with clear instructions. |
| **Streamlit Cloud 1-private-repo limit already used by another project** | Deploy from a **public GitHub repo** on the user's own account (unlimited free public apps on `share.streamlit.io`). |
| **Streamlit Cloud build failure / OOM (`libGL.so` or `torch`)** | Strictly zero `torch`, zero `timm`, zero `opencv-python` in `requirements.txt`; enforced by Phase 5 `.venv-cloud` smoke test (`< 450 MB` RAM). |
| **Color jitter augmentation breaking dust detection** | Never use hue/heavy saturation jitter during training (brown dust relies on color/contrast cues); restrict augmentation to flips, mild rotation, and slight brightness/contrast shifts. |
| **Streamlit Cloud 12-hour sleep during live demo** | Wake the URL 5 minutes before presenting; keep local `streamlit run app.py` + `cloudflared tunnel --url http://localhost:8501` ready as backup. |

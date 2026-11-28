# Automated Solar Wash Sensor (`SolarWash`) — Project Report Draft

## 1. Problem Statement & Motivation
Rooftop and commercial solar installations in dusty environments (e.g., Lahore, Pakistan) suffer 15–30% daily generation losses due to surface dust accumulation. Washing too rarely forfeits electricity yield; washing too frequently wastes water, labor, and risks abrasive micro-scratches. `SolarWash` classifies RGB solar panel photos (`Clean` vs. `Dusty`), visualizes probable soiling zones, computes an array-level **Wash Now / Spot-Clean / Wait** recommendation, and estimates PKR payback days.

## 2. Dataset & Leakage-Free Preprocessing
- **Primary Dataset:** `hemanthsai7/solar-panel-dust-detection` (`Clean` vs. `Dusty`, CC0 Public Domain). Raw scan found `2,562` images (`1,493` Clean, `1,069` Dusty, `0` corrupt; median resolution `960x960`).
- **External Benchmark:** `pythonafroz/solar-panel-images` (`Clean` and `Dusty` folders only — `383` raw images).
- **Deduplication Protocol:** Before splitting, every image is hashed with exact SHA-256 and 64-bit `dHash` (Hamming distance `<= 4`) to eliminate exact, near-duplicate, and cross-class collisions. On the primary dataset, this removed `198` exact duplicates and `157` near duplicates (including `19` cross-class collisions), leaving **`2,207` unique images** (`1,338` Clean, `869` Dusty).
- **Master Split (`split_manifest.csv`):** Stratified 80% Train-Val (`1,765` images) / 20% Hold-out Test (`442` images, `seed=42`) shared across NB01 and NB02. NB02 splits Train-Val 85/15 into `1,500` Train / `265` Val with train-only augmentations (flips, ±15° rotation, mild brightness/contrast — avoiding hue/saturation shifts that alter dust appearance).

## 3. Modeling & Evaluation Methodology
- **Classical ML (NB01):** 10-fold Stratified CV comparing `DummyClassifier` (demonstrating the accuracy trap), `LogisticRegression`, `Calibrated LinearSVC`, `GaussianNB`, `KNeighborsClassifier`, and `RandomForestClassifier` (Variation 1 unweighted vs. Variation 2 balanced) across Track A (272-dim HSV/LAB/HOG) and Track B (frozen `MobileNetV3-Large` embeddings).
- **Vision Models & ONNX INT8 (NB02):** Zero-shot `openai/clip-vit-base-patch32` vs. fine-tuned `mobilenetv3_large_100`, `efficientnet_b0`, and `deit_small_patch16_224`. Best model exported to ONNX FP32 and dynamically quantized to ONNX INT8 with hold-out parity verification.
- **Metrics:** Accuracy, Precision, Recall, F1, F2 (recall-weighted for Dusty detection), and ROC-AUC at `0.50` and validation-tuned `tau*`.

## 4. Results Summary

### 4.1 Classical ML Baselines (NB01 — 10-Fold Stratified CV & 442 Hold-Out Test)
| Track | Model | Variation | 10-Fold CV F1 | $\tau^*$ | Test Acc ($\tau^*$) | Test F1 ($\tau^*$) | Test F2 ($\tau^*$) | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Track A / B | `DummyClassifier (Majority)` | Baseline | `0.0000` | `0.15` | `60.63%` | `0.0000` | `0.0000` | `0.5000` |
| Track A (HSV+LAB+HOG) | `RandomForestClassifier` | Var 1: Unweighted | `0.6629` | `0.37` | `74.21%` | `0.6984` | `0.7333` | `0.8220` |
| Track B (Frozen MobileNetV3) | `RandomForestClassifier` | Var 1: Unweighted | `0.6416` | `0.41` | `78.51%` | `0.7368` | `0.7531` | `0.8578` |

### 4.2 Pre-Trained Zero-Shot & Fine-Tuned Vision Models (NB02 — 442 Hold-Out Test)
| Model | Family | $\tau^*$ | Test Acc (@0.50 / @$\tau^*$) | Test Prec (@0.50) | Test Rec (@0.50) | Test F1 (@0.50 / @$\tau^*$) | Test F2 (@0.50 / @$\tau^*$) | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/clip-vit-base-patch32` | Zero-Shot VLM | `0.15` | `65.84%` / `67.42%` | `84.85%` | `16.09%` | `0.2705` / `0.5765` | `0.1920` / `0.5684` | `0.7079` |
| `efficientnet_b0` | Fine-Tuned CNN | `0.84` | `76.02%` / `76.02%` | `66.83%` | `77.59%` | `0.7181` / `0.6901` | `0.7517` / `0.6829` | `0.8342` |
| `mobilenetv3_large_100` | Fine-Tuned CNN | `0.43` | `81.90%` / `81.45%` | `77.01%` | `77.01%` | `0.7701` / `0.7670` | `0.7701` / `0.7723` | `0.8631` |
| **`deit_small_patch16_224`** | **Vision Transformer** | **`0.47`** | **`85.52%` / `85.07%`** | **`83.95%`** | **`78.16%`** | **`0.8095` / `0.8047`** | **`0.7925` / `0.7907`** | **`0.9204`** |

### 4.3 ONNX FP32 vs. INT8 Quantization Parity (Winning Model: `deit_small_patch16_224`, $\tau^*=0.47$)
| Variant | Size (MB) | CPU Latency (ms/img) | Test Acc | Test Prec | Test Rec | Test F1 | Test F2 | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ONNX FP32` | `82.77` | `54.73` | `85.07%` | `82.93%` | `78.16%` | `0.8047` | `0.7907` | `0.9204` |
| **`ONNX INT8` (`solarwash_int8.onnx`)** | **`22.13`** | **`43.22`** | **`85.75%`** | **`83.23%`** | **`79.89%`** | **`0.8152`** | **`0.8053`** | **`0.9198`** |

**Winning Model Justification:** `deit_small_patch16_224` quantized to **ONNX INT8** (`solarwash_int8.onnx`) outperforms all classical, zero-shot CLIP, and CNN baselines on every primary metric (`85.75%` Accuracy, `0.8152` F1, `0.8053` F2, `0.9198` ROC-AUC), cuts artifact size by **73.3%** (`82.77 MB` -> `22.13 MB`), and reduces CPU latency by **21.0%** (`43.22 ms/img`).

### 4.4 Cross-Dataset Generalization Benchmark (NB03 — `pythonafroz/solar-panel-images`)
- **Cross-Dataset Deduplication:** Out of `383` raw `Clean`/`Dusty` images, `264` matched the primary dataset by exact SHA-256, `18` matched by near `dHash <= 4`, and `8` were internal external duplicates (`290` removed total), leaving **`93` strictly unseen unique images** (`86` Clean, `7` Dusty).
- **Zero-Shot Unseen Evaluation (`solarwash_int8.onnx` @ $\tau^*=0.47$ and `@0.50`):** Accuracy **`91.40%`**, Precision **`46.15%`**, Recall **`85.71%`**, F1 **`0.6000`**, F2 **`0.7317`**, ROC-AUC **`0.9668`**; Kaggle CPU latency `69.23 ms/img` (`679.03 ms` batch-10, `672.4 MB` process RSS including notebook overhead).
- *Note on Precision/F1 vs. ROC-AUC:* Because only `7` of the `93` deduplicated unseen images are Dusty (`7.5%` positive rate), strong ranking separation (`0.9668` ROC-AUC, `85.71%` recall = `6/7` Dusty caught) combined with `7` false positives on `86` Clean images mathematically yields `46.15%` precision and `0.6000` F1.

## 5. Cloud Deployment Architecture
- Deployed on Streamlit Community Cloud (`Python 3.12`, CPU-only, `< 450 MB` RAM) with zero `torch` or `opencv-python` dependencies.
- Model artifacts hosted publicly on Hugging Face Hub (`death-schythe/solarwash-models`) and cached with `@st.cache_resource`.
- Instant `< 5 ms` slider re-evaluation via `st.session_state`, 5×5 patch-occlusion dust heatmaps, PKR economics calculator, and CSV/PDF inspection reports.

## 6. Limitations & Future Work
- **Failure modes observed in NB03:** Strong specular sun glare, partial cloud/tree shadows, localized bird droppings, and steep oblique camera angles.
- **Roadmap:** Multi-class defect detection (cracks, bird drops, shading vs. uniform dust) and inverter telemetry integration.

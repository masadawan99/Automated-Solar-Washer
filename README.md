# Automated Solar Wash Sensor (`SolarWash`)

**Course:** AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus)
**Live Web App:** `<TO BE UPDATED AFTER STREAMLIT CLOUD DEPLOYMENT>`

`SolarWash` is an end-to-end computer-vision inspection and wash/no-wash decision assistant for rooftop and commercial solar arrays. It scores single photos, camera captures, or ZIP batches of solar panels using a quantized **ONNX INT8** model on CPU, renders visual patch-occlusion dust heatmaps without PyTorch in production, provides instant sensitivity slider re-triage (`< 5 ms`), estimates daily kWh / PKR losses and wash payback days, and exports formatted **CSV + PDF** inspection reports.

---

## Architecture

1. **Pure-Python + ONNX Runtime (`solarwash/`):** Zero `torch`, `timm`, `transformers`, or `opencv-python` in `requirements.txt` — built to run smoothly inside Streamlit Community Cloud's Python 3.12 CPU container (`< 450 MB` RAM).
2. **Data Hygiene & Zero Leakage:** SHA-256 + 64-bit `dHash` deduplication across `hemanthsai7/solar-panel-dust-detection` before creating a shared `split_manifest.csv` (`80%` Train-Val / `20%` Hold-out Test, `seed=42`).
3. **Modeling Tracks:**
   - **NB01 (`notebooks/01_classical_cv.ipynb`):** 10-fold Stratified CV across `DummyClassifier`, `LogisticRegression`, `Calibrated LinearSVC`, `GaussianNB`, `KNeighborsClassifier`, and `RandomForestClassifier` (Variation 1 unweighted vs. Variation 2 balanced) on Track A (272-dim HSV/LAB/HOG) and Track B (frozen `MobileNetV3-Large` embeddings).
   - **NB02 (`notebooks/02_vision_transformers_onnx.ipynb`):** Zero-shot `openai/clip-vit-base-patch32` + fine-tuned `mobilenetv3_large_100`, `efficientnet_b0`, and `deit_small_patch16_224` + ONNX FP32/INT8 export & parity verification.
   - **NB03 (`notebooks/03_cross_dataset_eval.ipynb`):** Unseen cross-dataset evaluation on `pythonafroz/solar-panel-images` (`Clean` & `Dusty` only) after mandatory cross-dataset hash deduplication.

---

## Model Comparison Summary

All metrics below are computed on the deduplicated dataset (`2,207` unique images after removing `198` exact SHA-256 and `157` near `dHash <= 4` duplicates including `19` cross-class collisions from `2,562` raw images) using the shared stratified 80/20 `split_manifest.csv` (`1,765` Train-Val / `442` Hold-out Test, `seed=42`).

| Stage | Model / Variant | Val/CV F1 | Test Acc | Test F1 | Test F2 | Test ROC-AUC | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NB01 | `DummyClassifier (Majority)` | `0.0000` | `60.63%` | `0.0000` | `0.0000` | `0.5000` | Accuracy trap baseline |
| NB01 | Track A `RandomForestClassifier` (Var 1) | `0.6629` | `74.21%` | `0.6984` | `0.7333` | `0.8220` | Zero-torch Streamlit fallback ($\tau^*=0.37$) |
| NB01 | Track B `RandomForestClassifier` (Var 1) | `0.6416` | `78.51%` | `0.7368` | `0.7531` | `0.8578` | Frozen MobileNetV3 features ($\tau^*=0.41$) |
| NB02 | Zero-Shot `CLIP ViT-B/32` | — | `67.42%` | `0.5765` | `0.5684` | `0.7079` | No fine-tuning ($\tau^*=0.15$; `@0.50`: Acc `65.84%`, F1 `0.2705`) |
| NB02 | `efficientnet_b0` | — | `76.02%` | `0.6901` | `0.6829` | `0.8342` | Fine-tuned CNN ($\tau^*=0.84$; `@0.50`: F1 `0.7181`) |
| NB02 | `mobilenetv3_large_100` | — | `81.45%` | `0.7670` | `0.7723` | `0.8631` | Fine-tuned CNN ($\tau^*=0.43$; `@0.50`: Acc `81.90%`, F1 `0.7701`) |
| NB02 | **`deit_small_patch16_224` (Winner, FP32)** | — | **`85.07%`** | **`0.8047`** | **`0.7907`** | **`0.9204`** | Best fine-tuned ViT ($\tau^*=0.47$; `@0.50`: Acc `85.52%`, F1 `0.8095`, `82.77 MB`, `54.73 ms/img`) |
| NB02 | **Deployed `solarwash_int8.onnx`** | — | **`85.75%`** | **`0.8152`** | **`0.8053`** | **`0.9198`** | **Winning INT8 runtime** ($\tau^*=0.47$, `22.13 MB`, `43.22 ms/img` CPU, parity passed) |
| NB03 | External Cross-Dataset Eval (`n=93`) | — | `91.40%` | `0.6000` | `0.7317` | `0.9668` | Unseen `pythonafroz` after removing 290 duplicates (`86` Clean, `7` Dusty; `69.23 ms/img`) |

**Winning Model Justification:** `deit_small_patch16_224` exported to **`solarwash_int8.onnx`** achieved the highest hold-out Test Accuracy (`85.75%`), F1 (`0.8152`), F2 (`0.8053`), and ROC-AUC (`0.9198`), while dynamic INT8 quantization shrank model size **3.74×** (`82.77 MB` -> `22.13 MB`) and sped up CPU inference by **21%** (`54.73` -> `43.22 ms/img`).

### Saved Results & Charts (`docs/results/`)
- [nb01_classical_comparison.csv](docs/results/nb01_classical_comparison.csv), [nb01_var1_vs_var2.png](docs/results/nb01_var1_vs_var2.png), [nb01_confusion_matrices.png](docs/results/nb01_confusion_matrices.png)
- [nb02_vision_comparison.csv](docs/results/nb02_vision_comparison.csv), [nb02_roc_pr_curves.png](docs/results/nb02_roc_pr_curves.png), [nb02_fp32_vs_int8_parity.png](docs/results/nb02_fp32_vs_int8_parity.png)
- [nb03_cross_dataset_eval.csv](docs/results/nb03_cross_dataset_eval.csv), [nb03_dedup_log.json](docs/results/nb03_dedup_log.json), [nb03_confusion_matrix.png](docs/results/nb03_confusion_matrix.png), [nb03_failure_cases.png](docs/results/nb03_failure_cases.png)
- Pre-trained & quantized weights are hosted publicly on Hugging Face Hub at `death-schythe/solarwash-models`.

---

## Local Setup & Testing

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\pytest.exe -v
.venv\Scripts\streamlit.exe run app.py
```

### Dataset Licensing Notes
- **`hemanthsai7/solar-panel-dust-detection`**: CC0: Public Domain (redistribution permitted; mirrored via `scripts/upload_data_mirror.py`).
- **`pythonafroz/solar-panel-images`**: Unknown/unspecified license on Kaggle (never mirrored to Hugging Face; resolved via local `./data/` or `kagglehub.dataset_download`).

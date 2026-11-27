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

> Populate the table below from `docs/results/nb01_classical_comparison.csv`, `docs/results/nb02_vision_comparison.csv`, and `docs/results/nb03_cross_dataset_eval.csv` after running the notebooks on Kaggle.

| Stage | Model / Variant | Val/CV F1 | Test Acc | Test F1 | Test F2 | Test ROC-AUC | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NB01 | `DummyClassifier (Majority)` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Accuracy trap baseline |
| NB01 | Best Track A Classical | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Zero-torch Streamlit fallback |
| NB01 | Best Track B Classical | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Frozen MobileNetV3 features |
| NB02 | Zero-Shot `CLIP ViT-B/32` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | No fine-tuning |
| NB02 | `mobilenetv3_large_100` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Fine-tuned CNN |
| NB02 | `efficientnet_b0` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Fine-tuned CNN |
| NB02 | `deit_small_patch16_224` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Fine-tuned ViT |
| NB02 | Deployed `solarwash_int8.onnx` | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Quantized ONNX CPU runtime |
| NB03 | External Cross-Dataset Eval | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | Unseen deduplicated photos |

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

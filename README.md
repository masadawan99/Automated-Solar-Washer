# Automated Solar Wash Sensor (`SolarWash`)

**Course:** AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus)  
**Student:** Abdullah Hassan (`FA24-BSE-007`)  
**Instructor:** Dr. Rao Muhammad Adeel Nawab  
**Live Web App:** `[PASTE YOUR STREAMLIT CLOUD URL HERE]`

`SolarWash` is an end-to-end computer-vision inspection and wash/no-wash decision assistant for rooftop solar arrays. It scores single photos, multi-image uploads, or ZIP batches using a quantized **ONNX INT8** Vision Transformer (`DeiT-Small`) on CPU, generates patch-occlusion dust heatmaps without PyTorch in production, supports instant sensitivity threshold tuning (`< 5 ms`), estimates daily kWh / PKR losses and wash payback days, and exports formatted **CSV + PDF** inspection reports.

---

## Architecture & Pipeline

1. **Lightweight Production App (`app.py` + `solarwash/`):** Uses `onnxruntime`, `Pillow`, `NumPy`, and `fpdf2` (zero `torch`, `timm`, `transformers`, or `opencv-python` in `requirements.txt`) for fast CPU deployment on Streamlit Community Cloud (`Python 3.12`).
2. **Leakage-Free Data Hygiene:** SHA-256 + 64-bit `dHash` (`<= 4`) deduplication across `hemanthsai7/solar-panel-dust-detection` reduces `2,562` raw images (`1,493` Clean / `1,069` Dusty) to `2,207` unique images (`1,338` Clean / `869` Dusty), split 80/20 stratified (`1,765` Train-Val / `442` Hold-out Test).
3. **Unified Experimentation (`notebooks/FA24-BSE-007.ipynb`):**
   - **Classical ML (10-Fold Stratified CV):** Compares `DummyClassifier` against `RandomForest`, `LogisticRegression`, `LinearSVC (Calibrated)`, `KNN (k=7)`, and `GaussianNB` (unweighted vs. class-balanced) on 272-dim HSV/LAB/chromaticity/HOG features.
   - **Deep Vision Models & ONNX INT8:** Evaluates zero-shot `openai/clip-vit-base-patch32` and fine-tuned `efficientnet_b0`, `mobilenetv3_large_100`, and `deit_small_patch16_224`, exporting the winner to dynamically quantized INT8 ONNX (`best_model.onnx`).

---

## Model Comparison Summary (`n = 442` Hold-Out Test)

| Model | Family | Eval Mode | Test Acc | Test F1 | Test F2 | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **`DeiT-Small` (`best_model.onnx`, INT8)** | **Quantized ViT** | **Live CPU (`22.13 MB`)** | **`86.20%`** | **`0.8201`** | **`0.8072`** | **`0.9195`** |
| `DeiT-Small` (FP32) | Fine-Tuned ViT | Kaggle T4 GPU (`82.77 MB`) | `85.07%` | `0.8047` | `0.7907` | `0.9204` |
| `MobileNetV3-Large` | Fine-Tuned CNN | Kaggle T4 GPU | `81.45%` | `0.7670` | `0.7723` | `0.8631` |
| `RandomForest` (Balanced, 272-dim) | Classical ML | Live CPU (10-Fold CV) | `73.30%` | `0.7079` | `0.7721` | `0.8159` |
| `EfficientNet-B0` | Fine-Tuned CNN | Kaggle T4 GPU | `76.02%` | `0.6901` | `0.6829` | `0.8342` |
| `CLIP ViT-B/32` | Zero-Shot VLM | Kaggle T4 GPU | `67.42%` | `0.5765` | `0.5684` | `0.7079` |
| `DummyClassifier` (Majority) | Baseline | Live CPU | `60.63%` | `0.0000` | `0.0000` | `0.5000` |

---

## Repository Structure

```text
├── app.py                      # Streamlit web application
├── solarwash/                  # Inference, feature extraction, decision engine, heatmap & PDF report modules
├── assets/demo_rooftop/        # Sample hold-out rooftop images for 1-click demo inspection
├── notebooks/FA24-BSE-007.ipynb# Unified, executed end-to-end ML notebook
├── tests/                      # Unit tests (decision, I/O, pipeline, heatmap & report)
├── requirements.txt            # Production dependencies for Streamlit Community Cloud
└── pyproject.toml              # Project metadata & tool configuration
```

---

## Local Setup & Testing

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt pytest
.venv\Scripts\pytest.exe -v
.venv\Scripts\streamlit.exe run app.py
```

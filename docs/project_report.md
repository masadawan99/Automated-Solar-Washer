# Automated Solar Wash Sensor (`SolarWash`) — Project Report Draft

## 1. Problem Statement & Motivation
Rooftop and commercial solar installations in dusty environments (e.g., Lahore, Pakistan) suffer 15–30% daily generation losses due to surface dust accumulation. Washing too rarely forfeits electricity yield; washing too frequently wastes water, labor, and risks abrasive micro-scratches. `SolarWash` classifies RGB solar panel photos (`Clean` vs. `Dusty`), visualizes probable soiling zones, computes an array-level **Wash Now / Spot-Clean / Wait** recommendation, and estimates PKR payback days.

## 2. Dataset & Leakage-Free Preprocessing
- **Primary Dataset:** `hemanthsai7/solar-panel-dust-detection` (`Clean` vs. `Dusty`, CC0 Public Domain).
- **External Benchmark:** `pythonafroz/solar-panel-images` (`Clean` and `Dusty` folders only).
- **Deduplication Protocol:** Before splitting, every image is hashed with exact SHA-256 and 64-bit `dHash` (Hamming distance `<= 4`) to eliminate exact, near-duplicate, and cross-class collisions.
- **Master Split (`split_manifest.csv`):** Stratified 80% Train-Val / 20% Hold-out Test (`seed=42`) shared across NB01 and NB02. NB02 splits Train-Val 85/15 into Train/Val with train-only augmentations (flips, ±15° rotation, mild brightness/contrast — avoiding hue/saturation shifts that alter dust appearance).

## 3. Modeling & Evaluation Methodology
- **Classical ML (NB01):** 10-fold Stratified CV comparing `DummyClassifier` (demonstrating the accuracy trap), `LogisticRegression`, `Calibrated LinearSVC`, `GaussianNB`, `KNeighborsClassifier`, and `RandomForestClassifier` (Variation 1 unweighted vs. Variation 2 balanced) across Track A (272-dim HSV/LAB/HOG) and Track B (frozen `MobileNetV3-Large` embeddings).
- **Vision Models & ONNX INT8 (NB02):** Zero-shot `openai/clip-vit-base-patch32` vs. fine-tuned `mobilenetv3_large_100`, `efficientnet_b0`, and `deit_small_patch16_224`. Best model exported to ONNX FP32 and dynamically quantized to ONNX INT8 with hold-out parity verification.
- **Metrics:** Accuracy, Precision, Recall, F1, F2 (recall-weighted for Dusty detection), and ROC-AUC at `0.50` and validation-tuned `tau*`.

## 4. Results Summary
`[FILL AFTER KAGGLE RUNS — copy metrics from docs/results/nb01_classical_comparison.csv, nb02_vision_comparison.csv, and nb03_cross_dataset_eval.csv]`

## 5. Cloud Deployment Architecture
- Deployed on Streamlit Community Cloud (`Python 3.12`, CPU-only, `< 450 MB` RAM) with zero `torch` or `opencv-python` dependencies.
- Model artifacts hosted publicly on Hugging Face Hub (`<HF_USER>/solarwash-models`) and cached with `@st.cache_resource`.
- Instant `< 5 ms` slider re-evaluation via `st.session_state`, 5×5 patch-occlusion dust heatmaps, PKR economics calculator, and CSV/PDF inspection reports.

## 6. Limitations & Future Work
- **Failure modes observed in NB03:** Strong specular sun glare, partial cloud/tree shadows, localized bird droppings, and steep oblique camera angles.
- **Roadmap:** Multi-class defect detection (cracks, bird drops, shading vs. uniform dust) and inverter telemetry integration.

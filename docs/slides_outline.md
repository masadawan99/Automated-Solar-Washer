# SolarWash — Presentation Slide Deck Outline & Live Demo Script

## Slide-by-Slide Outline
1. **Title & Problem:** `SolarWash` — Wash vs. No-Wash Solar Panel Inspection (15–30% dust yield loss vs. water/labor waste).
2. **Dataset & Zero-Leakage Hygiene:** `hemanthsai7/solar-panel-dust-detection` (`2,562` raw -> `355` exact/near duplicates & `19` cross-class collisions removed -> `2,207` unique images; `1,765` Train-Val / `442` Hold-out Test in `split_manifest.csv`).
3. **Classical ML Baseline (NB01):** 10-fold CV across Track A (`RandomForest` Test F1 `0.6984`, AUC `0.8220`) vs. Track B (`RandomForest` on Frozen MobileNetV3 Test F1 `0.7368`, AUC `0.8578`) vs. `DummyClassifier` (`60.63%` Acc, `0.0000` F1). Charts: `docs/results/nb01_var1_vs_var2.png`, `docs/results/nb01_confusion_matrices.png`.
4. **Vision Transformers & ONNX INT8 (NB02):** Zero-shot CLIP (`0.5765` F1, `0.7079` AUC) vs. `efficientnet_b0` (`0.6901` F1, `0.8342` AUC), `mobilenetv3_large_100` (`0.7670` F1, `0.8631` AUC), and **Winner `deit_small_patch16_224`** (`0.8047` F1, `0.9204` AUC). INT8 quantization (`solarwash_int8.onnx`): `82.77 MB` -> `22.13 MB` (3.74× smaller), `43.22 ms/img` CPU, Test Acc `85.75%`, F1 `0.8152`, AUC `0.9198`. Charts: `docs/results/nb02_roc_pr_curves.png`, `docs/results/nb02_fp32_vs_int8_parity.png`.
5. **Cross-Dataset Generalization (NB03):** Unseen `pythonafroz/solar-panel-images` (`383` raw -> `290` overlapping/duplicate images removed -> `93` strictly unseen: `86` Clean, `7` Dusty): **Accuracy `91.40%`, Recall `85.71%`, F2 `0.7317`, ROC-AUC `0.9668`** (`0.6000` F1 due to `7.5%` Dusty class skew). Charts: `docs/results/nb03_confusion_matrix.png`, `docs/results/nb03_failure_cases.png`.
6. **Production Cloud Architecture:** Zero-PyTorch Streamlit Cloud container (`< 450 MB` RAM), public HF Hub (`death-schythe/solarwash-models`), instant `< 5 ms` threshold re-triage, PKR payback calculator.
7. **Live Demo & Takeaways:** Live `*.streamlit.app` walkthrough + CSV/PDF inspection export.

---

## Live Presenter Demo Script (2 Minutes)
1. Open the live `*.streamlit.app` URL (wake 5 minutes before presenting).
2. Click **1-Click Demo Rooftop Batch** → **Run Demo Rooftop Inspection** to score 8 real hold-out test panels.
3. Highlight the **Array Verdict Banner**, **Wash Needed KPI**, and **PKR Daily Loss / Wash Payback Days**.
4. Move the **Cleaning Sensitivity (tau)** slider from `Balanced` to `Water Saver` and point out instant `< 5 ms` re-evaluation without re-running inference.
5. Select a dusty panel in **Visual Dust-Zone Heatmap Inspector** and click **Generate Dust Heatmap** to show where dust concentrates.
6. Click **Download PDF Inspection Report** to show the formatted report ready for a maintenance team.

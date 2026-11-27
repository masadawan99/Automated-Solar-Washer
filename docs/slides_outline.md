# SolarWash — Presentation Slide Deck Outline & Live Demo Script

## Slide-by-Slide Outline
1. **Title & Problem:** `SolarWash` — Wash vs. No-Wash Solar Panel Inspection (15–30% dust yield loss vs. water/labor waste).
2. **Dataset & Zero-Leakage Hygiene:** `hemanthsai7/solar-panel-dust-detection`, SHA-256 + `dHash` deduplication stats, shared 80/20 `split_manifest.csv`.
3. **Classical ML Baseline (NB01):** 10-fold CV across Track A (HSV/LAB/HOG) vs. Track B (Frozen MobileNetV3), `DummyClassifier` accuracy trap, Var 1 vs. Var 2.
4. **Vision Transformers & ONNX INT8 (NB02):** Zero-shot CLIP vs. MobileNetV3, EfficientNet-B0, DeiT-Small; FP32 vs. INT8 parity & size/latency savings.
5. **Cross-Dataset Generalization (NB03):** Unseen deduplicated `pythonafroz/solar-panel-images` metrics & failure-case gallery (glare, shadows, angles).
6. **Production Cloud Architecture:** Zero-PyTorch Streamlit Cloud container (`< 450 MB` RAM), HF Hub caching, instant threshold re-triage, PKR payback calculator.
7. **Live Demo & Takeaways:** Live `*.streamlit.app` walkthrough + CSV/PDF inspection export.

---

## Live Presenter Demo Script (2 Minutes)
1. Open the live `*.streamlit.app` URL (wake 5 minutes before presenting).
2. Click **1-Click Demo Rooftop Batch** → **Run Demo Rooftop Inspection** to score 8 real hold-out test panels.
3. Highlight the **Array Verdict Banner**, **Wash Needed KPI**, and **PKR Daily Loss / Wash Payback Days**.
4. Move the **Cleaning Sensitivity (tau)** slider from `Balanced` to `Water Saver` and point out instant `< 5 ms` re-evaluation without re-running inference.
5. Select a dusty panel in **Visual Dust-Zone Heatmap Inspector** and click **Generate Dust Heatmap** to show where dust concentrates.
6. Click **Download PDF Inspection Report** to show the formatted report ready for a maintenance team.

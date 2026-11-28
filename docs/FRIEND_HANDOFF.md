# SolarWash — Friend Handoff, Deployment & Presentation Guide

**Course:** AIC354 Machine Learning Fundamentals (COMSATS University Islamabad, Lahore Campus)
**Submission Deadline:** Sunday, November 29, 2026 at 23:59

---

## 1. What Is Already Done & Verified
- **All 3 Notebooks Executed on Kaggle (0 errors):**
  - `notebooks/01_classical_cv.ipynb` — SHA-256 + `dHash` deduplication (`2,562` -> `2,207` unique images), 10-fold Stratified CV across Track A (HSV+LAB+HOG) and Track B (Frozen MobileNetV3), `DummyClassifier` baseline, Var 1 vs. Var 2.
  - `notebooks/02_vision_transformers_onnx.ipynb` — Zero-shot CLIP vs. fine-tuned `efficientnet_b0`, `mobilenetv3_large_100`, and **winner `deit_small_patch16_224`** (`85.75%` Test Acc, `0.8152` F1, `0.8053` F2, `0.9198` ROC-AUC in **INT8 ONNX**, `22.13 MB`, `43.22 ms/img` CPU).
  - `notebooks/03_cross_dataset_eval.ipynb` — Cross-dataset benchmark on `pythonafroz/solar-panel-images` after removing `290` overlapping/duplicate images (`93` strictly unseen images -> `91.40%` Accuracy, `85.71%` Recall, `0.9668` ROC-AUC).
- **Public Model Repo Live on Hugging Face Hub:** `death-schythe/solarwash-models` (contains `solarwash_int8.onnx`, `model_config.json`, `split_manifest.csv`, `demo_rooftop.zip`, all three `*.pth` checkpoints, `best_classical_pipeline.pkl`, and CSVs).
- **Zero-PyTorch Streamlit App (`app.py` + `solarwash/`):** Tested in isolated Python 3.12 `.venv-cloud` with real `assets/demo_rooftop/` hold-out images (`< 450 MB` RAM, zero `torch`/`cv2`).

---

## 2. Step-by-Step Streamlit Community Cloud Deployment (3 Minutes)
1. Push the clean repository to GitHub (`masadawan99/Automated-Solar-Wash-Sensor` / your public repo).
2. Open <https://share.streamlit.io> -> **Create app** -> select the repository, branch `main`, and main file path `app.py`.
3. Click **Advanced settings**:
   - Explicitly select **Python 3.12** *(critical — Streamlit Cloud ignores `runtime.txt`)*.
   - Under **Secrets**, optionally add (already the built-in public fallback in `solarwash/inference.py`):
     ```toml
     HF_REPO_ID = "death-schythe/solarwash-models"
     ```
4. Click **Deploy** and wait ~2 minutes for the build to go live.
5. Verify in an **incognito browser** (and on a phone if presenting from mobile):
   - **1-Click Demo Rooftop Batch** loads real hold-out photos and renders the Array Verdict Banner + KPIs.
   - Moving the **Cleaning Sensitivity ($\tau$)** slider updates decisions instantaneously (`< 5 ms`).
   - **Generate Dust Heatmap** renders the 5×5 patch-occlusion overlay.
   - **Download CSV Report** and **Download PDF Inspection Report** both download valid files.
6. **CRITICAL (Rubric Requirement #5):** Paste the live `https://<app>.streamlit.app` URL into **Cell #1** of all three notebooks (`01`, `02`, `03`) and `README.md` before uploading to Google Classroom!

---

## 3. 2-Minute Live Demo Script (For Presenting)
*(Tip: Open your `https://<app>.streamlit.app` URL 5 minutes before presenting so the free container wakes up. Keep `streamlit run app.py` ready locally as an instant backup.)*

1. **Hook (15s):** Explain that rooftop solar panels in dusty climates like Lahore lose 15–30% daily generation, while unnecessary washing wastes water and labor. `SolarWash` turns any rooftop photo or ZIP batch into an actionable **Wash Now / Spot-Clean / Wait** audit.
2. **1-Click Demo Batch (30s):** Open the **⚡ 1-Click Demo Rooftop Batch** tab and click **Run Demo Rooftop Inspection** (runs on real hold-out test panels using `deit_small_patch16_224` INT8 ONNX on CPU). Point out the **Array Verdict Banner**, **Wash Needed**, and **Inference / Re-eval** timing.
3. **ROI & Instant Slider (30s):** Point to the **Sidebar PKR Calculator** (Daily kWh lost, Daily PKR lost, Payback Days). Move the **Cleaning Sensitivity ($\tau$)** slider from **Balanced ($\tau^*=0.47$)** to **Water Saver (`0.65`)** or **Max Output (`0.35`)** and highlight that re-triage happens in `< 5 ms` without re-running model inference.
4. **Visual Explainability & Report Export (45s):** Scroll to **Visual Dust-Zone Heatmap Inspector**, select a dusty panel, and click **Generate Dust Heatmap** to show the 5×5 patch-occlusion sensitivity overlay (zero PyTorch/Grad-CAM needed). Finish by clicking **Download PDF Inspection Report** to show the maintenance-ready PDF export.

---

## 4. Instructor Q&A Cheat Sheet

- **Q: Why did `deit_small_patch16_224` (ViT) beat CNNs and Zero-Shot CLIP?**
  - *A:* Zero-shot CLIP (`0.5765` F1, `0.7079` ROC-AUC) struggles with subtle surface dust vs. glare without domain fine-tuning. Among fine-tuned models on the shared `split_manifest.csv`, DeiT-Small's global self-attention captures diffuse surface haze and partial panel soiling better than local CNN receptive fields (`mobilenetv3_large_100` `0.7670` F1, `efficientnet_b0` `0.6901` F1), reaching `0.8047` F1 and `0.9204` ROC-AUC (`0.8152` F1 after INT8 quantization).
- **Q: Why did you remove 355 duplicates in NB01 and 290 in NB03?**
  - *A:* Both Kaggle solar datasets contain exact copies, slightly re-encoded duplicates, and even **19 cross-class collisions** (same image labeled both Clean and Dusty). Without pre-split SHA-256 + `dHash` (`<=4`) deduplication, near-identical images leak between train and test and artificially inflate accuracy. In NB03, `282` of `383` external images already existed in the primary dataset plus `8` internal duplicates, leaving `93` truly unseen images.
- **Q: Why is NB03 Accuracy `91.40%` and ROC-AUC `0.9668`, while F1 is `0.6000`?**
  - *A:* After removing the `290` overlapping images from `pythonafroz/solar-panel-images`, only `7` of the `93` unseen images are Dusty (`7.5%`) and `86` are Clean. The model catches `6/7` Dusty panels (`85.71%` Recall, `0.9668` ROC-AUC), while `7` Clean panels with glare/bird drops/angles trigger false positives — on a `7`-positive sample, 7 false positives mathematically lowers Precision to `46.15%` and F1 to `0.6000` (`F2 = 0.7317`).
- **Q: Did INT8 quantization hurt accuracy?**
  - *A:* No — `solarwash_int8.onnx` passed FP32 vs. INT8 parity, shrinking from `82.77 MB` to `22.13 MB` (**3.74× smaller**) and speeding up CPU inference from `54.73` to `43.22 ms/img` (**21% faster**) while scoring `85.75%` Test Accuracy and `0.8152` F1 (`0.9198` ROC-AUC).
- **Q: How does the app stay under Streamlit Cloud's RAM limit?**
  - *A:* `requirements.txt` contains **zero** `torch`, `torchvision`, `timm`, `transformers`, or `opencv-python`. Inference runs purely via `onnxruntime` + `Pillow` + `NumPy`, and even the 5×5 dust heatmap uses batched ONNX patch occlusion instead of PyTorch Grad-CAM.

---

## 5. Google Classroom Submission Checklist (Before Sun Nov 29, 23:59)
- [ ] **Live Streamlit URL** verified in incognito and pasted into **Cell #1** of `notebooks/01_classical_cv.ipynb`, `02_vision_transformers_onnx.ipynb`, and `03_cross_dataset_eval.ipynb` (plus `README.md`).
- [ ] **Code & Notebooks:** `app.py`, `solarwash/`, `assets/demo_rooftop/`, `requirements.txt`, `requirements-notebooks.txt`, `HOW_TO_RUN.md`, and `notebooks/*.ipynb` (saved **with all executed outputs**).
- [ ] **Trained Models (`models/`):** `solarwash_int8.onnx`, `model_config.json`, `best_classical_pipeline.pkl`, `classical_config.json`, `split_manifest.csv`, `mobilenetv3_large_100_best.pth`, `efficientnet_b0_best.pth`, `deit_small_patch16_224_best.pth`.
- [ ] **Datasets (`data/`):** Full `hemanthsai7/solar-panel-dust-detection` + `Clean`/`Dusty` folders of `pythonafroz/solar-panel-images`.
- [ ] **Report & Slides:** Export `docs/project_report.md` (+ charts from `docs/results/*.png`) as PDF/DOCX and `docs/slides_outline.md` as PPTX.

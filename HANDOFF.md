# SolarWash Handoff Guide (`FA24-BSE-007` — Abdullah Hassan)

> **Important:** Move or copy this `HANDOFF.md` file **outside** the repository folder (e.g., to your Desktop) to read while you work, and **DELETE `HANDOFF.md` from the repository** before pushing to GitHub so the repository is completely clean for the instructor.

---

## Step 1 — Clean & Push to Your Own Public GitHub Repository

1. **Delete `HANDOFF.md`** from this folder after saving a copy elsewhere (e.g., Desktop) so the repo is completely clean for the instructor.
2. **Ignore `FA24-BSE-007/` before pushing to your GitHub / Streamlit Cloud:**
   - The `FA24-BSE-007/` folder (~1.23 GB) is included here so you have everything locally to edit and zip for Google Classroom, **but you should NOT push that 1.23 GB folder to your own GitHub repo or Streamlit Cloud** (Streamlit Cloud clones the full repo and may fail/hang on 1.23 GB).
   - Keep `FA24-BSE-007/` on disk, open `.gitignore`, add `FA24-BSE-007/` under `# Datasets & trained model artifacts`, and remove the two `!FA24-BSE-007/...` exception lines.
3. **Initialize a fresh single-commit repository (important!):**
   - The existing `.git` folder is ~1.15 GB because dataset files were previously committed in Git history, and it also carries earlier commit history. Simply running `git rm --cached` will **not** shrink `.git/objects`, so pushing it will still upload ~1.15 GB and old commits.
   - Instead, delete `.git` completely and initialize a clean single-commit repo (this keeps all files, including `FA24-BSE-007/`, safely on your disk):
     ```powershell
     Remove-Item -Recurse -Force .git
     git init
     git branch -M main
     git add -A
     git commit -m "Initial SolarWash commit"
     git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
     git push -u origin main
     ```

---

## Step 2 — Deploy to Streamlit Community Cloud (3 Minutes)

1. Go to <https://share.streamlit.io> and sign in with your GitHub account.
2. Click **Create app** -> **Yup, I have an app**:
   - **Repository:** `<YOUR_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** Ideally set this to **`fa24-bse-007`** so your live URL is `https://fa24-bse-007.streamlit.app` *(or `fa24-bse-007-solarwash` if `fa24-bse-007` is already taken)*.
3. Click **Advanced settings** *(very important)*:
   - Set **Python version** to **`3.12`**.
   - Leave Secrets blank (or optionally add `HF_REPO_ID = "death-schythe/solarwash-models"`, which is already built in as the public fallback).
4. Click **Deploy** and wait ~2 minutes.
5. Open your live `https://<your-app>.streamlit.app` link in an **incognito window** and test:
   - **Test Assets** tab -> **Run All 8 Test Images**
   - Move the **Cleaning Sensitivity ($\tau$)** slider (updates in `< 5 ms`)
   - Click **Generate Heatmap**
   - Click **Download CSV Report** and **Download PDF Inspection Report**

---

## Step 3 — Update Both Links in `README.md` and All 3 Notebook Files (`FA24-BSE-007`)

Once you have both URLs:
- Your **Live Streamlit URL** (`https://<your-app>.streamlit.app`)
- Your **Public GitHub Repo URL** (`https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>`)

Do the following:

1. **Update `README.md`:**
   - Replace `[PASTE YOUR STREAMLIT CLOUD URL HERE]` at the top of `README.md` with your live Streamlit URL, then commit & push (`git add README.md && git commit -m "Add live app link" && git push`).

2. **Update Cell 1 of `FA24-BSE-007/Notebook/FA24-BSE-007.ipynb` (and `notebooks/FA24-BSE-007.ipynb`):**
   - Open `FA24-BSE-007/Notebook/FA24-BSE-007.ipynb` in Jupyter / VS Code / Colab.
   - In **Cell 1 (top markdown cell)**, replace:
     - `[PASTE YOUR STREAMLIT CLOUD URL HERE]` → your live `https://...streamlit.app` URL
     - `[PASTE YOUR GITHUB REPO URL HERE]` → your `https://github.com/...` URL
   - Save `FA24-BSE-007.ipynb` (**keep all existing cell outputs intact** — do not clear outputs) and copy the updated `.ipynb` to `notebooks/FA24-BSE-007.ipynb` (and push that update to GitHub).

3. **Regenerate `FA24-BSE-007.html` and `FA24-BSE-007.pdf` so all 3 files have both links:**
   Run these two commands inside `FA24-BSE-007\Notebook\`:
   ```powershell
   ..\..\.venv\Scripts\python.exe -m nbconvert --to html FA24-BSE-007.ipynb
   ```
   Then open `FA24-BSE-007.html` in Edge/Chrome -> `Ctrl+P` -> **Save as PDF** (Margins: Default, Headers and footers: Unchecked) and overwrite `FA24-BSE-007.pdf`.  
   *(Or run Edge headless from PowerShell:)*
   ```powershell
   Start-Process "msedge.exe" -ArgumentList "--headless=new","--disable-gpu","--no-pdf-header-footer","--print-to-pdf=FA24-BSE-007.pdf","FA24-BSE-007.html" -Wait
   ```

---

## Step 4 — Finish `FA24-BSE-007/PPT/FA24-BSE-007.pptx` & Course Feedback Script

### A. Fixes Needed in `FA24-BSE-007/PPT/FA24-BSE-007.pptx`
*(Slide 1 and Slide 2 are already finalized with the updated notebook metrics. Only **Slide 3** needs to be filled.)*

- **Slide 3 (`Reflections & Insights — Course Feedback`):** Currently only has headings (`What I Learned`, `Course Strengths`, `Suggestions`). Fill it using **3 numbered bullet points in each of the 3 columns** matching the instructor's Slide 3 template:

   - **Column 1 — What I Learned**
     1. End-to-end computer vision preprocessing, SHA-256/`dHash` deduplication, and handcrafted feature extraction (HSV/LAB/HOG).
     2. Comparative evaluation across classical ML classifiers, CNNs, and Vision Transformers (`DeiT-Small`).
     3. Rigorous model validation with 10-fold Stratified CV, F1/F2/ROC-AUC metrics, and INT8 ONNX cloud deployment.

   - **Column 2 — Course Strengths**
     1. Strong emphasis on practical, real-world unstructured data projects.
     2. Clear structure connecting ML fundamentals to modern transformers and cloud deployment.
     3. Constructive instructor guidance and well-structured reference templates throughout the semester.

   - **Column 3 — Suggestions**
     1. Add dedicated hands-on lab sessions on Vision Transformers and ONNX model optimization.
     2. Include guided workshops on hyperparameter tuning and handling imbalanced datasets.
     3. Provide step-by-step cloud deployment labs (Streamlit / FastAPI) earlier in the semester.

*(Rewrite these in your own natural words before finalizing Slide 3!)*

### B. Course Feedback Presentation Script (Instructor Template)
Use this exact structure when speaking at the end of your presentation:

```text
Script - Course Feedback

Recite Bismillah

Respected All

Assalam O Alaikom

First of all, I am grateful to my respected teacher, Dr. Adeel, for providing me an opportunity
to give my feedback on the Machine Learning Fundamentals course.

My feedback is mainly divided into three parts:

1. What I have learned from this course.
2. What the strengths of this course are.
3. My humble suggestions for improvement.

The three things that I learned from this course are:

1. TODO: WRITE HERE (e.g., How to clean and deduplicate real-world image datasets and extract meaningful features)
2. TODO: WRITE HERE (e.g., How to fairly evaluate and compare classical ML models against CNNs and Vision Transformers using 10-fold CV and F1/ROC-AUC)
3. TODO: WRITE HERE (e.g., How to optimize a trained model with ONNX INT8 quantization and deploy it into a live cloud web app)

The three strengths of this course are:

1. TODO: WRITE HERE
2. TODO: WRITE HERE
3. TODO: WRITE HERE

The three humble suggestions for improvement are:

1. TODO: WRITE HERE
2. TODO: WRITE HERE
3. TODO: WRITE HERE

To conclude, TODO: WRITE YOUR OVERALL EXPERIENCE IN "ONE SENTENCE"

Jazak Allah Khair
```

---

## Step 5 — Zip `FA24-BSE-007` and Upload to Google Classroom

Before zipping, verify `FA24-BSE-007/` contains **only**:
- `Dataset/Detect_solar_dust/` (`Clean/` and `Dusty/`, 2,562 images)
- `Model Files/`
  - `best_model.onnx` (`22.13 MB`)
  - `best_model.pkl`
- `Notebook/`
  - `FA24-BSE-007.ipynb` (with live Streamlit + GitHub links at the top and all outputs/charts saved)
  - `FA24-BSE-007.html`
  - `FA24-BSE-007.pdf`
- `PPT/`
  - `FA24-BSE-007.pptx` (Slide 3 filled)

Right-click `FA24-BSE-007` → **Compress to ZIP file** (`FA24-BSE-007.zip`, ~1.23 GB) and upload `FA24-BSE-007.zip` to Google Classroom.

---

## Quick 2-Minute Live Demo & Q&A Cheat Sheet
1. **Demo Flow:** Open your Streamlit link 5 min before presenting so the container is awake → **Test Assets** tab → **Run All 8 Test Images** → show **Array Verdict Banner** → move **Sensitivity Slider** (`< 5 ms` re-triage) → **Generate Heatmap** → **Download PDF Inspection Report**.
2. **Note on the 8 Test Images:** At $\tau^* = 0.47$, `demo_clean_02.jpg` scores `72.0%` (`MODERATE_DUST`), so the batch reports **`5 / 8` Wash Needed (`WASH_NOW`)** — a realistic hold-out test example to explain if asked. Also, the default public Hugging Face repo (`death-schythe/solarwash-models`) serves `solarwash_int8.onnx` automatically with no secrets required.
3. **Why `DeiT-Small` (`best_model.onnx`)?** Global self-attention captures diffuse panel dust haze better than local handcrafted features (`RandomForest`: `0.7079` F1) or CNNs (`MobileNetV3-Large`: `0.7670` F1), reaching `86.20%` Acc, `0.8201` F1, and `0.9195` ROC-AUC while INT8 quantization shrinks size **3.74x** (`82.77 MB` → `22.13 MB`) for CPU hosting.
4. **Why remove 355 duplicates?** Exact + near-duplicate (`dHash <= 4`) removal before splitting eliminated `19` cross-class collisions and prevented train/test leakage.

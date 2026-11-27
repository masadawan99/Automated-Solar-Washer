# How to Run `SolarWash` Notebooks & App

Every notebook (`01`, `02`, `03`) runs top-to-bottom unmodified on **Local CPU**, **Google Colab**, and **Kaggle** (`RUN_TRAINING = "auto"`).

---

## Option 1 — Local CPU (Fast Evaluation / Instructor Verification)

1. Place `data/` and `models/` from the submission bundle in the repository root (or leave empty to auto-download from public Hugging Face Hub).
2. Create a Python 3.12 environment and install notebook dependencies:
   ```powershell
   py -3.12 -m venv .venv-nb
   .venv-nb\Scripts\pip.exe install -r requirements-notebooks.txt
   ```
3. Execute top-to-bottom:
   ```powershell
   .venv-nb\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/01_classical_cv.ipynb
   .venv-nb\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/02_vision_transformers_onnx.ipynb
   .venv-nb\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/03_cross_dataset_eval.ipynb
   ```
*(On CPU-only machines with `RUN_TRAINING = "auto"`, NB01/NB02 load saved weights and re-verify test evaluation & ONNX parity in under 15 minutes.)*

---

## Option 2 — Google Colab

1. Open any `.ipynb` file from GitHub in Google Colab (`Runtime -> Change runtime type -> T4 GPU` for training, or `CPU` for evaluation).
2. Click **Runtime -> Run all**. Missing packages are installed automatically (without reinstalling Colab's pre-installed `torch`).
3. No tokens or secrets are required to download public datasets/weights; optionally add `HF_USER` and `HF_TOKEN_kaggle` in Colab Secrets to push newly trained weights.

---

## Option 3 — Kaggle Notebooks

1. Import the `.ipynb` into Kaggle.
2. Attach input dataset **`hemanthsai7/solar-panel-dust-detection`** (and **`pythonafroz/solar-panel-images`** for NB03).
3. Enable **Internet ON**; select **GPU T4 x2** for NB02 (NB01/NB03 run cleanly on CPU).
4. Attach Secrets `HF_USER` and `HF_TOKEN_kaggle` (Write token) if pushing artifacts to `<HF_USER>/solarwash-models`.
5. Click **Run All**.

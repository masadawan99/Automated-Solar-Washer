# Demo Rooftop Pack

This directory holds 6–8 lightweight sample solar panel photos (clean and dusty) from the hold-out test set for the 1-click **Demo Rooftop Batch** in `app.py`.

After running `notebooks/02_vision_transformers_onnx.ipynb` on Kaggle and downloading `demo_rooftop.zip` into `models/`, populate this folder with:

```powershell
python scripts/build_demo_pack.py --zip models/demo_rooftop.zip --out assets/demo_rooftop
```

# Project Run Guide

## 1) Setup Python environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install kagglehub tensorflow pillow numpy flask
```

## 2) Configure Kaggle credentials (one time)
```powershell
# Put kaggle.json at:
# C:\Users\Arafat\.kaggle\kaggle.json
```

## 3) (Optional) Download PlantDoc dataset
```powershell
python -m pip install kaggle
kaggle datasets download -d abdulhasibuddin/plant-doc-dataset -p .\dataset --unzip
```

Dataset path after unzip: `./dataset`

## 4) Run prediction using Kaggle model (no Google API)
```powershell
python .\test_webScrape.py `
  --model-handle "<owner>/<model>/<framework>/<variant>/<version>" `
  --input ".\dataset\PlantDoc-Dataset\test\Tomato leaf" `
  --labels "healthy,early_blight,late_blight" `
  --image-size 224 `
  --top-k 3
```

Notes:
- `--model-handle` must be taken from `https://www.kaggle.com/models`.
- If model file is not auto-detected, add `--model-path` (relative path inside downloaded model dir).
- Downloaded model files are copied into a clean local structure:
  - `models/<model-name>/<framework>-<variant>-<version>/`
  - This folder also contains `MODEL_HANDLE.txt`.

## 5) Recommended project structure
```text
image-detect/
  test_webScrape.py
  web_app.py
  RUN_GUIDE.md
  dataset/
  models/
    <model-name>/
      <framework>-<variant>-<version>/
        MODEL_HANDLE.txt
        ...model files...
```

## 6) Browser view (local web UI)
Run:
```powershell
python .\web_app.py --mode preview --port 5000
```

Then open:
- `http://127.0.0.1:5000`

If you later use tensorflow mode:
```powershell
python .\web_app.py --mode tensorflow --model-path ".\models\<model-name>\<variant>\model.keras" --port 5000
```

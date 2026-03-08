# Project Run Guide

## 1) Setup Python environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install requests
```

## 2) Set API credentials (Google Custom Search)
```powershell
$env:GOOGLE_API_KEY="your_google_api_key"
$env:GOOGLE_SEARCH_ENGINE_ID="your_search_engine_id"
```

## 3) Run image scraper
```powershell
python test_webScrape.py --query "tomato leaf healthy" --num-images 100
```

Output images will be saved in a folder named after the query.

## 4) Best dataset to use now
Use **PlantDoc dataset** as primary dataset (best available/public from your `read me.txt` links):
- https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset

Reason:
- It is public and directly accessible.
- The other experiment links in `read me.txt` appear to be private/hashed links.

## 5) Download PlantDoc via Kaggle API (recommended)
```powershell
python -m pip install kaggle
# Place kaggle.json at: C:\Users\Arafat\.kaggle\kaggle.json
kaggle datasets download -d abdulhasibuddin/plant-doc-dataset -p .\dataset --unzip
```

Dataset path after unzip: `./dataset`

## 6) Run status (today)
- `test_webScrape.py` was executed after installing `requests`.
- In ~2 minutes, 34 images were downloaded into:
  - `tomato leaf healthy/`
- Command then timed out due execution time limit.
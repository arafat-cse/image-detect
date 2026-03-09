# Language Research: Image Detect Project

## Project Overview
This project predicts plant leaf condition from images.  
There are two run modes:

1. `preview` mode (Python 3.14 compatible, no TensorFlow required)
2. `tensorflow` mode (real model inference, requires TensorFlow)

Primary scripts:
- `test_webScrape.py` (CLI prediction flow)
- `web_app.py` (browser UI prediction flow)

## Mode Details (Project Mode/User)

### 1) Preview Mode
- Used when TensorFlow is unavailable (for example Python 3.14 environment).
- Fast fallback/demo mode.
- Produces deterministic pseudo scores from image brightness statistics.
- Useful for UI testing and pipeline verification.

### 2) TensorFlow Mode
- Used for real ML inference with a trained model.
- Requires compatible Python + TensorFlow installation.
- Loads model files (`.keras`, `.h5`, or SavedModel) and predicts class probabilities.

## Model Source and Storage
- Model source: Kaggle Models (`kaggle.com/models`) via `kagglehub`.
- Downloaded model is mirrored into structured local path:

`models/<model-name>/<framework>-<variant>-<version>/`

- Each model folder stores:
  - model files
  - `MODEL_HANDLE.txt` (original Kaggle model handle reference)

## Algorithms Used

### A) Preview Algorithm (Heuristic)
Used in `preview` mode:
1. Resize image to fixed size (default: 224x224)
2. Normalize pixel values to `[0, 1]`
3. Compute mean intensity score
4. Build a small 3-class score vector:
   - `score`
   - `1 - score`
   - `abs(0.5 - score)`
5. Normalize scores (sum = 1)
6. Return Top-K classes

This is not a trained classifier; it is a lightweight heuristic.

### B) TensorFlow Inference Algorithm
Used in `tensorflow` mode:
1. Load trained model from local mirrored model path
2. Resize + normalize input image
3. Run forward pass: `model.predict(...)`
4. Sort probabilities descending
5. Return Top-K predictions with labels

## How It Works End-to-End

### CLI Flow (`test_webScrape.py`)
1. Parse args (`--mode`, `--input`, `--labels`, etc.)
2. Select runtime mode (`auto`, `preview`, or `tensorflow`)
3. (Optional) Download and mirror Kaggle model
4. Preprocess input image(s)
5. Predict and print Top-K output

### Web Flow (`web_app.py`)
1. Start local Flask server
2. User uploads image from browser
3. Preprocess image
4. Predict (preview or tensorflow mode)
5. Show Top-K table in browser view

## Current Practical Note
- For Python `3.14.3`, use `preview` mode.
- For real trained model results, use TensorFlow-compatible environment (typically Python 3.11).

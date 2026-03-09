# Working Read: Current Project Status

## Project এখন কী করে
এই project এখন plant leaf image prediction system হিসেবে কাজ করছে।
দুইভাবে run করা যায়:

1. CLI mode (`test_webScrape.py`)
2. Browser UI mode (`web_app.py`)

## Core Features (Current)
- Image input নিয়ে prediction করে
- Top-K class score দেখায়
- Upload করা image preview দেখায় (web UI)
- File info দেখায়:
  - file name
  - image dimension
  - file size (KB)
- Predicted leaf/class name (top-1) আলাদা করে show করে

## Available Modes

### 1) `preview` mode
- Python 3.14 compatible
- TensorFlow লাগবে না
- Demo/quick test এর জন্য
- Heuristic score generate করে

### 2) `tensorflow` mode
- Real model inference
- TensorFlow-compatible Python (recommended 3.11)
- Kaggle model ব্যবহার করে prediction

## Model Workflow
- Kaggle model download/mirror support আছে
- Local structure:

`models/<model-name>/<framework>-<variant>-<version>/`

- `MODEL_HANDLE.txt` রাখা হয় reference এর জন্য

## Browser UI এখন কী দেখায়
- Upload form
- Mode indicator (`preview` / `tensorflow`)
- Uploaded image preview
- Prediction info card
- Top Predictions table

## Run Commands

### Web UI (recommended quick view)
```powershell
python .\web_app.py --mode preview --port 5000
```
Open: `http://127.0.0.1:5000`

### CLI
```powershell
python .\test_webScrape.py --mode preview --input ".\tomato leaf healthy\1.jpg" --labels "healthy,diseased,uncertain"
```

## Important Note
- Python 3.14 এ `tensorflow` সাধারণত install হয় না।
- তাই current machine setup-এ `preview` mode stable choice।
- Real trained model result চাইলে Python 3.11 env ব্যবহার করতে হবে।

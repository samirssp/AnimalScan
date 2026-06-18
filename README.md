# AnimalScan

AnimalScan is a web app that recognizes whether an uploaded image contains a cat or a dog and predicts the breed.

The project has two versions:

- `docs/` - static GitHub Pages version. It runs the neural network in the browser with ONNX Runtime Web.
- `app.py` - local FastAPI version for development and testing with PyTorch.

## Live Site

After GitHub Pages is enabled, the site will be available at:

```text
https://samirssp.github.io/AnimalScan/
```

## GitHub Pages Files

The deployed site is inside `docs`:

```text
docs/
  index.html
  style.css
  app.js
  model.onnx
  labels.json
  .nojekyll
```

`model.onnx` is required. Without it, the site opens but cannot classify images.

## Features

- Upload a pet photo from the browser.
- Predict cat or dog.
- Predict one of 37 breeds.
- Show prediction confidence.
- Runs fully on GitHub Pages without a Python server.

## Local FastAPI Version

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the local app:

```powershell
python -m uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## Training

Expected dataset format:

```text
Cats-and-Dogs-Breed-Dataset-main/
  TRAIN/
    abyssinian/
    american_bulldog/
    bengal/
    ...
```

Train:

```powershell
python train.py --data-dir Cats-and-Dogs-Breed-Dataset-main --epochs 8 --batch-size 16
```

Training creates:

```text
artifacts/model.pt
artifacts/labels.json
```

## Export For GitHub Pages

Export the trained PyTorch model to ONNX:

```powershell
python export_to_docs.py
```

This creates:

```text
docs/model.onnx
docs/labels.json
```

## GitHub Pages Setup

In the GitHub repository:

```text
Settings -> Pages -> Build and deployment
Source: Deploy from a branch
Branch: main
Folder: /docs
```

Then save and wait a few minutes for deployment.

## Notes

The dataset and local PyTorch artifacts are intentionally ignored by Git:

```text
Cats-and-Dogs-Breed-Dataset-main/
data/
artifacts/
```

Only the browser-ready ONNX model in `docs/model.onnx` is committed for GitHub Pages.

from __future__ import annotations

from pathlib import Path

import torch
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from model_utils import build_model, get_transforms, load_image, load_labels


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pt"
LABELS_PATH = ARTIFACTS_DIR / "labels.json"

app = FastAPI(title="AnimalScan")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
labels = load_labels(LABELS_PATH) if LABELS_PATH.exists() else []
model = build_model(num_classes=max(1, len(labels)), pretrained=False)

if MODEL_PATH.exists() and labels:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

model.to(device)
model.eval()
predict_transform = get_transforms(train=False)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "model_ready": MODEL_PATH.exists() and LABELS_PATH.exists(),
        },
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, image: UploadFile = File(...)):
    if not MODEL_PATH.exists() or not LABELS_PATH.exists() or not labels:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": {"error": "Сначала обучи модель: python train.py --data-dir data"},
                "model_ready": False,
            },
            status_code=400,
        )

    pil_image = load_image(image.file)
    tensor = predict_transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, index = torch.max(probabilities, dim=0)

    label = labels[index.item()]
    result = {
        "species": "Кошка" if label.species == "cat" else "Собака",
        "breed": label.display_breed,
        "confidence": f"{confidence.item() * 100:.1f}%",
    }
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": result, "model_ready": True},
    )

import json
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app"))
MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEVICE = torch.device("cpu")


def load_artifacts():
    with (MODEL_DIR / "metrics.json").open(encoding="utf-8") as file:
        metrics = json.load(file)
    class_names = metrics.pop("classes", None)
    if class_names is None:
        with (MODEL_DIR / "classes.json").open(encoding="utf-8") as file:
            class_names = json.load(file)
    if (
        not isinstance(class_names, list)
        or len(class_names) != 101
        or any(not isinstance(name, str) or not name for name in class_names)
        or len(set(class_names)) != 101
    ):
        raise ValueError("Food-101 class names must contain 101 unique labels")

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
    state_dict = torch.load(MODEL_DIR / "model.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return metrics, class_names, model


METRICS, CLASS_NAMES, MODEL = load_artifacts()
PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES


@app.get("/accuracy")
def accuracy():
    return jsonify(METRICS)


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": 'Multipart file field "image" is required'}), 400

    try:
        image = Image.open(uploaded.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Uploaded file is not a valid image"}), 400

    tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(MODEL(tensor), dim=1)[0]
        confidence, index = torch.max(probabilities, dim=0)

    return jsonify(
        {
            "label": CLASS_NAMES[index.item()],
            "confidence": round(confidence.item(), 6),
        }
    )

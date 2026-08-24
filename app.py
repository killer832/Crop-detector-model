"""HTTP API for plant-disease prediction."""

import io
import os
import secrets
import threading
import warnings
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers.utils import logging as transformers_logging

MODEL_ID = "mesabo/agri-plant-disease-resnet50"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "10485760"))  # 10 MiB
MAX_CONCURRENT_INFERENCES = int(os.getenv("MAX_CONCURRENT_INFERENCES", "2"))
API_KEY = os.getenv("API_KEY")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

warnings.filterwarnings("ignore", category=FutureWarning)
transformers_logging.set_verbosity_error()
inference_lock = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCES)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once per service worker before accepting requests."""
    app.state.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    app.state.processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
    app.state.model.eval()
    yield


app = FastAPI(title="Crop Disease Detector API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def require_api_key(api_key: str | None) -> None:
    if API_KEY and not (api_key and secrets.compare_digest(api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def predict_image(image_bytes: bytes) -> dict[str, str | float]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            image = uploaded_image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a valid image") from error

    with inference_lock, torch.inference_mode():
        inputs = app.state.processor(images=image, return_tensors="pt")
        outputs = app.state.model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)

    predicted_index = probabilities.argmax(-1).item()
    confidence = probabilities[0][predicted_index].item()
    label = app.state.model.config.id2label[predicted_index]

    return {"prediction": label, "confidence": round(confidence * 100, 2)}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    request: Request,
    image: UploadFile = File(..., description="Plant image to classify"),
    x_api_key: str | None = Header(default=None),
) -> dict[str, str | float]:
    require_api_key(x_api_key)

    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")

    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file")

    image_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")

    try:
        return await run_in_threadpool(predict_image, image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        await image.close()

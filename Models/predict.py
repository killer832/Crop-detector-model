import sys
import json
import warnings
from transformers import AutoModelForImageClassification, AutoImageProcessor
from transformers.utils import logging as transformers_logging
from PIL import Image
import torch

MODEL_ID = "mesabo/agri-plant-disease-resnet50"

warnings.filterwarnings("ignore", category=FutureWarning)
transformers_logging.set_verbosity_error()

model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)

model.eval()

image_path = sys.argv[1]

image = Image.open(image_path).convert("RGB")

inputs = processor(images=image, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

predicted_idx = probs.argmax(-1).item()
confidence = probs[0][predicted_idx].item()

print(
    json.dumps(
        {
            "prediction": model.config.id2label[predicted_idx],
            "confidence": round(confidence * 100, 2),
        }
    )
)

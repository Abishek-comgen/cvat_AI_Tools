import json
import base64
import io
from PIL import Image
from ultralytics import FastSAM
import numpy as np

def init_context(context):
    context.logger.info("Loading FastSAM model...")
    # FastSAM-s is perfectly fine!
    context.user_data.model = FastSAM("FastSAM-s.pt")
    context.logger.info("Model ready")

def handler(context, event):
    data = event.body
    image_bytes = base64.b64decode(data["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    threshold = float(data.get("threshold", 0.4))

    results = context.user_data.model(image, device="cpu", retina_masks=True, conf=threshold, iou=0.9)

    # --- THE FIX: Use a List [] instead of a Dictionary {} ---
    predictions = []

    if results:
        result = results[0]
        if result.masks is not None:
            for i, polygon in enumerate(result.masks.xy):
                if len(polygon) > 0:
                    predictions.append({
                        "label": "object",
                        "confidence": str(float(result.boxes.conf[i].item())),
                        "points": polygon.flatten().tolist(),
                        "type": "polygon"
                    })

    return context.Response(
        body=json.dumps(predictions),
        headers={"Content-Type": "application/json"},
        status_code=200
    )

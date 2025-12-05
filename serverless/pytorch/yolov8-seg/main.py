import json
import base64
import io
from PIL import Image
from ultralytics import YOLO
import numpy as np

def init_context(context):
    context.logger.info("Loading YOLOv8-Seg model...")
    # This automatically downloads the Segmentation model (not the detection one)
    context.user_data.model = YOLO("yolov8n-seg.pt")
    context.logger.info("Model ready")

def handler(context, event):
    data = event.body
    image_bytes = base64.b64decode(data["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    threshold = float(data.get("threshold", 0.4))

    # Run Inference
    results = context.user_data.model(image, conf=threshold)
    
    predictions = []

    if results:
        result = results[0]
        # Check if masks were found
        if result.masks is not None:
            for i, mask_poly in enumerate(result.masks.xy):
                if len(mask_poly) > 0:
                    points = mask_poly.flatten().tolist()
                    
                    # Get the REAL label (Person, Car, etc.)
                    label_id = int(result.boxes.cls[i].item())
                    label_name = result.names[label_id]
                    
                    score = float(result.boxes.conf[i].item())

                    predictions.append({
                        "label": label_name,
                        "confidence": str(score),
                        "points": points,
                        "type": "polygon"
                    })

    return context.Response(
        body=json.dumps(predictions),
        headers={"Content-Type": "application/json"},
        status_code=200
    )

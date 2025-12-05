import json
import base64
import io
from PIL import Image
from ultralytics import YOLO

def init_context(context):
    context.logger.info("Loading YOLOv8-nano model...")
    # Load model once into memory
    context.user_data.model = YOLO("yolov8n.pt")
    context.logger.info("Model ready")

def handler(context, event):
    data = event.body
    image_bytes = base64.b64decode(data["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    threshold = float(data.get("threshold", 0.5))
    
    # Run Inference
    results = context.user_data.model(image, conf=threshold)

    predictions = []

    if results:
        det = results[0]
        for i, box in enumerate(det.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label_id = int(box.cls[0].item())
            
            # --- FIX: Get label name directly from the model source of truth ---
            if hasattr(context.user_data.model, 'names'):
                label_name = context.user_data.model.names[label_id]
            else:
                # Fallback just in case, though model.names is standard in YOLOv8
                label_name = "unknown"

            score = float(box.conf[0].item())

            predictions.append({
                "label": label_name,
                "confidence": str(score),
                "points": [x1, y1, x2, y2],
                "type": "rectangle"
            })

    return context.Response(
        body=json.dumps(predictions),
        headers={"Content-Type": "application/json"},
        status_code=200
    )

import json
import base64
import io
from PIL import Image
from ultralytics import FastSAM
import numpy as np

def init_context(context):
    context.logger.info("Loading FastSAM-s model...")
    context.user_data.model = FastSAM("/opt/nuclio/FastSAM-s.pt") 
    context.logger.info("Model ready")

def handler(context, event):
    data = event.body
    image_bytes = base64.b64decode(data["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    pos_points = data.get("pos_points", [])
    neg_points = data.get("neg_points", [])
    
    # Handle Magic Wand clicks
    input_points = pos_points + neg_points
    input_labels = [1] * len(pos_points) + [0] * len(neg_points)

    response = {"results": []}

    if input_points:
        results = context.user_data.model(
            image, 
            points=[input_points], 
            labels=[input_labels],
            device="cpu", 
            retina_masks=True,
            conf=0.4,
            iou=0.9
        )
        
        if results and results[0].masks is not None:
            mask_data = results[0].masks.data[0]
            mask_uint8 = (mask_data.cpu().numpy() * 255).astype("uint8")
            
            response["results"].append({
                "label": "object",
                "mask": mask_uint8.flatten().tolist(),
                "score": float(results[0].boxes.conf[0]) if len(results[0].boxes.conf) > 0 else 1.0
            })

    return context.Response(
        body=json.dumps(response),
        headers={"Content-Type": "application/json"},
        status_code=200
    )

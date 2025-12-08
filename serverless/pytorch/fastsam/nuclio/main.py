import json
import base64
import io
from PIL import Image
from ultralytics import FastSAM
import numpy as np

def init_context(context):
    context.logger.info("Loading FastSAM-s Interactor...")
    context.user_data.model = FastSAM("FastSAM-s.pt")
    context.logger.info("Model ready")

def handler(context, event):
    data = event.body
    
    # Check for empty Ping BEFORE trying to read the image
    if not data or "image" not in data:
        context.logger.info("Ping received. Returning OK.")
        return context.Response(body="", status_code=200)

    # Decode image
    image_bytes = base64.b64decode(data["image"])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    pos_points = data.get("pos_points", [])
    neg_points = data.get("neg_points", [])
    
    input_points = pos_points + neg_points
    input_labels = [1] * len(pos_points) + [0] * len(neg_points)

    # Default empty mask (matching image dimensions)
    mask = []

    if input_points:
        results = context.user_data.model(
            image, 
            points=input_points, 
            labels=input_labels,
            device="cpu", 
            retina_masks=False,  # Disable retina masks for faster processing
            conf=0.4,
            iou=0.9,
            imgsz=640  # Limit image size for faster processing
        )
        
        # Check if masks exist AND have data before accessing
        if results and results[0].masks is not None and len(results[0].masks.data) > 0:
            mask_data = results[0].masks.data[0]
            mask_array = mask_data.cpu().numpy()
            
            # Resize mask back to original image size
            from PIL import Image as PILImage
            img_h, img_w = np.array(image).shape[:2]
            mask_h, mask_w = mask_array.shape
            
            if mask_h != img_h or mask_w != img_w:
                mask_pil = PILImage.fromarray((mask_array * 255).astype(np.uint8))
                mask_pil = mask_pil.resize((img_w, img_h), PILImage.NEAREST)
                mask_array = np.array(mask_pil) / 255.0
            
            mask = mask_array.tolist()
        else:
            context.logger.info("No masks generated for the given points")
            # Return empty mask matching image size
            img_array = np.array(image)
            mask = np.zeros((img_array.shape[0], img_array.shape[1])).tolist()

    return context.Response(
        body=json.dumps({"mask": mask}), 
        headers={}, 
        content_type="application/json",
        status_code=200
    )

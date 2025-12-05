import json
import base64
from PIL import Image
import io
from model_loader import ModelLoader

def init_context(context):
    context.logger.info("Init context...  0%")
    model_xml = "/opt/nuclio/dextr.xml"
    model_bin = "/opt/nuclio/dextr.bin"
    model_handler = ModelLoader(model_xml, model_bin)
    context.user_data.model_handler = model_handler
    context.logger.info("Init context...100%")

def handler(context, event):
    context.logger.info("Run DEXTR model")
    data = event.body
    
    # SAFETY CHECK for Pings
    if not data or "image" not in data:
        return context.Response(body="", status_code=200)

    buf = io.BytesIO(base64.b64decode(data["image"]))
    image = Image.open(buf)
    
    pos_points = data.get("pos_points", [])
    
    # DEXTR logic requires points
    if len(pos_points) >= 4:
        results = context.user_data.model_handler.infer(image, pos_points)
        return context.Response(body=json.dumps(results), headers={'Content-Type': 'application/json'})
        
    return context.Response(body=json.dumps([]), headers={'Content-Type': 'application/json'})

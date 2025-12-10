from fastapi import FastAPI, UploadFile, File
from app.caption import generate_caption
import shutil
import uuid
import os

app = FastAPI()

# Ensure temp folder exists
os.makedirs("temp", exist_ok=True)

@app.post("/generate-caption/")
async def caption_image(file: UploadFile = File(...)):
    # Optional: check for valid image
    if not file.content_type.startswith("image/"):
        return {"error": "File must be an image."}

    file_ext = os.path.splitext(file.filename)[-1]
    temp_file_path = f"temp/{uuid.uuid4()}{file_ext}"
    
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    caption = generate_caption(temp_file_path)
    os.remove(temp_file_path)
    
    return {"caption": caption}

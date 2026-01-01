from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from recognizer import extract_and_store_embedding, recognize_for_employee

app = FastAPI(title="Face Recognition API (Employee ID)")

# ========================
# CORS (optional)
# ========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# ========================
# Extract and store embedding
# ========================
@app.post("/extract_embedding")
async def extract_embedding(
    employee_id: str = Form(...),
    files: List[UploadFile] = File(...)
):
    try:
        images_bytes = [await f.read() for f in files]

        result = extract_and_store_embedding(employee_id, images_bytes)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ========================
# Recognize / validate image
# ========================
@app.post("/recognize")
async def recognize(
    employee_id: str = Form(...),
    file: UploadFile = File(...)
):
    try:
        image_bytes = await file.read()
        result = recognize_for_employee(employee_id, image_bytes)
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

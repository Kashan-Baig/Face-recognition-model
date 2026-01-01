import io
import numpy as np
import torch
import cv2
from PIL import Image
from facenet_pytorch import MTCNN
import onnxruntime as ort

# ========================
# Paths and ONNX Model
# ========================
MODEL_PATH = "models/auraface/glintr100.onnx"  # adjust if needed

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ========================
# Face Detector
# ========================
mtcnn = MTCNN(image_size=160, margin=0)

# ========================
# In-memory employee embeddings
# ========================
db_cache = {}  # {"employee_id": [torch.tensor, ...]}

# ========================
# Preprocess & Embedding
# ========================
def preprocess(face_bgr: np.ndarray):
    face = cv2.resize(face_bgr, (112, 112))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32)
    face = (face - 127.5) / 128.0
    face = np.transpose(face, (2, 0, 1))
    face = np.expand_dims(face, axis=0)
    return face

def get_embedding(face_bgr: np.ndarray) -> np.ndarray:
    blob = preprocess(face_bgr)
    emb = session.run([output_name], {input_name: blob})[0][0]
    emb = emb / np.linalg.norm(emb)  # normalize
    return emb

# ========================
# Extract and store embeddings for employee
# ========================
def extract_and_store_embedding(employee_id: str, images_bytes: list):
    all_embeddings = []

    for image_bytes in images_bytes:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_bgr = np.array(img)[:, :, ::-1]

        boxes, _ = mtcnn.detect(img)
        if boxes is None:
            continue

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face = img_bgr[y1:y2, x1:x2]
            emb = get_embedding(face)
            all_embeddings.append(emb)

    if not all_embeddings:
        return {
            "status": "fail",
            "message": "No face detected in any image"
        }

    avg_embedding = np.mean(all_embeddings, axis=0)
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

    # Store embedding in cache
    db_cache[employee_id] = [torch.tensor(avg_embedding)]

    return {
        "status": "success",
        "employee_id": employee_id,
        "embedding": avg_embedding.tolist() 
    }

# ========================
# Recognize / validate new image for an employee
# ========================
def recognize_for_employee(employee_id: str, image_bytes: bytes, threshold=0.45):
    if employee_id not in db_cache:
        return {
            "status": "fail",
            "message": "Employee ID not found"
        }

    target_embeddings = db_cache[employee_id]

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    boxes, _ = mtcnn.detect(img)
    if boxes is None:
        return {
            "status": "fail",
            "message": "No face detected in the image"
        }

    img_bgr = np.array(img)[:, :, ::-1]
    results = []

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        face = img_bgr[y1:y2, x1:x2]
        emb = get_embedding(face)

        best_sim = -1.0
        for target_emb in target_embeddings:
            sim = float(torch.dot(torch.tensor(emb), target_emb))
            if sim > best_sim:
                best_sim = sim

        is_match = best_sim >= threshold

        results.append({
            "match": is_match,
            "confidence": best_sim,
            "box": [x1, y1, x2, y2]
        })

    return {
        "status": "success",
        "employee_id": employee_id,
        "results": results
    }



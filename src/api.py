"""
REST API untuk klasifikasi penyakit tanaman.
Jalankan: python -m src.api
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from src.predict import PlantDiseasePredictor
from src.config import BEST_MODEL

app = FastAPI(
    title="Plant Disease Classifier API 🌿",
    description="Upload foto daun tanaman untuk mendeteksi penyakit dan mendapat rekomendasi penanganan.",
    version="1.0.0",
)

# Load model on startup
predictor = None


@app.on_event("startup")
def load_model():
    global predictor
    if os.path.exists(BEST_MODEL):
        predictor = PlantDiseasePredictor()
    else:
        print("⚠️  Model not found. Train first: python -m src.train")


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Plant Disease Classifier API 🌿",
        "endpoints": {
            "POST /predict": "Upload foto untuk klasifikasi",
            "GET /classes": "Daftar kelas penyakit",
            "GET /health": "Health check",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
    }


@app.get("/classes")
def get_classes():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum di-load")
    return {
        "num_classes": predictor.num_classes,
        "classes": predictor.class_names,
    }


@app.post("/predict")
async def predict_disease(
    file: UploadFile = File(..., description="Foto daun tanaman (JPG/PNG)"),
    top_k: int = 3,
):
    """
    Upload foto daun → dapat diagnosis penyakit + rekomendasi.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum di-train. Jalankan: python -m src.train")

    # Validasi file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar (JPG/PNG)")

    try:
        contents = await file.read()
        result = predictor.predict_from_bytes(contents, top_k=top_k)

        return {
            "success": True,
            "data": {
                "plant": result["plant"],
                "disease": result["disease"],
                "is_healthy": result["is_healthy"],
                "confidence": result["confidence"],
                "treatment": result["treatment"],
                "predictions": result["top_predictions"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8001, reload=True)

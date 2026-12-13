"""FastAPI API for Food Recognition; frontend can be hosted separately on Vercel."""
import io
import logging
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .model_registry import CLASS_NAMES, DEFAULT_MODEL, IMAGE_SIZE, MODELS
from .model_service import get_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Food Recognition API",
    description="Food classification with five selectable fine-tuned models.",
    version="1.0.0",
)

# The frontend is a public static site. No cookies or credentials are used by
# this API, so wildcard CORS allows a temporary Vercel -> Colab demo URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Food Recognition API"}


@app.get("/api/models")
def list_models():
    return {
        "default_model": DEFAULT_MODEL,
        "classes": CLASS_NAMES,
        "models": [
            {"id": key, **{k: v for k, v in info.items() if k != "filename"}}
            for key, info in MODELS.items()
        ],
    }


def _prepare_image(raw: bytes) -> np.ndarray:
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Please upload a valid image.") from exc

    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)


@app.post("/api/predict")
async def predict(
    model_id: str = DEFAULT_MODEL,
    file: UploadFile = File(...),
):
    if model_id not in MODELS:
        raise HTTPException(status_code=400, detail="Unknown model selection.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image files are supported.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large (12 MB maximum).")

    try:
        image_batch = _prepare_image(raw)
        model = get_model(model_id)
        predictions = np.asarray(model.predict(image_batch, verbose=0))[0].astype(float)

        # The saved classifiers output probabilities. Apply softmax only if
        # the output does not already look like a probability distribution.
        if np.any(predictions < 0) or not np.isclose(predictions.sum(), 1.0, atol=1e-3):
            shifted = predictions - np.max(predictions)
            exp_values = np.exp(shifted)
            predictions = exp_values / exp_values.sum()

        top_indices = np.argsort(predictions)[::-1][:3]
        best_index = int(top_indices[0])
        return {
            "model_id": model_id,
            "model_name": MODELS[model_id]["name"],
            "developer": MODELS[model_id]["developer"],
            "prediction": CLASS_NAMES[best_index],
            "confidence": round(float(predictions[best_index]) * 100, 2),
            "top_3": [
                {
                    "class_name": CLASS_NAMES[int(index)],
                    "confidence": round(float(predictions[index]) * 100, 2),
                }
                for index in top_indices
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for model %s", model_id)
        message = str(exc)
        if "HF_MODEL_REPO" in message or "huggingface" in message.lower():
            raise HTTPException(status_code=503, detail=message) from exc
        raise HTTPException(
            status_code=500,
            detail="Model loading or prediction failed. Check server logs and model compatibility.",
        ) from exc


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

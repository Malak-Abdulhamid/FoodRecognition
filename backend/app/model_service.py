"""Lazy-load one selected Keras model from a Hugging Face model repository."""
import gc
import os
import threading
from pathlib import Path

import tensorflow as tf
from huggingface_hub import hf_hub_download

from .model_registry import MODELS

_lock = threading.RLock()
_loaded_key = None
_loaded_model = None


def _download_model(model_key: str) -> str:
    repo_id = os.getenv("HF_MODEL_REPO", "").strip()
    if not repo_id:
        raise RuntimeError(
            "HF_MODEL_REPO is not configured. Set it to your Hugging Face "
            "model repository, for example username/Food-Recognition-Models."
        )

    info = MODELS[model_key]
    token = os.getenv("HF_TOKEN") or None
    return hf_hub_download(
        repo_id=repo_id,
        filename=info["filename"],
        repo_type="model",
        token=token,
    )


def get_model(model_key: str):
    """Return the selected model, keeping only one model loaded in memory."""
    global _loaded_key, _loaded_model

    if model_key not in MODELS:
        raise KeyError(f"Unknown model: {model_key}")

    with _lock:
        if _loaded_key == model_key and _loaded_model is not None:
            return _loaded_model

        if _loaded_model is not None:
            del _loaded_model
            _loaded_model = None
            _loaded_key = None
            tf.keras.backend.clear_session()
            gc.collect()

        model_path = _download_model(model_key)
        _loaded_model = tf.keras.models.load_model(model_path, compile=False)
        _loaded_key = model_key
        return _loaded_model

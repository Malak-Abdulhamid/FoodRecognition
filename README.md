# FoodRecognition — Deployment & Bonus

A multi-model Food Recognition website built with FastAPI and a responsive browser frontend. This repository is dedicated to deployment and bonus features; model training and EDA remain in [Food-RecognitionII](https://github.com/Malak-Abdulhamid/Food-RecognitionII).

## Included models

| Model | Developer | Test accuracy | Saved size |
|---|---|---:|---:|
| VGG16 | Malak | 93.20% | 111.81 MB |
| MobileNetV2 | Hana | 93.20% | 27.05 MB |
| ResNet50 | Rahma | 93.40% | 210.84 MB |
| DenseNet121 | Basmala | 94.60% | 47.93 MB |

The reported metrics come from each model's saved `final_results.json` evaluation file. Each was evaluated on 2,500 test images across the same 10 classes.

## Features

- Select one of four trained models and see its developer and test accuracy.
- Upload an image and view the predicted class, confidence, and top-three predictions.
- Use a browser webcam for periodic real-time predictions.
- Load only the selected model into memory rather than loading all four at startup.
- Keep model weights outside GitHub; they are downloaded from Hugging Face when first selected.

## Food classes

`donuts`, `edamame`, `french_fries`, `hamburger`, `ice_cream`, `macarons`, `omelette`, `pizza`, `ramen`, `sushi`.

Input images are converted to RGB and resized to 224×224. The saved model includes its model-specific preprocessing, so the API does not apply an additional preprocessing function.

## 1. Put model weights in Hugging Face

Create a Hugging Face model repository, for example `YOUR_USERNAME/Food-Recognition-Models`, and upload these exact files to its root:

- `VGG16_Food_Recognition_Final.keras`
- `MobileNetV2_Food_Recognition_Final.keras`
- `ResNet50_Food_Recognition_Final.keras`
- `DenseNet121_Food_Recognition_Final.keras`

You can upload directly from Colab/Google Drive; do not download the dataset or commit model weights to this GitHub repository.

Example Colab upload (replace the Drive paths with the actual paths):

```python
!pip -q install -U huggingface_hub
from huggingface_hub import notebook_login, HfApi

notebook_login()
api = HfApi()
repo_id = "YOUR_USERNAME/Food-Recognition-Models"
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

files = {
    "/content/drive/MyDrive/PATH_TO_MODELS/VGG16_Food_Recognition_Final.keras": "VGG16_Food_Recognition_Final.keras",
    "/content/drive/MyDrive/PATH_TO_MODELS/MobileNetV2_Food_Recognition_Final.keras": "MobileNetV2_Food_Recognition_Final.keras",
    "/content/drive/MyDrive/PATH_TO_MODELS/ResNet50_Food_Recognition_Final.keras": "ResNet50_Food_Recognition_Final.keras",
    "/content/drive/MyDrive/PATH_TO_MODELS/DenseNet121_Food_Recognition_Final.keras": "DenseNet121_Food_Recognition_Final.keras",
}
for local_path, filename in files.items():
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=filename,
        repo_id=repo_id,
        repo_type="model",
    )
```

## 2. Run locally

Python 3.11 is recommended.

```bash
pip install -r backend/requirements.txt
```

Set environment variables:

```bash
HF_MODEL_REPO=YOUR_USERNAME/Food-Recognition-Models
HF_TOKEN=your_token_if_the_repo_is_private
```

Run from the repository root:

```bash
uvicorn backend.app.main:app --reload
```

Open `http://127.0.0.1:8000`. API documentation is at `http://127.0.0.1:8000/docs`.

## 3. Deploy on Render

1. Push this repository to GitHub.
2. Create a Render Web Service from this repository.
3. Use the included `render.yaml`.
4. Set `HF_MODEL_REPO` to the Hugging Face repository ID.
5. Set `HF_TOKEN` only if the Hugging Face repository is private.
6. Choose a service with sufficient RAM for TensorFlow and the largest model; at least 2 GB is a practical starting point, with more headroom preferred for ResNet50 and concurrent requests.
7. Deploy and check `/api/health` and `/docs`.

The first prediction for a model downloads its weights and may take longer. Later predictions reuse the loaded model until a different model is selected. Only one model is kept in memory at a time.

## API

- `GET /api/health` — health check.
- `GET /api/models` — model metadata, developers, and test accuracy.
- `POST /api/predict?model_id=mobilenetv2` — multipart image upload using form field `file`.

Supported model IDs: `vgg16`, `mobilenetv2`, `resnet50`, `densenet121`.

## Important notes

- Do not commit the dataset, subset, Google Drive credentials, Hugging Face tokens, or model weight files.
- Webcam access in deployed websites requires HTTPS and user permission.
- The test accuracy shown on each card is the saved offline test-set result, not a guarantee for every uploaded image.
- Webcam mode sends a frame every 1.8 seconds; inference speed and hosting resources affect the live experience.
- Quantization is a separate experiment; the API currently loads the original `.keras` models. A converted TFLite model should only replace a model after its accuracy and latency have been validated.

## Project ownership

| Component | Developer |
|---|---|
| VGG16 model | Malak |
| MobileNetV2 model | Hana |
| ResNet50 model | Rahma |
| DenseNet121 model | Basmala |

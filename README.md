# FoodRecognition — Deployment & Bonus

A multi-model Food Recognition website built with FastAPI and a responsive browser frontend. This repository is dedicated to deployment and bonus features; model training and EDA remain in [Food-RecognitionII](https://github.com/Malak-Abdulhamid/Food-RecognitionII).

## Free demo architecture

For a short university demo without entering a payment card:

- **Vercel Hobby** hosts the static frontend from the `frontend/` folder.
- **Google Colab** temporarily runs the FastAPI + TensorFlow backend.
- **Hugging Face Hub** stores the five model weight files.
- The Vercel website calls the temporary HTTPS backend URL supplied as a query parameter.

This is a demo setup, not always-on hosting. Colab sessions can disconnect or expire, and the Cloudflare quick-tunnel URL changes when restarted. Start the Colab notebook before the demo and keep it running.

## Included models

| Model | Developer | Test accuracy | Saved size |
|---|---|---:|---:|
| VGG16 | Malak | 93.20% | 111.81 MB |
| MobileNetV2 | Hana | 93.20% | 27.05 MB |
| ResNet50 | Rahma | 93.40% | 210.84 MB |
| DenseNet121 | Basmala |
| EfficientNetB0 | Mohannad | 94.60% | 47.93 MB |
| EfficientNetB0 | Mohannad | 94.80% | 44.01 MB |

Metrics are from each model's saved `final_results.json`; each model was evaluated on 2,500 test images across the same 10 classes.

## Features

- Select one of five trained models and see its developer and test accuracy.
- Upload an image and view the predicted class, confidence, and top-three predictions.
- Use a browser webcam for periodic real-time predictions.
- Load only the selected model into memory rather than loading all five at startup.
- Keep model weights outside GitHub; they are downloaded from Hugging Face when first selected.

## Food classes

`donuts`, `edamame`, `french_fries`, `hamburger`, `ice_cream`, `macarons`, `omelette`, `pizza`, `ramen`, `sushi`.

Input images are converted to RGB and resized to 224×224. The saved model includes its model-specific preprocessing, so the API does not apply an additional preprocessing function.

## 1. Hugging Face model repository

The public model repository is:

[MalakAbdulhamid/Food-Recognition-Models](https://huggingface.co/MalakAbdulhamid/Food-Recognition-Models)

It should contain these files at its root:

- `VGG16_Food_Recognition_Final.keras`
- `MobileNetV2_Food_Recognition_Final.keras`
- `ResNet50_Food_Recognition_Final.keras`
- `DenseNet121_Food_Recognition_Final.keras`
- `EfficientNetB0_Food_Recognition_Final.keras`

Do not commit model weights, the dataset, or the subset to this GitHub repository.

## 2. Deploy the frontend on Vercel (free)

1. Sign in to [Vercel](https://vercel.com/) using GitHub.
2. Import `Malak-Abdulhamid/FoodRecognition`.
3. Set **Root Directory** to `frontend`.
4. Choose **Other** / static site if Vercel asks for a framework.
5. Leave Build Command empty and Output Directory as `.`.
6. Deploy. No card is needed for a normal personal Hobby deployment, subject to Vercel's current fair-use limits.

The frontend supports an API URL query parameter. Once the Colab backend is running, open the Vercel URL like this:

```text
https://YOUR-VERCEL-SITE.vercel.app/?api=https://YOUR-CLOUDFLARE-URL.trycloudflare.com
```

Use the exact HTTPS URL printed by the Colab notebook. The URL is temporary and changes after a new tunnel is created.

## 3. Start the temporary free backend in Colab

Open [FoodRecognition_Free_Demo_Backend.ipynb](notebooks/FoodRecognition_Free_Demo_Backend.ipynb) in GitHub, then choose **Open in Colab** (or download the notebook and upload it to Colab). Run its cells from top to bottom.

The notebook:
- Clones this repository into the Colab runtime.
- Installs the backend dependencies.
- Sets `HF_MODEL_REPO=MalakAbdulhamid/Food-Recognition-Models`.
- Starts FastAPI on port 8000.
- Creates a temporary HTTPS tunnel using Cloudflare Quick Tunnels.
- Prints the API URL and checks `/api/health` and `/api/models`.

Keep the Colab runtime and tunnel running while using the website. When Colab disconnects, the backend stops. Run the notebook again before the next demo and update the `?api=` URL.

The first prediction for each selected model downloads its weights from Hugging Face and may take longer. The backend keeps only one selected model loaded at a time.

## 4. API

- `GET /api/health` — health check.
- `GET /api/models` — model metadata, developers, and test accuracy.
- `POST /api/predict?model_id=mobilenetv2` — multipart image upload using form field `file`.

Supported model IDs: `vgg16`, `mobilenetv2`, `resnet50`, `densenet121`, `efficientnetb0`.

## 5. Quantization

`quantization/convert_to_tflite.py` converts a Keras model to a float16 TFLite model and writes a size report. Run an evaluation on the held-out test set before reporting post-quantization accuracy or replacing the original model in the app.

## Important notes

- Do not commit the dataset, subset, Google Drive credentials, Hugging Face tokens, or model weight files.
- The Hugging Face repository is public, so the demo backend does not need an HF token.
- Webcam access requires HTTPS and user permission; the Vercel frontend uses HTTPS.
- Test accuracy shown on the cards is the saved offline test-set result, not a guarantee for each uploaded image.
- Webcam mode sends a frame every 1.8 seconds; inference speed and Colab resources affect the live experience.
- This temporary Colab backend is suitable for a class demo, not production or continuous availability.

## Project ownership

| Model | Developer |
|---|---|
| VGG16 | Malak |
| MobileNetV2 | Hana |
| ResNet50 | Rahma |
| DenseNet121 | Basmala |

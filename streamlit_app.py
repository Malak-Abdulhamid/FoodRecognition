"""All-in-one Streamlit deployment for the Food Recognition project."""
import os
import threading

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
import av

# Public Hugging Face model repository; no token is needed.
os.environ.setdefault("HF_MODEL_REPO", "MalakAbdulhamid/Food-Recognition-Models")

from backend.app.model_registry import CLASS_NAMES, DEFAULT_MODEL, IMAGE_SIZE, MODELS

st.set_page_config(
    page_title="Food Recognition AI",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INFERENCE_LOCK = threading.Lock()


def _get_model(model_key: str):
    # Import lazily so the app homepage does not initialize TensorFlow.
    from backend.app.model_service import get_model
    return get_model(model_key)


def _probabilities(model_output):
    scores = np.asarray(model_output, dtype=np.float64).reshape(-1)
    if np.any(scores < 0) or not np.isclose(scores.sum(), 1.0, atol=1e-3):
        scores = scores - np.max(scores)
        scores = np.exp(scores)
        scores = scores / scores.sum()
    return scores


def predict_pil_image(image: Image.Image, model_key: str):
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    model = _get_model(model_key)

    with INFERENCE_LOCK:
        output = model(batch, training=False).numpy()[0]

    scores = _probabilities(output)
    top_indices = np.argsort(scores)[::-1][:3]
    best = int(top_indices[0])

    return {
        "prediction": CLASS_NAMES[best],
        "confidence": float(scores[best] * 100),
        "top_3": [
            {"class_name": CLASS_NAMES[int(i)], "confidence": float(scores[i] * 100)}
            for i in top_indices
        ],
    }


class FoodVideoProcessor(VideoProcessorBase):
    """Run prediction on every eighth webcam frame and draw the latest result."""

    def __init__(self, model_key: str):
        self.model_key = model_key
        self.model = _get_model(model_key)
        self.frame_count = 0
        self.label = "Show a food item to the camera"
        self.confidence = 0.0

    def recv(self, frame):
        image_bgr = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        if self.frame_count % 8 == 0:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            batch = np.expand_dims(resized.astype(np.float32), axis=0)

            try:
                with INFERENCE_LOCK:
                    output = self.model(batch, training=False).numpy()[0]
                scores = _probabilities(output)
                index = int(np.argmax(scores))
                self.label = CLASS_NAMES[index].replace("_", " ")
                self.confidence = float(scores[index] * 100)
            except Exception as exc:
                self.label = "Prediction error"
                self.confidence = 0.0

        overlay = f"{self.label}  |  {self.confidence:.1f}%"
        cv2.rectangle(image_bgr, (8, 8), (min(image_bgr.shape[1] - 8, 520), 52), (12, 28, 40), -1)
        cv2.putText(
            image_bgr,
            overlay,
            (18, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (180, 245, 210),
            2,
            cv2.LINE_AA,
        )
        return av.VideoFrame.from_ndarray(image_bgr, format="bgr24")


# ---------- Styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    .stApp { background: radial-gradient(ellipse at 80% 0%, #17364a 0, transparent 34%), #0b1220; color: #f4f7fb; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; }
    .eyebrow { color: #5acb99; font-size: .72rem; letter-spacing: .16em; font-weight: 700; }
    .hero-title { font-family: 'Manrope', sans-serif; font-size: clamp(2.7rem, 6vw, 4.7rem); line-height: 1.04; font-weight: 800; letter-spacing: -.05em; margin: .4rem 0 1rem; }
    .hero-title span { color: #9be4bd; }
    .muted { color: #9aabc0; }
    div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(18,29,46,.86); border: 1px solid #29384d; border-radius: 16px; }
    div.stButton > button { border-radius: 10px; font-weight: 700; }
    div[data-testid="stMetric"] { background: #142338; padding: 12px; border-radius: 12px; border: 1px solid #29384d; }
    .result-food { font-family: 'Manrope', sans-serif; font-size: 2.2rem; font-weight: 800; color: #9be4bd; text-transform: capitalize; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown('<p class="eyebrow">DSC 311 · FOOD IMAGE CLASSIFICATION</p>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">Discover what’s<br><span>on your plate.</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="muted">Choose one of five fine-tuned deep learning models, upload a food image, '
    'or try live camera prediction. One model is loaded at a time to reduce memory use.</p>',
    unsafe_allow_html=True,
)

# ---------- Model selection ----------
st.markdown("---")
st.markdown('<p class="eyebrow">01 / MODEL SELECTION</p>', unsafe_allow_html=True)
st.header("Choose your prediction model")

if "selected_model" not in st.session_state:
    st.session_state.selected_model = DEFAULT_MODEL

model_keys = list(MODELS.keys())
columns = st.columns(len(model_keys), gap="medium")

for col, model_key in zip(columns, model_keys):
    info = MODELS[model_key]
    with col:
        with st.container(border=True):
            st.markdown(f"### {info['name']}")
            st.caption(f"Developed by {info['developer']}")
            st.metric("Test accuracy", f"{info['accuracy']:.2f}%")
            st.caption(f"Model size: {info['size_mb']:.2f} MB")
            selected = st.session_state.selected_model == model_key
            if selected:
                st.success("Selected")
            if st.button(
                "Selected ✓" if selected else "Choose model",
                key=f"choose_{model_key}",
                use_container_width=True,
                disabled=selected,
            ):
                st.session_state.selected_model = model_key
                st.session_state.pop("prediction_result", None)
                st.rerun()

selected_key = st.session_state.selected_model
selected_info = MODELS[selected_key]
st.info(
    f"Current model: **{selected_info['name']}** · Developer: **{selected_info['developer']}** · "
    f"Test accuracy: **{selected_info['accuracy']:.2f}%**"
)

# ---------- Prediction ----------
st.markdown("---")
st.markdown('<p class="eyebrow">02 / FOOD CLASSIFICATION</p>', unsafe_allow_html=True)
st.header("Try a prediction")

upload_tab, camera_tab, compare_tab = st.tabs(
    ["🖼️ Upload image", "📷 Real-time camera", "📊 Model comparison"]
)

with upload_tab:
    left, right = st.columns([1, 1], gap="large")
    with left:
        uploaded = st.file_uploader(
            "Choose a food image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Maximum recommended size: 12 MB.",
            key="food_image_upload",
        )
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Image to classify", use_container_width=True)
            if st.button(
                f"Predict with {selected_info['name']}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    with st.spinner(f"Loading {selected_info['name']} and predicting…"):
                        st.session_state.prediction_result = predict_pil_image(image, selected_key)
                        st.session_state.prediction_model = selected_key
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    with right:
        result = st.session_state.get("prediction_result")
        result_model = st.session_state.get("prediction_model")
        if result and result_model == selected_key:
            st.markdown('<p class="eyebrow">PREDICTED FOOD</p>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-food">{result["prediction"].replace("_", " ")}</div>',
                unsafe_allow_html=True,
            )
            st.metric("Prediction confidence", f'{result["confidence"]:.2f}%')
            st.progress(min(max(result["confidence"] / 100, 0.0), 1.0))
            st.caption(f'{selected_info["name"]} · Developed by {selected_info["developer"]}')
            st.markdown("**Top 3 predictions**")
            for item in result["top_3"]:
                st.write(
                    f'**{item["class_name"].replace("_", " ").title()}** — '
                    f'{item["confidence"]:.2f}%'
                )
        else:
            st.markdown("### Your result will appear here")
            st.caption("Upload an image and press Predict to see the food class, confidence, and top three results.")

with camera_tab:
    st.markdown(
        f"Live camera classification using **{selected_info['name']}**. "
        "The app evaluates every eighth frame to reduce CPU load."
    )
    try:
        webrtc_streamer(
            key=f"food-recognition-camera-{selected_key}",
            video_processor_factory=lambda: FoodVideoProcessor(selected_key),
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        st.caption("Allow camera access when your browser asks. HTTPS is required for camera access.")
    except Exception as exc:
        st.error(f"Webcam component could not start: {exc}")

with compare_tab:
    st.markdown("### Evaluation comparison")
    comparison_rows = [
        {
            "Model": info["name"],
            "Developer": info["developer"],
            "Test accuracy": f'{info["accuracy"]:.2f}%',
            "Model size": f'{info["size_mb"]:.2f} MB',
            "Recorded inference": f'{info["inference_ms"]:.2f} ms/image',
        }
        for info in MODELS.values()
    ]
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)
    st.caption(
        "Accuracy, file size, and inference time are the saved evaluation measurements. "
        "Actual online response time depends on the free hosting resources and cold starts."
    )

# ---------- Footer ----------
st.markdown("---")
st.caption(
    "Food Recognition AI · VGG16: Malak · MobileNetV2: Hana · "
    "ResNet50: Rahma · DenseNet121: Basmala · EfficientNetB0: Mohannad"
)

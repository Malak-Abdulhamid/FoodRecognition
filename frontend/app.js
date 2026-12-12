const queryParams = new URLSearchParams(window.location.search);
const API_BASE = (queryParams.get("api") || window.FOOD_API_BASE || "").replace(/\/+$/, "");

const modelGrid = document.getElementById("model-grid");
const imageInput = document.getElementById("image-input");
const imagePreview = document.getElementById("image-preview");
const predictButton = document.getElementById("predict-button");
const message = document.getElementById("message");
let models = [];
let selectedModel = "mobilenetv2";
let cameraStream = null;
let cameraTimer = null;
let isPredicting = false;

async function loadModels() {
  try {
    const response = await fetch(`${API_BASE}/api/models`);
    if (!response.ok) throw new Error("Could not load model list.");
    const data = await response.json();
    models = data.models;
    selectedModel = data.default_model || selectedModel;
    renderModels();
    updateSelectedLabel();
  } catch (error) {
    modelGrid.innerHTML = '<p class="loading">Could not load models. Check that the API is running and the ?api= URL is correct.</p>';
  }
}

function renderModels() {
  modelGrid.innerHTML = models.map(model => `
    <button class="model-card ${model.id === selectedModel ? "selected" : ""}" data-model="${model.id}" type="button">
      <div class="model-top"><span class="model-icon">${model.name.slice(0,2).toUpperCase()}</span><span class="check">${model.id === selectedModel ? "✓ SELECTED" : "SELECT"}</span></div>
      <h3>${model.name}</h3>
      <div class="developer">Developed by ${model.developer}</div>
      <div class="accuracy">${Number(model.accuracy).toFixed(2)}%</div>
      <div class="accuracy-label">Test accuracy</div>
    </button>`).join("");
  modelGrid.querySelectorAll("[data-model]").forEach(card => {
    card.addEventListener("click", () => {
      selectedModel = card.dataset.model;
      renderModels();
      updateSelectedLabel();
      clearMessage();
    });
  });
}

function updateSelectedLabel() {
  const model = models.find(item => item.id === selectedModel);
  document.getElementById("selected-label").textContent = model ? model.name + " selected" : "";
}

function clearMessage() { message.textContent = ""; }

imageInput.addEventListener("change", () => {
  const file = imageInput.files && imageInput.files[0];
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    message.textContent = "Please select an image file.";
    imageInput.value = "";
    return;
  }
  imagePreview.src = URL.createObjectURL(file);
  imagePreview.classList.remove("hidden");
  predictButton.disabled = false;
  clearMessage();
});

async function sendPrediction(blob, filename = "camera-frame.jpg") {
  const form = new FormData();
  form.append("file", blob, filename);
  const response = await fetch(`${API_BASE}/api/predict?model_id=${encodeURIComponent(selectedModel)}`, {
    method: "POST",
    body: form
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Prediction failed.");
  showResult(data);
  return data;
}

function showResult(data) {
  document.getElementById("result-empty").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");
  document.getElementById("prediction-name").textContent = data.prediction.replaceAll("_", " ");
  document.getElementById("confidence-value").textContent = data.confidence.toFixed(2) + "%";
  document.getElementById("confidence-bar").style.width = data.confidence + "%";
  document.getElementById("result-model").textContent = data.model_name + " · Developed by " + data.developer;
  document.getElementById("top-three-list").innerHTML = data.top_3.map(item =>
    `<div class="top-item"><span>${item.class_name.replaceAll("_", " ")}</span><b>${item.confidence.toFixed(2)}%</b></div>`
  ).join("");
}

predictButton.addEventListener("click", async () => {
  const file = imageInput.files && imageInput.files[0];
  if (!file) return;
  predictButton.disabled = true;
  predictButton.textContent = "Predicting…";
  clearMessage();
  try { await sendPrediction(file, file.name); }
  catch (error) { message.textContent = error.message; }
  finally { predictButton.disabled = false; predictButton.innerHTML = 'Predict food <span>→</span>'; }
});

function showView(view) {
  const upload = view === "upload";
  document.getElementById("upload-view").classList.toggle("hidden", !upload);
  document.getElementById("camera-view").classList.toggle("hidden", upload);
  document.getElementById("upload-tab").classList.toggle("active", upload);
  document.getElementById("camera-tab").classList.toggle("active", !upload);
}
document.getElementById("upload-tab").addEventListener("click", () => showView("upload"));
document.getElementById("camera-tab").addEventListener("click", () => showView("camera"));

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({video: {facingMode: "environment"}, audio: false});
    const video = document.getElementById("camera-video");
    video.srcObject = cameraStream;
    await video.play();
    document.getElementById("start-camera").disabled = true;
    document.getElementById("stop-camera").disabled = false;
    clearMessage();
    cameraTimer = setInterval(captureFrame, 1800);
  } catch (error) {
    message.textContent = "Camera unavailable. Allow camera access and use HTTPS or localhost.";
  }
}

async function captureFrame() {
  if (!cameraStream || isPredicting) return;
  const video = document.getElementById("camera-video");
  if (!video.videoWidth) return;
  isPredicting = true;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(async blob => {
    try { if (blob) await sendPrediction(blob); }
    catch (error) { message.textContent = error.message; }
    finally { isPredicting = false; }
  }, "image/jpeg", 0.82);
}

function stopCamera() {
  if (cameraTimer) clearInterval(cameraTimer);
  cameraTimer = null;
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
  cameraStream = null;
  document.getElementById("camera-video").srcObject = null;
  document.getElementById("start-camera").disabled = false;
  document.getElementById("stop-camera").disabled = true;
}
document.getElementById("start-camera").addEventListener("click", startCamera);
document.getElementById("stop-camera").addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);

loadModels();

"""Metadata for the Food Recognition models shown in the website."""
CLASS_NAMES = [
    "donuts",
    "edamame",
    "french_fries",
    "hamburger",
    "ice_cream",
    "macarons",
    "omelette",
    "pizza",
    "ramen",
    "sushi",
]

MODELS = {
    "vgg16": {
        "name": "VGG16",
        "developer": "Malak",
        "accuracy": 93.20,
        "size_mb": 111.81,
        "inference_ms": 5.25,
        "filename": "VGG16_Food_Recognition_Final.keras",
    },
    "mobilenetv2": {
        "name": "MobileNetV2",
        "developer": "Hana",
        "accuracy": 93.20,
        "size_mb": 27.05,
        "inference_ms": 6.29,
        "filename": "MobileNetV2_Food_Recognition_Final.keras",
    },
    "resnet50": {
        "name": "ResNet50",
        "developer": "Rahma",
        "accuracy": 93.40,
        "size_mb": 210.84,
        "inference_ms": 6.87,
        "filename": "ResNet50_Food_Recognition_Final.keras",
    },
    "densenet121": {
        "name": "DenseNet121",
        "developer": "Basmala",
        "accuracy": 94.60,
        "size_mb": 47.93,
        "inference_ms": 22.89,
        "filename": "DenseNet121_Food_Recognition_Final.keras",
    },
    "efficientnetb0": {
        "name": "EfficientNetB0",
        "developer": "Mohannad",
        "accuracy": 94.80,
        "size_mb": 44.01,
        "inference_ms": 8.95,
        "filename": "EfficientNetB0_Food_Recognition_Final.keras",
    },
}

DEFAULT_MODEL = "mobilenetv2"
IMAGE_SIZE = (224, 224)

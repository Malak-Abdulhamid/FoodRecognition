"""Convert a saved Keras classifier to a float16 TFLite model.

Run in Colab after mounting Drive, or locally:
python quantization/convert_to_tflite.py /path/to/model.keras --output-dir /path/to/output
"""
import argparse
import json
from pathlib import Path

import tensorflow as tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Path to the trained .keras model")
    parser.add_argument("--output-dir", default="quantization/output")
    args = parser.parse_args()

    source = Path(args.model)
    if not source.is_file():
        raise FileNotFoundError(source)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{source.stem}_fp16.tflite"

    model = tf.keras.models.load_model(source, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    output_path.write_bytes(tflite_bytes)

    original_size = source.stat().st_size / (1024 * 1024)
    converted_size = output_path.stat().st_size / (1024 * 1024)
    report = {
        "source_model": source.name,
        "quantized_model": output_path.name,
        "quantization": "float16",
        "original_size_mb": round(original_size, 3),
        "quantized_size_mb": round(converted_size, 3),
        "size_reduction_percent": round((1 - converted_size / original_size) * 100, 2),
        "note": "Run an evaluation on the held-out test set before claiming post-quantization accuracy.",
    }
    report_path = output_dir / f"{source.stem}_fp16_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

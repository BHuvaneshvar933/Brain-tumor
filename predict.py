"""Run single-image inference and interpret risk.

Example:
  python predict.py --image path/to/mri.jpg

Notes:
  - This script assumes a binary classifier trained like the notebook:
    class_indices are typically {'benign': 0, 'malignant': 1}.
  - We convert the raw model output into a predicted label and pass the
    *confidence for that label* into interpret_risk().
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from risk_interpretation import interpret_risk


def _load_image(image_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = img.resize(image_size)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    return x


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict benign/malignant from a single MRI image")
    parser.add_argument(
        "--model",
        default="best_model.keras",
        help="Path to a saved Keras model (default: best_model.keras)",
    )
    parser.add_argument("--image", required=True, help="Path to an MRI image file (jpg/png)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for malignant probability (default: 0.5)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=(150, 150),
        metavar=("W", "H"),
        help="Image size to resize to (default: 150 150)",
    )

    args = parser.parse_args()
    model_path = Path(args.model)
    image_path = Path(args.image)

    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    if not (0.0 < args.threshold < 1.0):
        raise SystemExit("--threshold must be between 0 and 1 (exclusive)")

    model = load_model(model_path)
    x = _load_image(image_path, tuple(args.img_size))

    # Raw model output is expected to be a malignant probability for class 1.
    y = model.predict(x, verbose=0)
    p_malignant = float(np.squeeze(y))
    p_malignant = max(0.0, min(1.0, p_malignant))  # defensive clamp

    if p_malignant >= args.threshold:
        prediction = "malignant"
        confidence = p_malignant
    else:
        prediction = "benign"
        confidence = 1.0 - p_malignant

    # This prints and returns a dict.
    interpret_risk(prediction, confidence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

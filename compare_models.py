import os
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

def preprocess_for_model(img_path, target_size):
    img = Image.open(img_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

def main():
    parser = argparse.ArgumentParser(description="CNN vs ResNet-50 Comparison Tool")
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--cnn-model", default="best_model.keras", help="Path to Custom CNN model")
    parser.add_argument("--resnet-model", default="resnet_tumor_model.keras", help="Path to ResNet model")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: Image {img_path} not found.")
        return

    print(f"\n{'='*50}")
    print(f" MODEL COMPARISON REPORT: {img_path.name}")
    print(f"{'='*50}\n")

    results = []

    # 1. Test Custom CNN
    if os.path.exists(args.cnn_model):
        print(f"-> Evaluating Custom CNN ({args.cnn_model})...")
        model_cnn = tf.keras.models.load_model(args.cnn_model, compile=False)
        input_cnn = preprocess_for_model(img_path, (150, 150))
        pred_cnn = model_cnn.predict(input_cnn, verbose=0)[0][0]
        label_cnn = "Malignant" if pred_cnn >= 0.5 else "Benign"
        conf_cnn = pred_cnn if pred_cnn >= 0.5 else 1.0 - pred_cnn
        results.append(["Custom CNN", label_cnn, f"{conf_cnn*100:.2f}%", "150x150", "5 Layers"])
    else:
        print(f"Skipping CNN: {args.cnn_model} not found.")

    # 2. Test ResNet-50
    if os.path.exists(args.resnet_model):
        print(f"-> Evaluating ResNet-50 ({args.resnet_model})...")
        model_res = tf.keras.models.load_model(args.resnet_model, compile=False)
        # ResNet-50 usually uses 224x224
        input_shape = model_res.input_shape
        target_res = (input_shape[1], input_shape[2])
        input_res = preprocess_for_model(img_path, target_res)
        pred_res = model_res.predict(input_res, verbose=0)[0][0]
        label_res = "Malignant" if pred_res >= 0.5 else "Benign"
        conf_res = pred_res if pred_res >= 0.5 else 1.0 - pred_res
        results.append(["ResNet-50", label_res, f"{conf_res*100:.2f}%", f"{target_res[0]}x{target_res[1]}", "50 Layers"])
    else:
        print(f"Skipping ResNet: {args.resnet_model} not found.")

    # Show Table
    print("\n" + "-"*85)
    print(f"{'Architecture':<20} | {'Prediction':<15} | {'Confidence':<12} | {'Input Size':<12} | {'Depth'}")
    print("-"*85)
    for res in results:
        print(f"{res[0]:<20} | {res[1]:<15} | {res[2]:<12} | {res[3]:<12} | {res[4]}")
    print("-"*85 + "\n")

if __name__ == "__main__":
    main()

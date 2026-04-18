import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import os

def crop_brain(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        return image[y:y+h, x:x+w]
    return image

def test_inference(image_path, model_path):
    model = tf.keras.models.load_model(model_path)
    bgr_img = cv2.imread(image_path)
    
    # 1. Raw (No Crop, No CLAHE)
    rgb_raw = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_raw = Image.fromarray(rgb_raw).resize((150, 150))
    cnn_raw = np.expand_dims(np.asarray(pil_raw, dtype=np.float32) / 255.0, axis=0)
    
    # 2. Cropped (No CLAHE)
    bgr_cropped = crop_brain(bgr_img)
    rgb_crop = cv2.cvtColor(bgr_cropped, cv2.COLOR_BGR2RGB)
    pil_crop = Image.fromarray(rgb_crop).resize((150, 150))
    cnn_crop = np.expand_dims(np.asarray(pil_crop, dtype=np.float32) / 255.0, axis=0)

    # 3. CLAHE (Cropped)
    lab = cv2.cvtColor(bgr_cropped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    bgr_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    rgb_clahe = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)
    pil_clahe = Image.fromarray(rgb_clahe).resize((150, 150))
    cnn_clahe = np.expand_dims(np.asarray(pil_clahe, dtype=np.float32) / 255.0, axis=0)

    pred_raw = model.predict(cnn_raw)[0][0]
    pred_crop = model.predict(cnn_crop)[0][0]
    pred_clahe = model.predict(cnn_clahe)[0][0]
    
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Raw Prediction (No Crop): {pred_raw:.4f}")
    print(f"Cropped Prediction (No CLAHE): {pred_crop:.4f}")
    print(f"CLAHE Prediction (Cropped): {pred_clahe:.4f}")

if __name__ == "__main__":
    img = r"c:\Users\bhuva\Desktop\Brain-Tumours-Classification-CNN-master\Training_BM\malignant\Tr-glTr_0001.jpg"
    model = r"c:\Users\bhuva\Desktop\Brain-Tumours-Classification-CNN-master\best_model.keras"
    test_inference(img, model)

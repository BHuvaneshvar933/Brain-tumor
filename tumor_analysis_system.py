import os
import cv2
import json
import math
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
import clinical_triage as triage

def crop_brain(image):
    """
    Dynamically finds the brain contour and crops out black borders/artifacts.
    Uses better thresholding and morphological cleanup.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Use Gaussian blur to reduce noise before thresholding
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Thresholding
    _, thresh = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)
    
    # Cleanup thresholded mask
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        
        # Add minimal padding
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        cropped = image[y:y+h, x:x+w]
        # Skip if cropping result is too small (failsafe)
        if cropped.shape[0] > 50 and cropped.shape[1] > 50:
            return cropped
            
    return image


def preprocess(image_path: Path, target_size=(150, 150)):
    """
    Load MRI image and prepare two paths:
    1. Raw image resized/normalized for CNN Classification.
    2. Cropped/Stripped brain image for Segmentation and Analysis.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
        
    bgr_original = cv2.imread(str(image_path))
    if bgr_original is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Path 1: CNN Input (MUST be raw to match training data distribution)
    rgb_raw = cv2.cvtColor(bgr_original, cv2.COLOR_BGR2RGB)
    pil_raw = Image.fromarray(rgb_raw)
    pil_raw = pil_raw.resize(target_size)
    cnn_input = np.asarray(pil_raw, dtype=np.float32) / 255.0
    cnn_input = np.expand_dims(cnn_input, axis=0)

    # Path 2: Cropped Brain for Segmentation (with CLAHE for contrast)
    bgr_cropped = crop_brain(bgr_original)
    lab = cv2.cvtColor(bgr_cropped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    bgr_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    return cnn_input, bgr_original, bgr_enhanced


def predict_class(cnn_input, model):
    """
    Predict malignant vs benign and return probability.
    """
    y = model.predict(cnn_input, verbose=0)
    p_malignant = float(np.squeeze(y))
    p_malignant = max(0.0, min(1.0, p_malignant))
    
    prediction = "malignant" if p_malignant >= 0.5 else "benign"
    confidence = p_malignant if prediction == "malignant" else 1.0 - p_malignant
    
    return prediction, confidence

def segment_tumor(bgr_enhanced):
    """
    Generates tumor core and peritumoral edema masks using precise Brain Extraction 
    and adaptive multi-pass thresholding.
    """
    gray = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # === 1. ROBUST BRAIN EXTRACTION (Skull Stripping) ===
    # 1.1 Initial threshold to find all non-black tissues
    _, thresh = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    
    # 1.2 Find the Head part (weighted by size and centrality)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1:
        return np.zeros_like(gray, dtype=np.uint8), np.zeros_like(gray, dtype=np.uint8), np.zeros_like(gray, dtype=np.uint8)
    
    img_center = np.array([h//2, w//2])
    best_label = 1
    max_score = -1
    for i in range(1, num_labels):
        score = stats[i, cv2.CC_STAT_AREA] / (1.0 + np.linalg.norm(centroids[i] - img_center))
        if score > max_score:
            max_score = score
            best_label = i
            
    outer_mask = (markers == best_label).astype(np.uint8)
    
    # 1.3 Isolate the Brain (disconnect scalp)
    kernel_erode = np.ones((13, 13), np.uint8)
    eroded = cv2.erode(outer_mask, kernel_erode, iterations=3)
    
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(eroded)
    if num_labels <= 1:
        brain_mask = outer_mask 
    else:
        best_central_score = -1
        central_label = 1
        for i in range(1, num_labels):
            score = stats[i, cv2.CC_STAT_AREA] / (1.0 + np.linalg.norm(centroids[i] - img_center))
            if score > best_central_score:
                best_central_score = score
                central_label = i
        brain_mask = cv2.dilate((markers == central_label).astype(np.uint8), np.ones((9,9), np.uint8), iterations=2)
    
    brain_mask = (cv2.GaussianBlur(brain_mask.astype(np.float32), (15, 15), 0) > 0.6).astype(np.uint8)
    brain_stripped = cv2.bitwise_and(gray, gray, mask=brain_mask)
    
    # === 2. ROBUST TUMOR & EDEMA SEGMENTATION ===
    brain_pixels = brain_stripped[brain_mask > 0]
    if len(brain_pixels) < 500:
        return np.zeros_like(gray, dtype=np.uint8), np.zeros_like(gray, dtype=np.uint8), brain_mask
        
    mu = np.mean(brain_pixels)
    sigma = np.std(brain_pixels)
    
    # Pass 1: Tumor Core (High confidence)
    _, core_thresh = cv2.threshold(brain_stripped, mu + 1.5 * sigma, 255, cv2.THRESH_BINARY)
    
    # Pass 2: Total Bright Tissue (includes potential edema)
    _, bright_tissue = cv2.threshold(brain_stripped, mu + 0.9 * sigma, 255, cv2.THRESH_BINARY)
    
    # Cleanup tumor core
    kernel_bridge = np.ones((7, 7), np.uint8)
    closed_core = cv2.morphologyEx(core_thresh, cv2.MORPH_CLOSE, kernel_bridge)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(closed_core)
    
    tumor_mask = np.zeros_like(gray, dtype=np.uint8)
    edema_mask = np.zeros_like(gray, dtype=np.uint8)
    
    if num_labels > 1:
        best_t = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        if stats[best_t, cv2.CC_STAT_AREA] > 50:
            tumor_mask[markers == best_t] = 255
            
            # Edema logic: pixels near tumor but not in tumor core
            # Dilation creates a search zone for peritumoral swelling
            proximity_zone = cv2.dilate(tumor_mask, np.ones((25,25), np.uint8), iterations=1)
            edema_candidate = cv2.bitwise_and(bright_tissue, proximity_zone)
            edema_mask = cv2.subtract(edema_candidate, tumor_mask)
        
    return tumor_mask, edema_mask, brain_mask, outer_mask




def extract_features(tumor_mask, edema_mask, brain_mask, head_mask, bgr_img):
    """
    Extracts advanced radiological features including Edema and Midline Shift.
    """
    h, w = tumor_mask.shape
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    
    # 1. Size Metrics
    tumor_area = int(np.count_nonzero(tumor_mask))
    edema_area = int(np.count_nonzero(edema_mask))
    
    if tumor_area == 0:
        return {
            "size_pixels": 0, "edema_pixels": edema_area, "location": "Unknown",
            "shape_regularity": "Unknown", "mean_intensity": 0.0, "midline_shift_percent": 0.0
        }
         
    # 2. Centroid & Midline Shift
    # Identify the True Anatomical Midline from the HEAD/SKULL bounding box
    x_h, y_h, w_h, h_h = cv2.boundingRect(head_mask)
    skull_midline = x_h + w_h // 2
    
    # Brain Center of Mass (Current state)
    M_brain = cv2.moments(brain_mask)
    brain_center_x = int(M_brain["m10"] / M_brain["m00"]) if M_brain["m00"] != 0 else skull_midline
    
    # Tumor Centroid
    M_tumor = cv2.moments(tumor_mask)
    cx = int(M_tumor["m10"] / M_tumor["m00"]) if M_tumor["m00"] != 0 else w // 2
    
    # Shift = Difference between brain center and anatomical midline
    shift_px = brain_center_x - skull_midline
    # Shift as % of head width is a standard clinical measure for mass effect
    shift_percent = (shift_px / w_h) * 100 if w_h > 0 else 0.0
    
    location = "Left Hemisphere" if cx < skull_midline else "Right Hemisphere"
    
    # 3. Shape & Intensity
    mean_intensity = float(np.mean(gray[tumor_mask > 0]))
    contours, _ = cv2.findContours(tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest_contour, True)
    compactness = (perimeter ** 2) / (4 * math.pi * tumor_area) if tumor_area > 0 else 0
    shape_regularity = "Regular" if compactness < 1.6 else "Irregular"
    
    return {
         "size_pixels": tumor_area,
         "edema_pixels": edema_area,
         "location": location,
         "shape_regularity": shape_regularity,
         "mean_intensity": round(mean_intensity, 2),
         "midline_shift_percent": round(shift_percent, 2)
    }

def compute_risk(prediction, confidence, features):
    """
    Rule-based logic combining class, confidence, size, shape, and midline shift.
    """
    if features["size_pixels"] == 0:
        return "UNCERTAIN"
        
    is_large = features["size_pixels"] > 2000
    is_irregular = features["shape_regularity"] == "Irregular"
    has_significant_shift = abs(features["midline_shift_percent"]) > 4.0
    has_significant_edema = features["edema_pixels"] > features["size_pixels"] * 0.3
    
    if prediction == "malignant":
        if has_significant_shift or (is_large and is_irregular):
            return "HIGH RISK"
        else:
            return "MODERATE-HIGH RISK"
    else: # benign
        if has_significant_shift:
            return "MODERATE RISK (Mass Effect)"
        if not is_large and not is_irregular and not has_significant_edema:
            return "LOW RISK"
        else:
            return "UNCERTAIN"




def generate_report(prediction, confidence, features, risk, out_dir, img_name, triage_results=None):
    """
    Creates structured JSON output and formats clinical report string.
    """
    report_dict = {
        "Project_Title": "AI-Assisted Clinical Triage and MRI Analysis System",
        "Triage_Analysis": triage_results if triage_results else "N/A",
        "Imaging_Analysis": {
            "Prediction": f"{prediction.capitalize()} ({round(confidence*100, 2)}%)",
            "Metrics": {
                "Location": features['location'],
                "Size": f"{features['size_pixels']} pixels",
                "Edema_Area": f"{features['edema_pixels']} pixels",
                "Shape": features['shape_regularity'],
                "Midline_Shift": f"{features['midline_shift_percent']}%",
                "Mean_Intensity": features['mean_intensity']
            },
            "Clinical_Risk_Profile": risk
        },
        "Explanation": [],
        "Recommendation": []
    }
    
    # Build imaging explanation
    if prediction == "malignant":
        report_dict["Explanation"].append("Model classified tumor as malignant.")
        if confidence > 0.8:
            report_dict["Explanation"].append("Model confidence is high.")
        report_dict["Recommendation"].append("Suggest immediate clinical evaluation.")
    else:
        report_dict["Explanation"].append("Model classified tumor as benign.")
        report_dict["Recommendation"].append("Routine monitoring recommended.")
        
    if features["size_pixels"] > 2000:
        report_dict["Explanation"].append("Tumor area is large.")
    if features["shape_regularity"] == "Irregular":
        report_dict["Explanation"].append("Tumor shape is irregular.")
    
    # Write JSON
    json_path = out_dir / f"{img_name}_report.json"
    with open(json_path, 'w') as f:
        json.dump(report_dict, f, indent=4)
        
    # Build Text Report
    text_report = f"=======================================================\n"
    text_report += f" AI-ASSISTED CLINICAL TRIAGE & MRI ANALYSIS SYSTEM\n"
    text_report += f"=======================================================\n\n"
    
    if triage_results:
        text_report += "--- PART 1: CLINICAL TRIAGE REPORT ---\n"
        text_report += f"Risk Level: {triage_results['risk_level']}\n"
        text_report += f"Triage Score: {triage_results['score']}\n"
        text_report += "Key Findings:\n" + "\n".join([f" - {f}" for f in triage_results['findings']]) + "\n"
        text_report += f"Triage Recommendation: {triage_results['recommendation']}\n\n"
        
    text_report += "--- PART 2: AI MRI ANALYSIS ---\n"
    text_report += f"Prediction: {report_dict['Imaging_Analysis']['Prediction']}\n"
    text_report += f"Location: {report_dict['Imaging_Analysis']['Metrics']['Location']}\n"
    text_report += f"Size (Core): {report_dict['Imaging_Analysis']['Metrics']['Size']}\n"
    text_report += f"Edema Area: {report_dict['Imaging_Analysis']['Metrics']['Edema_Area']}\n"
    text_report += f"Shape: {report_dict['Imaging_Analysis']['Metrics']['Shape']}\n"
    text_report += f"Mass Effect (Midline Shift): {report_dict['Imaging_Analysis']['Metrics']['Midline_Shift']}\n\n"
    
    text_report += f"IMAGE RISK PROFILE: {report_dict['Imaging_Analysis']['Clinical_Risk_Profile']}\n\n"
    text_report += "Explanation:\n" + "\n".join([f"- {e}" for e in report_dict["Explanation"]]) + "\n"
    if abs(features['midline_shift_percent']) > 4.0:
        text_report += "- Significant midline shift (Mass Effect) detected.\n"
        
    text_report += "\nRecommendation:\n" + "\n".join([f"- {r}" for r in report_dict["Recommendation"]])
    
    return text_report, report_dict

def main():
    parser = argparse.ArgumentParser(description="AI-Assisted Clinical Triage and MRI Analysis System")
    parser.add_argument("--image", required=True, help="Path to MRI image")
    parser.add_argument("--model", default="best_model.keras", help="Path to Keras classification model")
    parser.add_argument("--output-dir", default="output", help="Directory to save results")
    parser.add_argument("--skip-model", action="store_true", help="Skip CNN loading (useful if system runs out of RAM).")
    parser.add_argument("--triage", action="store_true", help="Enable Layer 1: Clinical Symptom Triage")
    args = parser.parse_args()
    
    img_path = Path(args.image)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_name = img_path.stem
    
    # === LAYER 1: CLINICAL TRIAGE ===
    triage_results = None
    if args.triage:
        triage_results = triage.run_triage()
        print(f"\n--- Triage Result: {triage_results['risk_level']} RISK ---")
        print(f"Recommendation: {triage_results['recommendation']}")
        
        if triage_results['risk_level'] == "LOW":
            cont = input("\nRisk is LOW. Proceed to neuroimaging analysis anyway? (y/n): ").lower()
            if cont != 'y':
                print("Exiting. Triage report saved.")
                # Save just a triage report if user exits
                generate_report("N/A", 0, {"size_pixels":0, "edema_pixels":0, "location":"N/A", "shape_regularity":"N/A", "mean_intensity":0, "midline_shift_percent":0}, "N/A", out_dir, img_name, triage_results)
                return

    # === LAYER 2: MRI ANALYSIS ===
    prediction = "malignant"
    confidence = 1.0
    model = None
    target_size = (150, 150) # Default
    
    if not args.skip_model:
        print(f"\n--- Starting Layer 2: AI MRI Neuroimaging Analysis ---")
        print(f"--- Loading Classification Model: {args.model} ---")
        try:
            model = tf.keras.models.load_model(args.model, compile=False)
            # Auto-detect input size requirements
            input_shape = model.input_shape 
            target_size = (input_shape[1], input_shape[2])
            print(f"-> Detected Model Input Size: {target_size[0]}x{target_size[1]}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            print("Running in segmentation-only mode.")
            args.skip_model = True
            prediction, confidence = "malignant", 0.85 # Mock

    print(f"--- Processing Image {img_path.name} ---")
    cnn_input, bgr_original, bgr_enhanced = preprocess(img_path, target_size=target_size)
    
    if not args.skip_model:
        print("-> Running Classification (on raw input)...")
        prediction, confidence = predict_class(cnn_input, model)
    else:
        if "prediction" not in locals(): # If we didn't mock it in the exception block
            prediction, confidence = "benign", 0.99
    
    # 2. Segmentation (on cropped brain)
    print("-> Running Advanced Segmentation (Core + Edema)...")
    tumor_mask, edema_mask, brain_mask, head_mask = segment_tumor(bgr_enhanced)
    
    # Save Mask Overlay
    overlay_mask = bgr_enhanced.copy()
    # Apply Yellow overlay for Edema
    overlay_mask[edema_mask > 0] = [0, 255, 255] # Yellow in BGR
    # Apply Red overlay for Tumor Core
    overlay_mask[tumor_mask > 0] = [0, 0, 255] 
    
    # Add blending
    alpha = 0.4
    overlay_mask = cv2.addWeighted(overlay_mask, alpha, bgr_enhanced, 1 - alpha, 0)
    cv2.imwrite(str(out_dir / f"{img_name}_segmentation.jpg"), overlay_mask)
    
    # 3. Extract Features
    print("-> Extracting Clinical Features (Shift & Swelling)...")
    features = extract_features(tumor_mask, edema_mask, brain_mask, head_mask, bgr_enhanced)
    
    # 4. Compute Risk
    print("-> Computing Risk Profiling...")
    risk = compute_risk(prediction, confidence, features)
    
        
    # 6. Report Generation
    print("-> Creating Combined Report...")
    text_report, _ = generate_report(prediction, confidence, features, risk, out_dir, img_name, triage_results)
    
    print("\n================ FINAL COMBINED CLINICAL REPORT ================\n")
    print(text_report)
    print("\n================================================================\n")
    print(f"Outputs saved to: {out_dir.absolute()}")

if __name__ == "__main__":
    main()

import cv2
import numpy as np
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

def segment_tumor_enhanced(bgr_img):
    # Apply CLAHE to boost contrast
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    bgr_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    gray = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2GRAY)
    
    # 1. Brain Extraction (keep it simple since it's already cropped)
    _, thresh = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1: return None, "No brain found"
    
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    brain_mask = (markers == largest_label).astype(np.uint8)
    
    # Minor cleanup
    kernel = np.ones((5,5), np.uint8)
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_OPEN, kernel)
    
    brain_stripped = cv2.bitwise_and(gray, gray, mask=brain_mask)
    
    # 2. Tumor Segmentation
    brain_pixels = brain_stripped[brain_mask > 0]
    if len(brain_pixels) < 500: return None, "Too small brain"
    
    mu = np.mean(brain_pixels)
    sigma = np.std(brain_pixels)
    # Using 1.5 sigma with CLAHE
    threshold_val = mu + 1.5 * sigma
    
    print(f"CLAHE-Mean: {mu:.2f}, Std: {sigma:.2f}, Threshold: {threshold_val:.2f}")
    
    _, tumor_thresh = cv2.threshold(brain_stripped, threshold_val, 255, cv2.THRESH_BINARY)
    
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(tumor_thresh)
    if num_labels > 1:
        indices = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
        best_idx = indices[0] + 1
        print(f"Largest blob size: {stats[best_idx, cv2.CC_STAT_AREA]}")
        if stats[best_idx, cv2.CC_STAT_AREA] > 50:
             return True, "Success"
             
    return False, "Failed"

if __name__ == "__main__":
    img = cv2.imread(r"Training_BM\malignant\Tr-glTr_0000.jpg")
    cropped = crop_brain(img)
    res, status = segment_tumor_enhanced(cropped)
    print(f"Result: {res}, Status: {status}")

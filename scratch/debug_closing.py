import cv2
import numpy as np

def debug_segmentation_v3(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(gray)
    
    # 2. Brain Mask (Simple for now)
    _, thresh = cv2.threshold(gray_enhanced, 35, 255, cv2.THRESH_BINARY)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1: return
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    brain_mask = (markers == largest_label).astype(np.uint8)
    brain_stripped = cv2.bitwise_and(gray_enhanced, gray_enhanced, mask=brain_mask)
    
    # 3. Tumor Detection
    brain_pixels = brain_stripped[brain_mask > 0]
    mu = np.mean(brain_pixels)
    sigma = np.std(brain_pixels)
    thresh_val = mu + 1.2 * sigma # More relaxed
    
    _, tumor_thresh = cv2.threshold(brain_stripped, thresh_val, 255, cv2.THRESH_BINARY)
    
    # NEW: Morphological Cleanup to bridge gaps in fuzzy tumors
    kernel = np.ones((7, 7), np.uint8)
    closed = cv2.morphologyEx(tumor_thresh, cv2.MORPH_CLOSE, kernel)
    
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(closed)
    if num_labels > 1:
        best_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        print(f"Largest Component Area after Closing: {stats[best_idx, cv2.CC_STAT_AREA]}")
    else:
        print("Nothing found.")

if __name__ == "__main__":
    debug_segmentation_v3(r"Training_BM\malignant\Tr-gl_0023.jpg")

import cv2
import numpy as np

def debug_segmentation_v2(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(gray)
    
    # Simple Brain Extraction (to keep it clean)
    _, thresh = cv2.threshold(gray_enhanced, 35, 255, cv2.THRESH_BINARY)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1: return "Fail: No brain"
    
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    brain_mask = (markers == largest_label).astype(np.uint8)
    
    brain_pixels = gray_enhanced[brain_mask > 0]
    
    # Method 1: Current Sigma Threshold
    mu = np.mean(brain_pixels)
    sigma = np.std(brain_pixels)
    thresh_val = mu + 1.5 * sigma
    _, mask_sigma = cv2.threshold(gray_enhanced, thresh_val, 255, cv2.THRESH_BINARY)
    mask_sigma = cv2.bitwise_and(mask_sigma, mask_sigma, mask=brain_mask)
    area_sigma = np.count_nonzero(mask_sigma)
    
    # Method 2: Otsu's Threshold within brain
    # Mask out the background for Otsu
    brain_masked_for_otsu = gray_enhanced.copy()
    brain_masked_for_otsu[brain_mask == 0] = 0
    _, mask_otsu = cv2.threshold(brain_masked_for_otsu, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    area_otsu = np.count_nonzero(mask_otsu)

    print(f"Stats: mu={mu:.2f}, sigma={sigma:.2f}, thresh={thresh_val:.2f}")
    print(f"Sigma Area: {area_sigma}")
    print(f"Otsu Area: {area_otsu}")
    
    # Method 3: Adaptive thresholding (local)
    mask_adaptive = cv2.adaptiveThreshold(gray_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    mask_adaptive = cv2.bitwise_and(mask_adaptive, mask_adaptive, mask=brain_mask)
    
    return "Analyzed"

if __name__ == "__main__":
    debug_segmentation_v2(r"Training_BM\malignant\Tr-gl_0023.jpg")

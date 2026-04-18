import cv2
import numpy as np

def test_advanced_features(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # --- 1. Robust Skull Stripping (Pre-req) ---
    _, thresh = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1: return
    img_center = np.array([h//2, w//2])
    best_label = 1
    max_score = -1
    for i in range(1, num_labels):
        score = stats[i, cv2.CC_STAT_AREA] / (1.0 + np.linalg.norm(centroids[i] - img_center))
        if score > max_score:
            max_score = score
            best_label = i
    outer_mask = (markers == best_label).astype(np.uint8)
    
    # Find geometric center of the HEAD/SKULL
    x_s, y_s, w_s, h_s = cv2.boundingRect(outer_mask)
    skull_midline = x_s + w_s // 2
    
    # Brain extraction
    kernel = np.ones((11,11), np.uint8)
    eroded = cv2.erode(outer_mask, kernel, iterations=3)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(eroded)
    if num_labels <= 1: 
        brain_mask = outer_mask
    else:
        best_idx = 1 + np.argmin([np.linalg.norm(centroids[l] - img_center) for l in range(1, num_labels)])
        brain_mask = cv2.dilate((markers == best_idx).astype(np.uint8), kernel, iterations=2)
    brain_mask = (cv2.GaussianBlur(brain_mask.astype(np.float32), (15,15), 0) > 0.6).astype(np.uint8)
    
    brain_stripped = cv2.bitwise_and(gray, gray, mask=brain_mask)
    brain_pixels = brain_stripped[brain_mask > 0]
    mu, sigma = np.mean(brain_pixels), np.std(brain_pixels)
    
    # --- 2. Feature 1: Midline Shift (Mass Effect) ---
    # Find center of mass of the BRAIN CORE
    M = cv2.moments(brain_mask)
    if M["m00"] != 0:
        brain_center_x = int(M["m10"] / M["m00"])
    else:
        brain_center_x = skull_midline
        
    shift_px = brain_center_x - skull_midline
    shift_percent = (shift_px / w_s) * 100
    print(f"Midline Shift: {shift_px}px ({shift_percent:.2f}% of brain width)")

    # --- 3. Feature 2: Peritumoral Edema ---
    # Primary Tumor Core (High confidence)
    _, tumor_core = cv2.threshold(brain_stripped, mu + 1.5 * sigma, 255, cv2.THRESH_BINARY)
    # Secondary "Bright Tissue" (Potential Edema + Tumor)
    _, bright_tissue = cv2.threshold(brain_stripped, mu + 0.8 * sigma, 255, cv2.THRESH_BINARY)
    
    # Cleanup tumor core
    kernel_bridge = np.ones((7,7), np.uint8)
    tumor_core = cv2.morphologyEx(tumor_core, cv2.MORPH_CLOSE, kernel_bridge)
    
    # Edema = (Bright Tissue - Tumor Core) within proximity
    # Find the largest tumor component
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(tumor_core)
    if num_labels > 1:
        best_t = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        tumor_mask = (markers == best_t).astype(np.uint8) * 255
        
        # Grow the tumor mask to find neighbors
        neighbor_zone = cv2.dilate(tumor_mask, np.ones((25,25), np.uint8), iterations=1)
        edema_candidate = cv2.bitwise_and(bright_tissue, neighbor_zone)
        edema_mask = cv2.subtract(edema_candidate, tumor_mask)
        
        edema_area = np.count_nonzero(edema_mask)
        print(f"Primary Tumor Area: {np.count_nonzero(tumor_mask)}px")
        print(f"Peritumoral Edema Area: {edema_area}px")
    else:
        print("No tumor detected for edema analysis.")

if __name__ == "__main__":
    print("Testing on Tr-glTr_0000.jpg (large tumor)...")
    test_advanced_features(r"Training_BM\malignant\Tr-glTr_0000.jpg")
    print("\nTesting on Tr-gl_0023.jpg (offset/coronal)...")
    test_advanced_features(r"Training_BM\malignant\Tr-gl_0023.jpg")

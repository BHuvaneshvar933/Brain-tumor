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

def segment_tumor_debug(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # 1. Brain Extraction
    _, thresh = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    if num_labels <= 1: return None, "No units found at thresh 35"
    
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    outer_mask = (markers == largest_label).astype(np.uint8)
    
    kernel_erode = np.ones((11, 11), np.uint8)
    eroded = cv2.erode(outer_mask, kernel_erode, iterations=3)
    
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(eroded)
    if num_labels <= 1:
        print("Erosion killed everything! Falling back to un-eroded.")
        brain_mask = outer_mask
    else:
        img_center = np.array([h//2, w//2])
        dists = [np.linalg.norm(centroids[l] - img_center) for l in range(1, num_labels)]
        central_label = 1 + np.argmin(dists)
        brain_mask = (markers == central_label).astype(np.uint8)
        brain_mask = cv2.dilate(brain_mask, kernel_erode, iterations=2)
    
    brain_mask = cv2.GaussianBlur(brain_mask.astype(np.float32), (15, 15), 0)
    brain_mask = (brain_mask > 0.5).astype(np.uint8)
    brain_stripped = cv2.bitwise_and(gray, gray, mask=brain_mask)
    
    brain_pixels = brain_stripped[brain_mask > 0]
    if len(brain_pixels) < 500: return None, f"Too few brain pixels ({len(brain_pixels)})"
    
    mu = np.mean(brain_pixels)
    sigma = np.std(brain_pixels)
    threshold_val = mu + 1.7 * sigma
    
    print(f"Mean: {mu:.2f}, Std: {sigma:.2f}, Threshold: {threshold_val:.2f}")
    
    _, tumor_thresh = cv2.threshold(brain_stripped, threshold_val, 255, cv2.THRESH_BINARY)
    
    num_labels, markers, stats, centroids = cv2.connectedComponentsWithStats(tumor_thresh)
    if num_labels > 1:
        indices = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
        best_idx = indices[0] + 1
        print(f"Blob size: {stats[best_idx, cv2.CC_STAT_AREA]}")
        if stats[best_idx, cv2.CC_STAT_AREA] > 100:
             return True, "Success"
    return False, "No tumor mask"

if __name__ == "__main__":
    img_path = r"Training_BM\malignant\Tr-glTr_0000.jpg"
    img = cv2.imread(img_path)
    cropped = crop_brain(img)
    print(f"Cropped shape: {cropped.shape}")
    res, status = segment_tumor_debug(cropped)
    print(f"Result: {res}, Status: {status}")

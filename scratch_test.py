import cv2
import numpy as np

def segment_tumor(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    ret, brain_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    ret, brain_markers = cv2.connectedComponents(brain_thresh)
    marker_area = [np.sum(brain_markers == m) for m in range(np.max(brain_markers) + 1) if m != 0]
    if len(marker_area) == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    largest_component = np.argmax(marker_area) + 1
    brain_mask = (brain_markers == largest_component).astype(np.uint8)
    kernel_close = np.ones((8, 8), np.uint8)
    brain_mask_closed = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel_close)
    brain_stripped_bgr = bgr_img.copy()
    brain_stripped_bgr[brain_mask_closed == 0] = (0, 0, 0)
    gray_stripped = cv2.cvtColor(brain_stripped_bgr, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray_stripped, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    img_watershed = brain_stripped_bgr.copy()
    markers = cv2.watershed(img_watershed, markers)
    tumor_areas = [np.sum(markers == m) for m in range(np.max(markers) + 1) if m > 1]
    if len(tumor_areas) > 0:
        largest_tumor_component = np.argmax(tumor_areas) + 2
        tumor_mask = np.uint8(markers == largest_tumor_component) * 255
    else:
        tumor_mask = np.zeros_like(gray, dtype=np.uint8)
    return tumor_mask

if __name__ == '__main__':
    img_path = r'C:\Users\bhuva\Desktop\Brain-Tumours-Classification-CNN-master\Training_BM\malignant\Tr-glTr_0000.jpg'
    bgr_img = cv2.imread(img_path)
    mask = segment_tumor(bgr_img)
    print("Mask generated successfully. Non-zero pixels:", np.count_nonzero(mask))

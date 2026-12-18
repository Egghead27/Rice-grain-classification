import cv2
import numpy as np

MIN_AREA = 200                 
MAX_AREA_FRAC = 0.9            


def segment_grain(img_bgr):
    h, w = img_bgr.shape[:2]

    # Blur and Grayscale
    blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # Tresholding
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Border inverting
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:
        mask = cv2.bitwise_not(mask)

    # fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Outline
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, np.zeros_like(mask), False

    biggest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [biggest], -1, 255, thickness=cv2.FILLED)

    area = cv2.contourArea(biggest)
    ok = MIN_AREA <= area <= MAX_AREA_FRAC * h * w
    return gray, clean, ok
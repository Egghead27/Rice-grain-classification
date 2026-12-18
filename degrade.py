"""Simulated image degradations used for the robustness tests."""
import cv2
import numpy as np

DEGRADATIONS = {
    "noise":      [10, 25, 50],          # Gaussian sigma
    "blur":       [3, 7, 11],            # kernel size
    "brightness": [-60, -30, 30, 60],    # added to every pixel (0-255 scale)
    "jpeg":       [50, 20, 5],           # JPEG quality (lower = worse)
    "rotation":   [45, 90],              # degrees
}


def apply_degradation(img, kind, level):
    if kind == "noise":
        rng = np.random.default_rng(int(img.sum()) % (2 ** 32))   # reproducible per image
        out = img.astype(np.float32) + rng.normal(0, level, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(img, (level, level), 0)
    if kind == "brightness":
        return np.clip(img.astype(np.int16) + level, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if kind == "rotation":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), level, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderValue=(0, 0, 0))
    raise ValueError(kind)

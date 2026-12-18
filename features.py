import cv2
import numpy as np
from scipy.stats import skew
from skimage.measure import regionprops
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from preprocessing import segment_grain

SHAPE_NAMES = ["area", "perimeter", "major_axis", "minor_axis",
               "eccentricity", "aspect_ratio", "solidity"]
COLOR_NAMES = [f"{sp}_{ch}_{st}"
               for sp, chans in (("hsv", "hsv"), ("lab", "lab"))
               for st in ("mean", "std", "skew")
               for ch in chans]
TEXTURE_NAMES = ["glcm_contrast", "glcm_correlation", "glcm_energy", "glcm_homogeneity"] + \
                [f"lbp_{i}" for i in range(10)]
FEATURE_NAMES = SHAPE_NAMES + COLOR_NAMES + TEXTURE_NAMES
N_FEATURES = len(FEATURE_NAMES)  # 39

_s, _c = len(SHAPE_NAMES), len(COLOR_NAMES)
FEATURE_SETS = {
    "shape":    list(range(0, _s)),
    "color":    list(range(_s, _s + _c)),
    "texture":  list(range(_s + _c, N_FEATURES)),
    "combined": list(range(N_FEATURES)),
}


def shape_features(mask):
    p = regionprops((mask > 0).astype(np.uint8))[0]
    major, minor = p.axis_major_length, p.axis_minor_length
    return [p.area, p.perimeter, major, minor, p.eccentricity,
            major / minor if minor > 0 else 0.0, p.solidity]


def color_features(img, mask):
    feats = []
    sel = mask > 0
    for conv in (cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2LAB):
        pix = cv2.cvtColor(img, conv)[sel].astype(float)   # grain pixels only, shape (N, 3)
        feats += list(pix.mean(axis=0)) + list(pix.std(axis=0)) + list(skew(pix, axis=0))
    return feats


def texture_features(gray, mask):
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = gray[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1] > 0
    crop[~m] = 0

    q = (crop // 8).astype(np.uint8)                       # 256 -> 32 gray levels
    glcm = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    g = [graycoprops(glcm, p).mean() for p in ("contrast", "correlation", "energy", "homogeneity")]

    lbp = local_binary_pattern(crop, 8, 1, method="uniform")
    hist, _ = np.histogram(lbp[m], bins=10, range=(0, 10), density=True)
    return g + list(hist)


def extract_with_mask(img):
    """Returns (feature_vector, ok, mask). Vector is all-NaN if segmentation failed."""
    _, mask, ok = segment_grain(img)
    if not ok:
        return np.full(N_FEATURES, np.nan), False, mask
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)           # un-blurred, keeps fine texture
    vec = shape_features(mask) + color_features(img, mask) + texture_features(gray, mask)
    return np.nan_to_num(np.array(vec, dtype=float)), True, mask


def extract_features(img):
    vec, ok, _ = extract_with_mask(img)
    return vec, ok

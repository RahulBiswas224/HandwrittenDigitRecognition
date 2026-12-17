"""Step 1 - preprocessing: grayscale, noise removal, binarisation, morphological clean-up."""
import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def remove_noise(gray: np.ndarray, median_ksize: int = 3, gaussian_sigma: float = 1.0) -> np.ndarray:
    """Median filter (kills salt-and-pepper) followed by a light Gaussian blur (kills Gaussian noise)."""
    out = cv2.medianBlur(gray, median_ksize) if median_ksize else gray
    if gaussian_sigma:
        out = cv2.GaussianBlur(out, (0, 0), gaussian_sigma)
    return out


def binarize(gray: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Return a mask with INK = 255 and paper = 0.

    'otsu'     global threshold (best on evenly lit scans)
    'adaptive' local Gaussian threshold (robust to uneven illumination / shadows)
    """
    if method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 12)
    return bw


def clean_mask(bw: np.ndarray, open_ksize: int = 2) -> np.ndarray:
    """Morphological opening removes isolated specks; closing mends tiny stroke gaps."""
    if open_ksize:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k2)


def preprocess(img: np.ndarray, denoise: bool = True, method: str = "adaptive"):
    """Full preprocessing chain; returns (gray, denoised, binary_mask)."""
    gray = to_gray(img)
    den = remove_noise(gray) if denoise else gray
    bw = binarize(den, method)
    if denoise:
        bw = clean_mask(bw)
    return gray, den, bw

"""Grain segmentation for optical micrographs (issue #3).

Pipeline: grayscale -> CLAHE contrast -> Otsu threshold -> morphological clean-up.

Run the tests with: python -m pytest -q
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return an 8-bit single-channel image. Colour micrographs are BGR (OpenCV order)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preprocess(gray: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    """Even out illumination and boost local contrast so grain boundaries stand out.

    CLAHE = Contrast Limited Adaptive Histogram Equalisation. It equalises the
    histogram in small tiles instead of over the whole image, and the 'clip limit'
    stops it from amplifying noise.
    """
    if not use_clahe:
        return gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def segment(gray: np.ndarray) -> np.ndarray:
    """Return a binary mask: 255 = grain boundary, 0 = grain interior.

    Etched grain boundaries are usually DARK lines on a lighter background.
    Otsu's method picks the threshold that best separates two intensity groups
    by minimising the within-class variance, so no manual threshold is needed.
    """
    # Light blur to suppress speckle noise before thresholding.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Otsu picks the threshold itself; INV makes dark boundaries white (255).
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Morphological opening removes white specks smaller than the 3x3 kernel.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def make_synthetic_grid(size: int = 200, spacing: int = 40, thickness: int = 3) -> np.ndarray:
    """Synthetic 'micrograph': light background with a square grid of dark boundaries.

    Used by the tests because the correct answer is known exactly.
    """
    img = np.full((size, size), 200, dtype=np.uint8)
    for pos in range(spacing // 2, size, spacing):
        img[pos : pos + thickness, :] = 40
        img[:, pos : pos + thickness] = 40
    return img

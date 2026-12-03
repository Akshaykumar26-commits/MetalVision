"""Grain segmentation for optical micrographs (issue #3).

Pipeline: grayscale -> CLAHE contrast -> Otsu threshold -> morphological clean-up.

Each function below has a docstring that says WHAT to do. The lines marked
TODO(you) are the learning part: type them yourself, run the test, and make sure
you can explain each one in an interview.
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
    # TODO(you): if use_clahe is False, return `gray` unchanged.
    # TODO(you): create `clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`
    #            and return `clahe.apply(gray)`.
    raise NotImplementedError


def segment(gray: np.ndarray) -> np.ndarray:
    """Return a binary mask: 255 = grain boundary, 0 = grain interior.

    Etched grain boundaries are usually DARK lines on a lighter background.
    Otsu's method picks the threshold that best separates two intensity groups
    by minimising the within-class variance, so no manual threshold is needed.
    """
    # TODO(you): blur lightly first to suppress noise: cv2.GaussianBlur(gray, (5, 5), 0)
    # TODO(you): threshold with Otsu, inverted so dark boundaries become white:
    #            _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # TODO(you): remove tiny specks with a morphological opening using a 3x3 kernel:
    #            kernel = np.ones((3, 3), np.uint8); cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # TODO(you): return the cleaned mask (dtype uint8, values 0 or 255).
    raise NotImplementedError


def make_synthetic_grid(size: int = 200, spacing: int = 40, thickness: int = 3) -> np.ndarray:
    """Synthetic 'micrograph': light background with a square grid of dark boundaries.

    Used by the tests because the correct answer is known exactly.
    """
    img = np.full((size, size), 200, dtype=np.uint8)
    for pos in range(spacing // 2, size, spacing):
        img[pos : pos + thickness, :] = 40
        img[:, pos : pos + thickness] = 40
    return img

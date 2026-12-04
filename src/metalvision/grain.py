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


def count_intercepts(mask: np.ndarray, n_lines: int = 20, axis: str = "both") -> tuple[int, int]:
    """Count grain-boundary crossings along straight test lines (Heyn intercept method).

    `mask` is the binary output of `segment` (255 = boundary). Test lines are evenly
    spaced rows (and columns when axis="both"). Every run of white pixels along a
    line is ONE boundary crossing, so a boundary that is several pixels thick is
    still counted once.

    Returns (n_intercepts, total_line_length_px).
    """
    if axis not in {"both", "horizontal", "vertical"}:
        raise ValueError("axis must be 'both', 'horizontal' or 'vertical'")
    binary = (mask > 0).astype(np.int8)
    h, w = binary.shape
    n_intercepts = 0
    total_length = 0

    def crossings(line: np.ndarray) -> int:
        # A crossing starts where the line goes from 0 to 1; add one if it starts on a boundary.
        starts = int(np.count_nonzero(np.diff(line) == 1))
        return starts + int(line[0] == 1)

    if axis in {"both", "horizontal"}:
        for r in np.linspace(0, h - 1, n_lines + 2, dtype=int)[1:-1]:
            n_intercepts += crossings(binary[r, :])
            total_length += w
    if axis in {"both", "vertical"}:
        for c in np.linspace(0, w - 1, n_lines + 2, dtype=int)[1:-1]:
            n_intercepts += crossings(binary[:, c])
            total_length += h
    return n_intercepts, total_length


def mean_intercept_length_um(mask: np.ndarray, um_per_px: float, n_lines: int = 20) -> float:
    """Mean lineal intercept (micrometres) = total test-line length / number of crossings."""
    n, length_px = count_intercepts(mask, n_lines=n_lines)
    if n == 0:
        raise ValueError("no grain boundaries found; check the mask or the threshold")
    return length_px * um_per_px / n


def astm_grain_size_number(mean_intercept_um: float) -> float:
    """ASTM E112 grain size number G from the mean lineal intercept.

    G = -6.6457 * log10(l_mm) - 3.298, with l in millimetres. Doubling the grain
    size lowers G by 2.0; a larger G means finer grains.
    """
    if mean_intercept_um <= 0:
        raise ValueError("mean intercept must be positive")
    return -6.6457 * float(np.log10(mean_intercept_um / 1000.0)) - 3.298


def analyze(image: np.ndarray, um_per_px: float = 1.0, use_clahe: bool = True, n_lines: int = 20) -> dict:
    """Full pipeline on one micrograph: boundaries -> mean intercept (um) -> ASTM grain size number.

    Returns a dict with the mask, the intercept count, mean_intercept_um and astm_g.
    Raises ValueError for a non-positive scale or when no boundaries are found.
    """
    if um_per_px <= 0:
        raise ValueError("the scale (um per pixel) must be positive")
    gray = to_gray(image)
    mask = segment(preprocess(gray, use_clahe=use_clahe))
    n, length_px = count_intercepts(mask, n_lines=n_lines)
    if n == 0:
        raise ValueError("no grain boundaries found; check the image or the threshold")
    mean_um = length_px * um_per_px / n
    return {
        "mask": mask,
        "n_intercepts": n,
        "test_line_length_px": length_px,
        "mean_intercept_um": mean_um,
        "astm_g": astm_grain_size_number(mean_um),
        "boundary_fraction": float((mask > 0).mean()),
    }


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """BGR copy of the image with detected boundaries painted red."""
    bgr = cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)
    bgr[mask > 0] = (0, 0, 255)
    return bgr

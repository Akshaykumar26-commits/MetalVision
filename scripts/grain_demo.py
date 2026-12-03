"""Reproducible demo for issue #3: segmentation quality with CLAHE on/off.

Builds a synthetic grid 'micrograph' with known boundaries, adds uneven
illumination and Gaussian noise, segments it, and scores the mask against the
known boundary pixels (IoU). Saves a before/after figure to results/.

Run:  python scripts/grain_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metalvision import grain  # noqa: E402

SEED = 0


def degrade(img: np.ndarray, rng: np.random.Generator, noise_sigma: float) -> np.ndarray:
    """Add a left-to-right illumination gradient and Gaussian noise."""
    h, w = img.shape
    gradient = np.linspace(-40, 40, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    noisy = img.astype(np.float32) + gradient + rng.normal(0, noise_sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def iou(mask: np.ndarray, truth: np.ndarray) -> float:
    a, b = mask > 0, truth > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    rng = np.random.default_rng(SEED)
    clean = grain.make_synthetic_grid()
    truth = (clean < 100).astype(np.uint8) * 255

    rows = []
    shown = None
    for sigma in (0, 10, 20):
        img = degrade(clean, rng, sigma)
        for use_clahe in (False, True):
            mask = grain.segment(grain.preprocess(img, use_clahe=use_clahe))
            score = iou(mask, truth)
            rows.append((sigma, use_clahe, score))
            if sigma == 10 and use_clahe:
                shown = (img, mask)

    print("noise_sigma  clahe   IoU")
    for sigma, use_clahe, score in rows:
        print(f"{sigma:>11}  {str(use_clahe):<6}  {score:.3f}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    img, mask = shown
    cv2.imwrite(str(out / "grain_synthetic_demo.png"), cv2.hconcat([clean, img, mask]))
    print("saved", out / "grain_synthetic_demo.png", "(clean | degraded | mask)")


if __name__ == "__main__":
    main()

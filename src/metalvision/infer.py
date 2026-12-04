"""ONNX inference for the defect classifier (issue #18).

Uses only onnxruntime + OpenCV + NumPy (no PyTorch), so the packaged .exe stays small.
The preprocessing is identical to training: greyscale, 200x200, /255, then
(x - mean) / std with the TRAIN-set mean and std stored in the model's JSON file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "mobilenet_v2_neu"
LOW_CONFIDENCE = 0.70


def resource_path(relative: str) -> Path:
    """Path to a bundled file, both in a normal checkout and inside a PyInstaller build."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / relative
    return Path(__file__).resolve().parents[2] / relative


def read_gray(path: str | Path) -> np.ndarray:
    """Read an image as 8-bit greyscale. Works with non-ASCII Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read an image from {path}")
    return img


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxDefectClassifier:
    def __init__(self, model_path: Path | None = None, meta_path: Path | None = None):
        import onnxruntime as ort

        model_path = model_path or resource_path(f"models/{MODEL_NAME}.onnx")
        meta_path = meta_path or resource_path(f"models/{MODEL_NAME}.json")
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.classes: list[str] = self.meta["classes"]
        self.size: int = int(self.meta["image_size"])
        self.mean, self.std = float(self.meta["mean"]), float(self.meta["std"])
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def preprocess(self, gray: np.ndarray) -> np.ndarray:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.shape != (self.size, self.size):
            gray = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = gray.astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return x[None, None, :, :].astype(np.float32)

    def predict(self, gray: np.ndarray) -> dict:
        logits = self.session.run(None, {"image": self.preprocess(gray)})[0][0]
        probs = softmax(logits)
        order = np.argsort(-probs)
        top = int(order[0])
        return {
            "label": self.classes[top],
            "confidence": float(probs[top]),
            "uncertain": bool(probs[top] < LOW_CONFIDENCE),
            "probs": {self.classes[i]: float(probs[i]) for i in order},
        }

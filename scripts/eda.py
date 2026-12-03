"""Exploratory data analysis of NEU-DET (issue #2).

Run from the repo root:  python scripts/eda.py
Writes results/eda_summary.json, results/eda_samples.png, results/eda_boxes.png.
"""

from __future__ import annotations

import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metalvision import data  # noqa: E402

RESULTS = ROOT / "results"
SEED = 0


def all_samples() -> list[tuple[Path, str]]:
    return data.list_samples(split="train") + data.list_samples(split="valid")


def read_boxes(image_path: Path) -> list[tuple[str, int, int, int, int, int, int]]:
    """(class, xmin, ymin, xmax, ymax, img_w, img_h) for every object in the XML."""
    root = ET.parse(data.annotation_path(image_path)).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    out = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        out.append(
            (
                obj.find("name").text,
                int(bb.find("xmin").text),
                int(bb.find("ymin").text),
                int(bb.find("xmax").text),
                int(bb.find("ymax").text),
                w,
                h,
            )
        )
    return out


def sample_grid(samples: list[tuple[Path, str]], per_class: int = 6) -> Path:
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(data.CLASSES), per_class, figsize=(per_class * 1.6, len(data.CLASSES) * 1.7))
    for r, cls in enumerate(data.CLASSES):
        paths = [p for p, c in samples if c == cls]
        for c, idx in enumerate(rng.choice(len(paths), per_class, replace=False)):
            ax = axes[r, c]
            ax.imshow(cv2.imread(str(paths[idx]), cv2.IMREAD_GRAYSCALE), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls, fontsize=7, rotation=0, ha="right", va="center")
    fig.tight_layout()
    out = RESULTS / "eda_samples.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    samples = all_samples()

    sizes: Counter = Counter()
    gray_equal_channels = 0
    intensity = defaultdict(list)  # class -> list of (mean, std)
    hashes: dict[str, list[str]] = defaultdict(list)
    boxes_per_image: dict[str, list[int]] = defaultdict(list)
    box_area_frac: dict[str, list[float]] = defaultdict(list)
    box_wh: dict[str, list[tuple[int, int]]] = defaultdict(list)
    label_mismatch = 0

    for path, cls in samples:
        raw = path.read_bytes()
        hashes[hashlib.md5(raw).hexdigest()].append(path.name)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        sizes[img.shape] += 1
        if img.ndim == 3 and np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]):
            gray_equal_channels += 1
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        intensity[cls].append((float(gray.mean()), float(gray.std())))

        boxes = read_boxes(path)
        boxes_per_image[cls].append(len(boxes))
        for name, x0, y0, x1, y1, w, h in boxes:
            if name != cls:
                label_mismatch += 1
            box_area_frac[cls].append((x1 - x0) * (y1 - y0) / (w * h))
            box_wh[cls].append((x1 - x0, y1 - y0))

    duplicates = [names for names in hashes.values() if len(names) > 1]

    summary = {
        "n_images": len(samples),
        "images_per_class": dict(Counter(c for _, c in samples)),
        "image_shapes": {str(k): v for k, v in sizes.items()},
        "jpg_with_identical_channels": gray_equal_channels,
        "exact_duplicate_groups": len(duplicates),
        "filename_vs_xml_label_mismatches": label_mismatch,
        "per_class": {
            cls: {
                "mean_intensity": round(float(np.mean([m for m, _ in intensity[cls]])), 1),
                "mean_within_image_std": round(float(np.mean([s for _, s in intensity[cls]])), 1),
                "n_boxes": int(sum(boxes_per_image[cls])),
                "boxes_per_image_mean": round(float(np.mean(boxes_per_image[cls])), 2),
                "boxes_per_image_max": int(max(boxes_per_image[cls])),
                "box_area_fraction_median": round(float(np.median(box_area_frac[cls])), 3),
                "box_area_fraction_p10_p90": [
                    round(float(np.percentile(box_area_frac[cls], 10)), 3),
                    round(float(np.percentile(box_area_frac[cls], 90)), 3),
                ],
            }
            for cls in data.CLASSES
        },
    }
    (RESULTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # Box statistics figure.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(data.CLASSES, [summary["per_class"][c]["n_boxes"] for c in data.CLASSES], color="#4c78a8")
    axes[0].set_title("Number of annotated boxes per class")
    axes[0].tick_params(axis="x", rotation=40, labelsize=8)
    axes[1].boxplot([box_area_frac[c] for c in data.CLASSES], tick_labels=list(data.CLASSES), showfliers=False)
    axes[1].set_title("Box area as a fraction of the image")
    axes[1].tick_params(axis="x", rotation=40, labelsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "eda_boxes.png", dpi=120)
    plt.close(fig)

    grid = sample_grid(samples)
    print(json.dumps(summary, indent=2))
    print("saved:", grid.name, "eda_boxes.png", "eda_summary.json in", RESULTS)


if __name__ == "__main__":
    main()

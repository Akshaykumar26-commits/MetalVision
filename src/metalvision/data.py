"""Locate and validate the NEU-DET surface-defect data under ``data/`` (issue #1).

Expected layout (the Kaggle "NEU Steel Surface Defect Detect Train/Valid Split"):

    data/train_images/<class>_<n>.jpg      data/train_annotations/<class>_<n>.xml
    data/valid_images/<class>_<n>.jpg      data/valid_annotations/<class>_<n>.xml

The class of an image is the filename prefix, e.g. ``rolled-in_scale_12.jpg``.
Images are never committed to git; see docs/datasets.md for download steps.
"""

from __future__ import annotations

from pathlib import Path

CLASSES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
SPLITS = ("train", "valid")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def default_root() -> Path:
    """The repository's ``data/`` folder."""
    return Path(__file__).resolve().parents[2] / "data"


def class_from_filename(name: str) -> str:
    """'rolled-in_scale_12.jpg' -> 'rolled-in_scale'. Raises ValueError for unknown names."""
    label, _, number = Path(name).stem.rpartition("_")
    if label not in CLASSES or not number.isdigit():
        raise ValueError(f"cannot read a NEU class from filename: {name!r}")
    return label


def list_samples(root: Path | None = None, split: str = "train") -> list[tuple[Path, str]]:
    """Sorted (image_path, class_name) pairs for one split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    folder = (root or default_root()) / f"{split}_images"
    if not folder.is_dir():
        raise FileNotFoundError(f"missing folder: {folder} (see docs/datasets.md)")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [(p, class_from_filename(p.name)) for p in paths]


def annotation_path(image_path: Path) -> Path:
    """Matching Pascal-VOC XML file for an image."""
    split = image_path.parent.name.removesuffix("_images")
    return image_path.parent.parent / f"{split}_annotations" / f"{image_path.stem}.xml"


def check_layout(root: Path | None = None) -> dict[str, dict[str, int]]:
    """Verify the folders and that every image has an annotation (and vice versa).

    Returns {split: {class_name: image_count}}. Raises FileNotFoundError for a missing
    folder and ValueError for unpaired files or unknown class names.
    """
    root = root or default_root()
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        samples = list_samples(root, split)
        ann_dir = root / f"{split}_annotations"
        if not ann_dir.is_dir():
            raise FileNotFoundError(f"missing folder: {ann_dir} (see docs/datasets.md)")
        images = {p.stem for p, _ in samples}
        annotations = {p.stem for p in ann_dir.glob("*.xml")}
        unpaired = sorted(images ^ annotations)
        if unpaired:
            raise ValueError(f"{split}: {len(unpaired)} files without a pair, e.g. {unpaired[:3]}")
        per_class = {c: 0 for c in CLASSES}
        for _, label in samples:
            per_class[label] += 1
        counts[split] = per_class
    return counts


if __name__ == "__main__":
    result = check_layout()
    for split, per_class in result.items():
        print(split, sum(per_class.values()), "images", per_class)

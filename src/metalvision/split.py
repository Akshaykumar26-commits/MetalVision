"""Reproducible stratified train/val/test split for NEU-DET (issue #6).

The provided train/valid copy has only 100 validation images, so all 1,800 images
are pooled and re-split with a fixed seed. Exact byte-duplicate images (found in
EXP-001) are removed first so identical images can never sit in two splits.

The split is saved as JSON (file names only, no images) under ``splits/``.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metalvision import data

REPO = Path(__file__).resolve().parents[2]
SPLIT_DIR = REPO / "splits"


def _dedupe(samples: list[tuple[Path, str]]) -> tuple[list[tuple[Path, str]], list[str]]:
    seen: dict[str, str] = {}
    kept, dropped = [], []
    for path, cls in samples:
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen:
            dropped.append(path.name)
        else:
            seen[digest] = path.name
            kept.append((path, cls))
    return kept, dropped


def make_split(
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    root: Path | None = None,
) -> dict:
    """Stratified split of all images. Returns a JSON-serialisable dict of file names."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    root = root or data.default_root()
    pooled = data.list_samples(root, "train") + data.list_samples(root, "valid")
    kept, dropped = _dedupe(pooled)

    by_class: dict[str, list[Path]] = defaultdict(list)
    for path, cls in kept:
        by_class[cls].append(path)

    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for cls in data.CLASSES:
        paths = sorted(by_class[cls], key=lambda p: p.name)
        order = rng.permutation(len(paths))
        n_train = int(round(fractions[0] * len(paths)))
        n_val = int(round(fractions[1] * len(paths)))
        picks = {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],
        }
        for name, idx in picks.items():
            out[name] += [f"{paths[i].parent.name}/{paths[i].name}" for i in idx]

    for name in out:
        out[name].sort()
    return {"seed": seed, "fractions": list(fractions), "dropped_duplicates": dropped, **out}


def save_split(split: dict, path: Path | None = None) -> Path:
    path = path or SPLIT_DIR / f"neu_seed{split['seed']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(split, indent=1))
    return path


def load_split(path: Path) -> dict:
    return json.loads(path.read_text())


def split_paths(split: dict, name: str, root: Path | None = None) -> list[tuple[Path, str]]:
    """(image_path, class) pairs for 'train', 'val' or 'test'."""
    root = root or data.default_root()
    return [(root / rel, data.class_from_filename(Path(rel).name)) for rel in split[name]]


if __name__ == "__main__":
    s = make_split()
    p = save_split(s)
    print("saved", p, {k: len(s[k]) for k in ("train", "val", "test")}, "dropped:", s["dropped_duplicates"])

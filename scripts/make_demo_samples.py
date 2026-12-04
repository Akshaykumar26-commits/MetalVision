"""Copy a few held-out TEST images (never used for training or model selection) into demo_samples/.

demo_samples/ is git-ignored: the NEU-DET licence is unknown, so the images are only for
a private demo on your own machines and must not be published.

Run:  python scripts/make_demo_samples.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metalvision import data, split  # noqa: E402

PER_CLASS = 3


def main() -> None:
    out = ROOT / "demo_samples"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    sp = split.load_split(ROOT / "splits" / "neu_seed42.json")
    seen: dict[str, int] = {}
    for path, cls in split.split_paths(sp, "test"):
        if seen.get(cls, 0) < PER_CLASS:
            shutil.copy(path, out / path.name)
            seen[cls] = seen.get(cls, 0) + 1
    print("copied", sum(seen.values()), "test images:", seen)
    assert set(seen) == set(data.CLASSES)


if __name__ == "__main__":
    main()

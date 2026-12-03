from pathlib import Path

import pytest

from metalvision import data, split


def _fake_dataset(root: Path, per_class: int = 20, duplicate: bool = True) -> None:
    for sp in ("train", "valid"):
        (root / f"{sp}_images").mkdir(parents=True)
        (root / f"{sp}_annotations").mkdir(parents=True)
    for ci, cls in enumerate(data.CLASSES):
        for i in range(per_class):
            sp = "valid" if i < 2 else "train"
            (root / f"{sp}_images" / f"{cls}_{i}.jpg").write_bytes(f"{cls}-{i}".encode())
            (root / f"{sp}_annotations" / f"{cls}_{i}.xml").write_text("<annotation/>")
    if duplicate:  # identical bytes to crazing_5
        (root / "train_images" / "crazing_99.jpg").write_bytes(b"crazing-5")
        (root / "train_annotations" / "crazing_99.xml").write_text("<annotation/>")


def test_split_is_disjoint_stratified_and_deduplicated(tmp_path):
    _fake_dataset(tmp_path)
    s = split.make_split(seed=1, root=tmp_path)
    names = {k: set(s[k]) for k in ("train", "val", "test")}
    assert not names["train"] & names["val"]
    assert not names["train"] & names["test"]
    assert not names["val"] & names["test"]
    assert s["dropped_duplicates"] == ["crazing_99.jpg"]
    total = sum(len(v) for v in names.values())
    assert total == 6 * 20  # the duplicate is gone
    for cls in data.CLASSES:  # every class appears in every split
        for k in names:
            assert any(data.class_from_filename(Path(n).name) == cls for n in names[k])


def test_split_is_reproducible_and_seed_sensitive(tmp_path):
    _fake_dataset(tmp_path)
    a = split.make_split(seed=7, root=tmp_path)
    b = split.make_split(seed=7, root=tmp_path)
    c = split.make_split(seed=8, root=tmp_path)
    assert a == b
    assert a["test"] != c["test"]


def test_bad_fractions(tmp_path):
    _fake_dataset(tmp_path)
    with pytest.raises(ValueError):
        split.make_split(fractions=(0.5, 0.5, 0.5), root=tmp_path)

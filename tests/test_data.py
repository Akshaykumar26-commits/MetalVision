from pathlib import Path

import pytest

from metalvision import data


def _make_fake(root: Path, names_by_split: dict[str, list[str]], skip_xml: str | None = None) -> None:
    for split, names in names_by_split.items():
        (root / f"{split}_images").mkdir(parents=True)
        (root / f"{split}_annotations").mkdir(parents=True)
        for n in names:
            (root / f"{split}_images" / f"{n}.jpg").write_bytes(b"x")
            if n != skip_xml:
                (root / f"{split}_annotations" / f"{n}.xml").write_text("<annotation/>")


def test_class_from_filename():
    assert data.class_from_filename("crazing_10.jpg") == "crazing"
    assert data.class_from_filename("rolled-in_scale_12.jpg") == "rolled-in_scale"
    assert data.class_from_filename("pitted_surface_3.jpg") == "pitted_surface"


@pytest.mark.parametrize("bad", ["dent_1.jpg", "crazing.jpg", "crazing_x.jpg"])
def test_class_from_filename_rejects_unknown(bad):
    with pytest.raises(ValueError):
        data.class_from_filename(bad)


def test_check_layout_counts(tmp_path):
    _make_fake(tmp_path, {"train": ["crazing_1", "crazing_2", "scratches_1"], "valid": ["patches_1"]})
    counts = data.check_layout(tmp_path)
    assert counts["train"]["crazing"] == 2
    assert counts["train"]["scratches"] == 1
    assert counts["valid"]["patches"] == 1


def test_check_layout_detects_missing_annotation(tmp_path):
    _make_fake(tmp_path, {"train": ["crazing_1", "crazing_2"], "valid": ["patches_1"]}, skip_xml="crazing_2")
    with pytest.raises(ValueError, match="without a pair"):
        data.check_layout(tmp_path)


def test_check_layout_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.check_layout(tmp_path)


def test_annotation_path(tmp_path):
    _make_fake(tmp_path, {"train": ["crazing_1"], "valid": ["patches_1"]})
    img = tmp_path / "train_images" / "crazing_1.jpg"
    assert data.annotation_path(img) == tmp_path / "train_annotations" / "crazing_1.xml"


@pytest.mark.skipif(not (data.default_root() / "train_images").is_dir(), reason="NEU data not downloaded")
def test_real_dataset_is_complete():
    counts = data.check_layout()
    total = sum(sum(per.values()) for per in counts.values())
    assert total == 1800
    for per in (counts["train"], counts["valid"]):
        assert set(per) == set(data.CLASSES)

import json

import cv2
import numpy as np
import pytest

from metalvision import app, data, grain, infer

MODEL = infer.resource_path("models/mobilenet_v2_neu.onnx")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="ONNX model not exported")


def test_softmax_sums_to_one_and_is_stable():
    p = infer.softmax(np.array([1000.0, 1001.0, 999.0]))
    assert abs(p.sum() - 1.0) < 1e-9 and p.argmax() == 1


def test_read_gray_handles_unicode_path(tmp_path):
    path = tmp_path / "mikro_ü_é.png"
    cv2.imwrite(str(tmp_path / "a.png"), np.full((10, 10), 7, np.uint8))
    (tmp_path / "a.png").rename(path)
    assert infer.read_gray(path).shape == (10, 10)


def test_read_gray_rejects_non_image(tmp_path):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        infer.read_gray(bad)


def test_grain_analyze_synthetic_matches_experiment_log():
    r = grain.analyze(grain.make_synthetic_grid(), 1.0)
    assert 40 < r["mean_intercept_um"] < 47  # EXP-004: 43.5 um
    assert 5.5 < r["astm_g"] < 6.0


def test_grain_analyze_scale_changes_G_by_two_when_scale_doubles_halved():
    img = grain.make_synthetic_grid()
    g1 = grain.analyze(img, 1.0)["astm_g"]
    g2 = grain.analyze(img, 0.5)["astm_g"]  # half the grain size in um -> G + 2
    assert abs((g2 - g1) - 2.0) < 0.01


def test_grain_analyze_errors():
    with pytest.raises(ValueError):
        grain.analyze(grain.make_synthetic_grid(), 0)
    with pytest.raises(ValueError):
        grain.analyze(np.full((100, 100), 128, np.uint8), 1.0)  # uniform image: no boundaries


def test_overlay_marks_boundaries_red():
    img = np.full((20, 20), 100, np.uint8)
    mask = np.zeros_like(img)
    mask[5, 5] = 255
    out = grain.overlay(img, mask)
    assert tuple(out[5, 5]) == (0, 0, 255) and tuple(out[0, 0]) == (100, 100, 100)


@needs_model
def test_onnx_classifier_output_format():
    clf = infer.OnnxDefectClassifier()
    res = clf.predict(np.random.default_rng(1).integers(0, 255, (200, 200), dtype=np.uint8))
    assert set(res["probs"]) == set(data.CLASSES)
    assert abs(sum(res["probs"].values()) - 1.0) < 1e-5


@needs_model
def test_preprocess_matches_training_pipeline():
    clf = infer.OnnxDefectClassifier()
    x = clf.preprocess(np.full((200, 200), 128, np.uint8))
    assert x.shape == (1, 1, 200, 200) and x.dtype == np.float32
    assert abs(float(x[0, 0, 0, 0]) - ((128 / 255 - clf.mean) / clf.std)) < 1e-5


@needs_model
def test_selftest_passes(tmp_path):
    out = tmp_path / "r.json"
    assert app.main(["--selftest", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] is True


@needs_model
@pytest.mark.skipif(not (data.default_root() / "train_images").is_dir(), reason="NEU data not downloaded")
def test_onnx_accuracy_on_real_test_split():
    """The ONNX model reproduces the logged 98.9% on the held-out test split (EXP-007, seed 42)."""
    from metalvision import split

    sp = split.load_split(infer.resource_path("splits/neu_seed42.json"))
    clf = infer.OnnxDefectClassifier()
    samples = split.split_paths(sp, "test")
    correct = sum(clf.predict(infer.read_gray(p))["label"] == c for p, c in samples)
    assert correct / len(samples) == pytest.approx(0.98889, abs=1e-4)

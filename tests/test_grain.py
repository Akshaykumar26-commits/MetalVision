import numpy as np

from metalvision import grain


def test_preprocess_without_clahe_is_identity():
    img = grain.make_synthetic_grid()
    assert np.array_equal(grain.preprocess(img, use_clahe=False), img)


def test_preprocess_keeps_shape_and_dtype():
    img = grain.make_synthetic_grid()
    out = grain.preprocess(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_segment_finds_the_grid_lines():
    img = grain.make_synthetic_grid()
    mask = grain.segment(img)
    assert set(np.unique(mask)) <= {0, 255}
    # Grid lines cover about (2*3*5)/40 ~ 14% of the pixels (minus overlaps); allow a wide band.
    fraction = (mask == 255).mean()
    assert 0.08 < fraction < 0.25


def test_intercepts_on_synthetic_grid():
    img = grain.make_synthetic_grid()  # 5 boundaries per direction, 40 px apart
    mask = grain.segment(grain.preprocess(img))
    n, length = grain.count_intercepts(mask, n_lines=20)
    mean_px = length / n
    assert 36 < mean_px < 46  # true spacing is 40 px; a few test lines hit a boundary run


def test_thick_boundary_counts_once():
    mask = np.zeros((10, 100), dtype=np.uint8)
    mask[:, 50:56] = 255  # one 6 px thick vertical boundary
    n, _ = grain.count_intercepts(mask, n_lines=5, axis="horizontal")
    assert n == 5  # one crossing per test line


def test_astm_known_values():
    # G = 0 at about 319 um, G = 5 at about 56.4 um (ASTM E112 table values are 320 and 56).
    assert abs(grain.astm_grain_size_number(319.1) - 0.0) < 0.05
    assert abs(grain.astm_grain_size_number(56.4) - 5.0) < 0.05


def test_halving_grain_size_adds_two_to_G():
    g1 = grain.astm_grain_size_number(80.0)
    g2 = grain.astm_grain_size_number(40.0)
    assert abs((g2 - g1) - 2.0) < 0.01


def test_astm_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        grain.astm_grain_size_number(0)

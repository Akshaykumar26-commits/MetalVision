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

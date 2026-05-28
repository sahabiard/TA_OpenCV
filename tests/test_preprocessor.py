"""Unit test untuk app.core.preprocessor."""

import numpy as np
import pytest

from app.core.preprocessor import preprocess


def test_preprocess_shape_bgr():
    frame = np.full((100, 100, 3), 200, dtype=np.uint8)
    out = preprocess(frame)
    assert out.shape == (100, 100)
    assert out.dtype == np.uint8


def test_preprocess_shape_gray():
    frame = np.full((50, 50), 200, dtype=np.uint8)
    out = preprocess(frame)
    assert out.shape == (50, 50)


def test_preprocess_white_yields_zeros():
    # Frame putih (>150) -> after threshold INV -> 0
    frame = np.full((30, 30, 3), 250, dtype=np.uint8)
    out = preprocess(frame)
    assert int(out.sum()) == 0


def test_preprocess_dark_yields_white():
    # Frame gelap (<150) -> after threshold INV -> 255
    frame = np.full((30, 30, 3), 50, dtype=np.uint8)
    out = preprocess(frame)
    assert (out > 0).all()


def test_preprocess_empty_raises():
    with pytest.raises(ValueError):
        preprocess(None)

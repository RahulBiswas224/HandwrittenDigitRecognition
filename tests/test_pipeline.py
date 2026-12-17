import numpy as np
import pytest

from hwrec.features import hog_features
from hwrec.preprocess import binarize, preprocess
from hwrec.segment import segment
from hwrec.synth import degrade, levenshtein, make_form


def _digits():
    rng = np.random.default_rng(0)
    d = np.zeros((20, 28, 28), np.uint8)
    for i in range(20):                       # blobs: enough to test geometry, no MNIST needed
        d[i, 6:22, 10 + i % 3:14 + i % 3] = 255
    return d, np.arange(20) % 10, rng


def test_levenshtein():
    assert levenshtein("123", "123") == 0
    assert levenshtein("123", "133") == 1
    assert levenshtein("", "12") == 2


def test_segmentation_counts_and_order():
    d, y, rng = _digits()
    page, truth = make_form(d, y, rng, n_lines=2, per_line=5)
    _, _, bw = preprocess(page)
    glyphs = segment(bw)
    assert len(glyphs) == 10 == len(truth)
    xs_line1 = [g.box[0] for g in glyphs[:5]]
    assert xs_line1 == sorted(xs_line1)                  # left-to-right
    assert max(g.box[1] for g in glyphs[:5]) < min(g.box[1] for g in glyphs[5:])   # line 1 above line 2
    assert all(g.image.shape == (28, 28) for g in glyphs)


def test_denoising_removes_specks():
    d, y, rng = _digits()
    page, _ = make_form(d, y, rng, n_lines=1, per_line=5)
    noisy = degrade(page, rng, salt_pepper=0.05)
    _, _, bw = preprocess(noisy)
    assert len(segment(bw)) == 5


def test_adaptive_survives_uneven_light():
    d, y, rng = _digits()
    page, _ = make_form(d, y, rng, n_lines=1, per_line=5)
    dark = degrade(page, rng, illumination=0.5)
    assert len(segment(binarize(dark, "adaptive"))) == 5


def test_hog_shape():
    d, _, _ = _digits()
    assert hog_features(d).shape == (20, 324)

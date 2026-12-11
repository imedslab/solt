import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt


def _check(exc, build, *expected):
    with pytest.raises(exc) as info:
        build()
    message = str(info.value)
    assert message
    for part in expected:
        assert part in message, message


@pytest.mark.parametrize(
    "exc,build,expected",
    [
        (TypeError, lambda: slt.Blur(k_size="a"), ("Blur", "k_size", "'a'")),
        (ValueError, lambda: slt.Blur(k_size=4), ("Blur", "k_size", "(4, 4)")),
        (ValueError, lambda: slt.Blur(k_size=(3, 2)), ("Blur", "k_size", "(3, 2)")),
        (ValueError, lambda: slt.Blur(blur_type="mo", k_size=1), ("Blur", "k_size", "(1, 1)")),
        (TypeError, lambda: slt.JPEGCompression(quality_range="a"), ("JPEGCompression", "quality_range", "'a'")),
        (TypeError, lambda: slt.JPEGCompression(quality_range=(1, 0.5)), ("JPEGCompression", "quality_range", "(1, 0.5)")),
        (TypeError, lambda: slt.CutOut(cutout_size="a"), ("CutOut", "cutout_size", "'a'")),
        (ValueError, lambda: slt.CutOut(cutout_size=(1, 2, 3)), ("CutOut", "cutout_size", "(1, 2, 3)")),
        (TypeError, lambda: slt.CutOut(cutout_size=(1, 0.5)), ("CutOut", "cutout_size", "(1, 0.5)")),
        (TypeError, lambda: slt.CutOut(n_cuts=(1, 2, 3)), ("CutOut", "n_cuts", "(1, 2, 3)")),
        (ValueError, lambda: slt.CutOut(n_cuts=(3, 1)), ("CutOut", "n_cuts", "(3, 1)")),
        (TypeError, lambda: slt.CutOut(n_cuts="a"), ("CutOut", "n_cuts", "'a'")),
        (ValueError, lambda: slt.CutOut(n_cuts=-2), ("CutOut", "n_cuts", "-2")),
        (ValueError, lambda: slt.CutOut(cutout_size=((1, 2, 3), 2)), ("CutOut", "cutout_size", "(1, 2, 3)")),
        (TypeError, lambda: slt.CutOut(cutout_size=((1, 0.5), 2)), ("CutOut", "cutout_size", "(1, 0.5)")),
        (ValueError, lambda: slt.CutOut(cutout_size=((3, 1), 2)), ("CutOut", "cutout_size", "(3, 1)")),
        (TypeError, lambda: slt.CutOut(cutout_size=("a", 2)), ("CutOut", "cutout_size", "'a'")),
        (TypeError, lambda: slt.CutOut(cutout_size=(1, 0.5)), ("CutOut", "cutout_size", "0.5")),
        (TypeError, lambda: slt.GridMask(d_range=(1.5, 3)), ("GridMask", "d_range", "(1.5, 3)")),
        (ValueError, lambda: slt.GridMask(ratio=2), ("GridMask", "ratio", "2")),
        (TypeError, lambda: slt.GridMask(rotate="a"), ("GridMask", "rotate", "'a'")),
        (ValueError, lambda: slt.GridMask(rotate=(1, 2, 3)), ("GridMask", "rotate", "(1, 2, 3)")),
        (TypeError, lambda: slt.GridMask(rotate=(1, 2.5)), ("GridMask", "rotate", "(1, 2.5)")),
        (ValueError, lambda: slt.GridMask(rotate=(5, 1)), ("GridMask", "rotate", "(5, 1)")),
        (ValueError, lambda: slt.GridMask(rotate=-3), ("GridMask", "rotate", "-3")),
        (ValueError, lambda: slt.GammaCorrection(gamma_range=(0, 1)), ("GammaCorrection", "gamma_range", "(0, 1)")),
        (TypeError, lambda: slt.Brightness(relative="yes"), ("Brightness", "relative", "'yes'")),
        (TypeError, lambda: slt.CvtColor(keep_dim="yes"), ("CvtColor", "keep_dim", "'yes'")),
    ],
)
def test_constructor_messages(exc, build, expected):
    _check(exc, build, *expected)


def _apply(trf, img, types="I"):
    return lambda: trf(slc.DataContainer(img, types))


@pytest.mark.parametrize(
    "exc,build,expected",
    [
        (ValueError, _apply(slt.CutOut(cutout_size=50, p=1), np.zeros((10, 12, 3), np.uint8)), ("CutOut", "cutout_size", "(12, 10)", "50")),
        (ValueError, _apply(slt.HSV(p=1), np.zeros((4, 4, 1), np.uint8)), ("HSV", "(4, 4, 1)")),
        (TypeError, _apply(slt.HSV(p=1), np.zeros((4, 4, 3), np.float32)), ("HSV", "float32")),
        (ValueError, _apply(slt.IntensityRemap(p=1), np.zeros((4, 4), np.float32)), ("IntensityRemap", "float32")),
        (ValueError, _apply(slt.IntensityRemap(p=1), np.zeros((4, 4, 3), np.uint8)), ("IntensityRemap", "(4, 4, 3)")),
        (ValueError, _apply(slt.CvtColor(mode="gs2rgb"), np.zeros((4, 4), np.uint8)), ("CvtColor", "gs2rgb", "(4, 4)")),
        (ValueError, _apply(slt.CvtColor(mode="rgb2gs"), np.zeros((4, 4), np.uint8)), ("CvtColor", "rgb2gs", "(4, 4)")),
        (ValueError, _apply(slt.CvtColor(mode="rgb2gs"), np.zeros((4, 4, 2), np.uint8)), ("CvtColor", "(4, 4, 2)")),
        (ValueError, _apply(slt.Noise(p=1), np.zeros((4, 4), np.uint8), "M"), ("Noise", "image", "'M'")),
    ],
)
def test_apply_messages(exc, build, expected):
    _check(exc, build, *expected)

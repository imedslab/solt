"""Wrong parameters must be rejected, when the transform is created, and not when it runs."""

import numpy as np
import pytest

import solt.transforms as slt


@pytest.mark.parametrize("p", [-0.1, -1, 1.1, 50])
@pytest.mark.parametrize(
    "cls", [slt.Flip, slt.Rotate, slt.Noise, slt.CutOut, slt.Blur], ids=lambda cls: cls.__name__
)
def test_probability_outside_of_0_1_is_rejected(cls, p):
    with pytest.raises(ValueError):
        cls(p=p)


@pytest.mark.parametrize("p", [0, 0.5, 1])
def test_valid_probability_is_accepted(p):
    assert slt.Flip(p=p).p == p


@pytest.mark.parametrize("name", ["dx_range", "dy_range"])
def test_keypoints_jitter_accepts_a_float_range(name):
    trf = slt.KeypointsJitter(**{name: 0.1})
    assert getattr(trf, name) == (-0.1, 0.1)


@pytest.mark.parametrize(
    "make, error",
    [
        (lambda: slt.GridMask(d_range=(2.5, 3.5)), TypeError),
        (lambda: slt.Blur(blur_type="mo", k_size=(5, 1)), ValueError),
        (lambda: slt.Blur(blur_type="mo", k_size=1), ValueError),
        (lambda: slt.GammaCorrection(gamma_range=(0, 0)), ValueError),
        (lambda: slt.GammaCorrection(gamma_range=(0, 1)), ValueError),
    ],
    ids=["gridmask_float_d", "motion_blur_k_5_1", "motion_blur_k_1", "gamma_0_0", "gamma_from_0"],
)
def test_wrong_parameters_are_rejected_at_creation(make, error):
    with pytest.raises(error):
        make()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_numpy_numbers_are_accepted_in_ranges(dtype):
    trf = slt.Rotate(angle_range=(dtype(-5), dtype(5)))
    assert trf.angle_range == (-5, 5)

"""Matrix transforms of the masks (uint8 or uint16 with one channel) and their alignment with the images."""

import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt

SIZE = 16

# Interpolation and padding are set for the whole stream, so that every transform can be tested with every mode
INTERPOLATIONS = ("nearest", "bilinear", "bicubic")
MATRIX_TRANSFORMS = {
    "rotate": lambda: slt.Rotate(angle_range=(30, 30), p=1),
    "shear": lambda: slt.Shear(range_x=(0.3, 0.3), range_y=(0.1, 0.1), p=1),
    "scale_up": lambda: slt.Scale(range_x=(1.4, 1.4), p=1),
    "scale_down": lambda: slt.Scale(range_x=(0.6, 0.6), p=1),
    "translate": lambda: slt.Translate(range_x=(3, 3), range_y=(-2, -2), p=1),
    "projection": lambda: slt.Projection(v_range=(0.003, 0.003), p=1),
}


def _stream(name, interpolation, padding, optimize_stack=False):
    transforms = [MATRIX_TRANSFORMS[name]()]
    if optimize_stack:
        transforms.append(slt.Rotate(angle_range=(20, 20), p=1))
    return slc.Stream(transforms, interpolation=interpolation, padding=padding, optimize_stack=optimize_stack)


def _apply(stream, data):
    random.seed(1)
    return stream(data, return_torch=False).data[0]


def _data(kind, channels, dtype):
    shape = (SIZE, SIZE, channels)
    return {kind: np.random.RandomState(0).randint(1, 200, size=shape).astype(dtype)}


@pytest.mark.parametrize("optimize_stack", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("padding", ["z", "r"])
@pytest.mark.parametrize("name", list(MATRIX_TRANSFORMS))
@pytest.mark.parametrize("shape", [(SIZE, SIZE), (SIZE, SIZE, 1)], ids=["hw", "hw1"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_masks_are_warped_exactly_and_keep_the_shape_and_dtype(dtype, shape, name, padding, optimize_stack):
    stream = _stream(name, "nearest", padding, optimize_stack)
    mask = np.random.RandomState(0).randint(1, 200, size=shape).astype(dtype)

    res = _apply(stream, {"mask": mask})

    assert res.shape == shape
    assert res.dtype == dtype
    assert set(np.unique(res)) <= set(np.unique(mask)) | {0}


@pytest.mark.parametrize("optimize_stack", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("name", list(MATRIX_TRANSFORMS))
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3])
def test_image_and_a_mask_keep_the_alignment(channels, dtype, name, optimize_stack):
    mask = _data("mask", 1, dtype)["mask"]
    img = np.repeat(mask, channels, axis=2)
    stream = _stream(name, "nearest", "z", optimize_stack)
    random.seed(1)

    res = stream({"image": img, "mask": mask}, return_torch=False).data

    assert res[0].shape[2] == channels
    for c in range(channels):
        np.testing.assert_array_equal(res[0][:, :, c], res[1][:, :, 0])


def test_constant_border_of_a_mask_is_zero():
    mask = np.full((SIZE, SIZE, 1), 100, dtype=np.uint8)

    res = slt.Rotate(angle_range=(45, 45), p=1, padding="z")({"mask": mask}).data[0]

    assert res.shape == mask.shape
    assert (res[0, 0] == 0).all() and (res[SIZE // 2, SIZE // 2] == 100).all()

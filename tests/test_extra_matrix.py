"""Matrix transforms of the masks with many channels, and of the types, which OpenCV cannot warp."""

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
@pytest.mark.parametrize("channels", [2, 5, 6, 8, 10, 14])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_many_channels_of_masks_are_warped_like_every_channel_alone(dtype, channels, name, padding, optimize_stack):
    stream = _stream(name, "nearest", padding, optimize_stack)
    data = _data("mask", channels, dtype)

    res = _apply(stream, data)
    expected = np.stack(
        [_apply(stream, {"mask": data["mask"][:, :, c : c + 1].copy()})[:, :, 0] for c in range(channels)], -1
    )

    assert res.shape == expected.shape
    assert res.dtype == dtype
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("optimize_stack", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("name", list(MATRIX_TRANSFORMS))
@pytest.mark.parametrize("channels", [2, 5, 6, 8, 10, 14])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
def test_many_channels_of_masks_with_interpolating_item_settings(interpolation, dtype, channels, name, optimize_stack):
    # OpenCV 5.0.0 warps exactly 2 channels wrongly with the bilinear interpolation: no group has 2 channels
    mask = _data("mask", channels, dtype)["mask"]
    settings = {0: {"interpolation": interpolation}}

    def warp(m):
        return _apply(_stream(name, "nearest", "z", optimize_stack), slc.DataContainer((m,), "M", settings))

    res = warp(mask)
    expected = np.stack([warp(mask[:, :, c : c + 1].copy())[:, :, 0] for c in range(channels)], -1)

    assert res.shape == expected.shape
    assert res.dtype == dtype
    # OpenCV rounds the bicubic results of 8 bit data of 1 and of 4 channels differently, by at most one level
    atol = 1 if interpolation == "bicubic" else 0
    np.testing.assert_allclose(res.astype(int), expected.astype(int), rtol=0, atol=atol)


def test_three_channel_image_and_a_many_channel_mask_keep_the_alignment():
    mask = _data("mask", 7, np.uint8)["mask"]
    data = {"image": mask[:, :, :3].copy(), "mask": mask}

    res = slt.Rotate(angle_range=(30, 30), p=1, interpolation="nearest")(data)

    np.testing.assert_array_equal(res.data[0], res.data[1][:, :, :3])


def test_constant_border_of_many_channels_is_zero():
    img = np.full((SIZE, SIZE, 6), 100, dtype=np.uint8)

    res = slt.Rotate(angle_range=(45, 45), p=1, padding="z")({"mask": img}).data[0]

    assert res.shape == img.shape
    assert (res[0, 0] == 0).all() and (res[SIZE // 2, SIZE // 2] == 100).all()


@pytest.mark.parametrize(
    "dtype, interpolation",
    [(dtype, i) for dtype in (np.int8, np.int32, np.uint32) for i in ("bilinear", "bicubic")]
    + [(np.uint32, "nearest"), (np.uint64, "nearest")],
)
def test_masks_which_opencv_cannot_warp_raise_a_clear_type_error(dtype, interpolation):
    mask = np.ones((SIZE, SIZE, 1), dtype)
    data = slc.DataContainer((mask,), "M", {0: {"interpolation": (interpolation, "strict")}})

    with pytest.raises(TypeError, match=np.dtype(dtype).name):
        slt.Rotate(angle_range=(30, 30), p=1)(data)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
def test_integer_masks_which_were_warped_by_the_nearest_neighbours_still_are(dtype):
    mask = np.random.RandomState(0).randint(0, 4, size=(SIZE, SIZE)).astype(dtype)

    res = slt.Rotate(angle_range=(30, 30), p=1)({"mask": mask}).data[0]

    assert res.dtype == dtype and set(np.unique(res)) <= {0, 1, 2, 3}

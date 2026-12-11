"""Matrix transforms of the data with many channels, and of the types, which OpenCV cannot warp."""

import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt

SIZE = 16

# Interpolation and padding are set for the whole stream, so that every transform can be tested with every mode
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
    values = np.random.RandomState(0).randint(1, 200, size=shape)
    if kind == "mask":
        return {"mask": values.astype(dtype)}
    return {"image": values.astype(dtype)}


@pytest.mark.parametrize("optimize_stack", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("padding", ["z", "r"])
@pytest.mark.parametrize("interpolation", ["nearest", "bilinear", "bicubic"])
@pytest.mark.parametrize("name", list(MATRIX_TRANSFORMS))
@pytest.mark.parametrize("channels", [5, 8])
@pytest.mark.parametrize("kind, dtype", [("image", np.uint8), ("image", np.uint16), ("mask", np.uint8)])
def test_many_channels_are_warped_like_every_channel_alone(
    kind, dtype, channels, name, interpolation, padding, optimize_stack
):
    if kind == "mask" and interpolation != "nearest":
        # Masks are always interpolated by the nearest neighbours, unless it is set in the item settings
        pytest.skip("not a mask setting")
    stream = _stream(name, interpolation, padding, optimize_stack)
    data = _data(kind, channels, dtype)
    key = next(iter(data))

    res = _apply(stream, data)
    expected = np.stack(
        [_apply(stream, {key: data[key][:, :, c : c + 1].copy()})[:, :, 0] for c in range(channels)], -1
    )

    assert res.shape == expected.shape
    assert res.dtype == dtype
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("name", ["rotate", "shear", "scale_up"])
def test_many_channels_of_masks_with_bicubic_item_settings(name):
    mask = _data("mask", 6, np.uint8)["mask"]
    data = slc.DataContainer((mask,), "M", {0: {"interpolation": "bicubic"}})

    res = _apply(slc.Stream([MATRIX_TRANSFORMS[name]()]), data)
    expected = np.stack(
        [
            _apply(
                slc.Stream([MATRIX_TRANSFORMS[name]()]),
                slc.DataContainer((mask[:, :, c : c + 1].copy(),), "M", {0: {"interpolation": "bicubic"}}),
            )[:, :, 0]
            for c in range(6)
        ],
        -1,
    )

    # OpenCV rounds the bicubic results of 8 bit data of 1 and of 4 channels differently, by at most one level
    np.testing.assert_allclose(res, expected, rtol=0, atol=1)


def test_many_channels_of_an_image_and_a_mask_keep_the_alignment():
    data = _data("mask", 7, np.uint8)
    data["image"] = data["mask"].copy()

    res = slt.Rotate(angle_range=(30, 30), p=1, interpolation="nearest")(data)

    np.testing.assert_array_equal(res.data[0], res.data[1])


def test_constant_border_of_many_channels_is_zero():
    img = np.full((SIZE, SIZE, 6), 100, dtype=np.uint8)

    res = slt.Rotate(angle_range=(45, 45), p=1, padding="z")({"image": img}).data[0]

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

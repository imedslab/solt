"""Transforms and containers must not silently corrupt data or ignore their settings."""

import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt

# --- The arrays of the caller -------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "make",
    [
        lambda: slc.Stream([]),
        lambda: slc.Stream([slt.Flip(p=0)]),
        lambda: slt.Flip(p=0),
        lambda: slc.Stream([slt.Brightness(brightness_range=(1, 1), p=1)]),
    ],
    ids=["empty_stream", "skipped_in_stream", "skipped_transform", "image_only_transform"],
)
def test_converting_to_torch_does_not_change_the_keypoints_of_the_caller(make, dtype):
    pts = np.array([[7, 7]], dtype=dtype)
    data = slc.DataContainer((np.zeros((8, 8, 1), np.uint8), slc.Keypoints(pts, 8, 8)), "IP")
    trf = make()

    first = trf(data, return_torch=True, normalize=False)["keypoints"].numpy().copy()
    second = trf(data, return_torch=True, normalize=False)["keypoints"].numpy()

    np.testing.assert_array_equal(pts, [[7, 7]])
    np.testing.assert_allclose(first, [[1, 1]])
    np.testing.assert_allclose(second, [[1, 1]])


# --- Random positions ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("size, crop", [(5, 4), (6, 3), (4, 1)])
def test_random_crop_reaches_every_position(size, crop):
    random.seed(0)
    # Every pixel of the image has a unique value, so the top left value shows the position of the crop
    img = np.arange(size * size, dtype=np.uint8).reshape((size, size, 1))
    trf = slt.Crop(crop, crop_mode="r")

    seen = set()
    for _ in range(2000):
        res = trf({"image": img}).data[0]
        y, x = divmod(int(res[0, 0, 0]), size)
        seen.add((x, y))

    positions = range(size - crop + 1)
    assert seen == {(x, y) for x in positions for y in positions}


@pytest.mark.parametrize("size, cut", [(5, 2), (4, 3), (6, 1)])
def test_cutout_reaches_every_pixel(size, cut):
    random.seed(0)
    trf = slt.CutOut(cut, p=1)

    ever_cut = np.zeros((size, size), dtype=bool)
    for _ in range(2000):
        res = trf({"image": np.ones((size, size, 1), np.uint8)}).data[0]
        ever_cut |= res[:, :, 0] == 0

    np.testing.assert_array_equal(ever_cut, np.ones((size, size), dtype=bool))


# --- Keypoints jitter ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shift, expected", [(-0.9, [[0, 0]]), (0.9, [[9, 9]])], ids=["left_top", "right_bottom"])
def test_jittered_keypoints_stay_inside_the_image(shift, expected):
    data = slc.DataContainer((slc.Keypoints(np.array([[1.0, 1.0]]), 10, 10),), "P")
    res = slt.KeypointsJitter(p=1, dx_range=(shift, shift), dy_range=(shift, shift))(data)
    np.testing.assert_array_equal(res.data[0].data, expected)


# --- Projection ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_inner", [1, 2])
def test_projection_respects_the_probability_of_its_inner_transforms(n_inner):
    inner = [slt.Rotate(angle_range=(90, 90), p=0) for _ in range(n_inner)]
    trf = slt.Projection(slc.Stream(inner), p=1)
    img = np.arange(36, dtype=np.uint8).reshape((6, 6, 1))

    res = trf({"image": img}).data[0]

    np.testing.assert_allclose(trf.state_dict["transform_matrix"], np.eye(3))
    np.testing.assert_array_equal(res, img)


# --- Stack optimization -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, strict_value", [("padding", "r"), ("interpolation", "nearest")])
@pytest.mark.parametrize("strict_first", [True, False], ids=["strict_first", "strict_last"])
def test_optimized_stack_keeps_the_strict_settings(name, strict_value, strict_first):
    strict = slt.Rotate(angle_range=(10, 10), p=1, **{name: (strict_value, "strict")})
    inherited = slt.Rotate(angle_range=(10, 10), p=1)
    transforms = [strict, inherited] if strict_first else [inherited, strict]
    data = slc.DataContainer((np.zeros((8, 8, 1), np.uint8),), "I")

    fused = slc.Stream.optimize_transforms_stack(transforms, data)

    assert getattr(fused[0], name) == (strict_value, "strict")


# --- Noise --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype, scale, tolerance",
    [(np.uint16, 257, 257), (np.float32, 1 / 255, 1.5 / 255), (np.float64, 1 / 255, 1.5 / 255)],
    ids=["uint16", "float32", "float64"],
)
def test_noise_has_the_intensity_range_of_the_image(dtype, scale, tolerance):
    """The same noise on the same image in another range, e.g. 0-65535 or 0-1, gives the same result in that range."""
    img = np.random.RandomState(0).randint(0, 256, size=(16, 16, 3)).astype(np.uint8)
    other = img.astype(dtype) * dtype(scale)
    trf = slt.Noise(p=1, gain_range=(0.5, 0.5))

    random.seed(42)
    expected = trf({"image": img}).data[0]
    random.seed(42)
    res = trf({"image": other}).data[0]

    assert res.dtype == dtype
    np.testing.assert_allclose(res.astype(float), expected.astype(float) * scale, rtol=0, atol=tolerance)

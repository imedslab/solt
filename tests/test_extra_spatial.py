"""Data types and numbers of channels of the images, masks and distance maps in the spatial transforms."""

import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt

SIZE = 12

TRANSFORMS = {
    "flip_horizontal": lambda: slt.Flip(p=1, axis=1),
    "flip_vertical": lambda: slt.Flip(p=1, axis=0),
    "flip_both": lambda: slt.Flip(p=1, axis=-1),
    "pad": lambda: slt.Pad(18),
    "pad_reflect": lambda: slt.Pad(18, padding="r"),
    "resize": lambda: slt.Resize((8, 10)),
    "resize_bicubic": lambda: slt.Resize((8, 10), interpolation="bicubic"),
    "resize_keep_ar": lambda: slt.Resize(8, keep_ar=True),
    "random_resized_crop": lambda: slt.RandomResizedCrop((8, 6)),
    "random_resized_crop_without_resize": lambda: slt.RandomResizedCrop(None),
    "crop": lambda: slt.Crop(8),
}


def _apply(name, data):
    random.seed(11)
    return TRANSFORMS[name]()(data, return_torch=False).data


def _values(channels, dtype):
    shape = (SIZE, SIZE) if channels == 0 else (SIZE, SIZE, channels)
    return (np.random.RandomState(0).rand(*shape) * 10).astype(dtype)


@pytest.mark.parametrize("channels", [0, 1, 3, 5, 9])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_float16_image_is_processed_like_the_float32_one(name, channels):
    img = _values(channels, np.float16)

    res = _apply(name, {"image": img})[0]
    expected = _apply(name, {"image": img.astype(np.float32)})[0]

    assert res.dtype == np.float16
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float32), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("channels", [0, 1, 3, 5, 9])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_float16_mask_is_processed_like_the_float32_one(name, channels):
    mask = _values(channels, np.float16)

    res = _apply(name, {"image": np.zeros((SIZE, SIZE, 3), np.uint8), "mask": mask})[1]
    expected = _apply(name, {"image": np.zeros((SIZE, SIZE, 3), np.uint8), "mask": mask.astype(np.float32)})[1]

    assert res.dtype == np.float16
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float32), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("channels", [0, 1, 3, 5, 9])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_float16_distance_map_is_processed_like_the_float32_one(name, channels):
    dmap = _values(channels, np.float16)
    image = np.zeros((SIZE, SIZE, 3), np.uint8)

    res = _apply(name, slc.DataContainer((image, dmap), "ID"))[1]
    expected = _apply(name, slc.DataContainer((image, dmap.astype(np.float32)), "ID"))[1]

    assert res.dtype == np.float16
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float32), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("name", ["resize", "random_resized_crop", "pad"])
@pytest.mark.parametrize("dtype", [bool, np.int64, np.uint32, np.uint64])
def test_image_of_a_type_which_opencv_cannot_process_is_rejected(name, dtype):
    with pytest.raises(TypeError, match=np.dtype(dtype).name):
        _apply(name, {"image": np.zeros((SIZE, SIZE, 3), dtype)})


@pytest.mark.parametrize("name", ["flip_horizontal", "flip_vertical", "flip_both", "crop"])
@pytest.mark.parametrize("dtype", [bool, np.int64, np.uint32, np.float16])
def test_images_of_any_type_are_flipped_and_cropped_exactly(name, dtype):
    # Images have a limited set of dtypes (see ALLOWED_IMAGE_DTYPES), masks can have any numeric one
    img = (_values(5, np.float32) > 5).astype(np.float16)
    mask = _values(5, np.float32).astype(dtype)

    res = _apply(name, {"image": img, "mask": mask})

    for item, orig in zip(res, (img, mask)):
        assert item.dtype == orig.dtype
        assert item.shape[2] == 5
        assert item.size and set(np.unique(item)) <= set(np.unique(orig))


@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float16, bool])
def test_flip_does_not_change_a_mask_with_one_channel_in_shape(dtype):
    mask = _values(1, np.float32).astype(dtype)

    res = _apply("flip_horizontal", {"mask": mask})[0]

    assert res.shape == mask.shape
    np.testing.assert_array_equal(res, mask[:, ::-1])


def test_bool_mask_stays_valid_after_resize_with_any_interpolation():
    mask = np.random.RandomState(0).rand(SIZE, SIZE, 1) > 0.5
    for interpolation in ("nearest", "bilinear", "bicubic", "area", "lanczos"):
        settings = {1: {"interpolation": (interpolation, "strict")}}
        data = slc.DataContainer((np.zeros((SIZE, SIZE, 3), np.uint8), mask), "IM", transform_settings=settings)

        res = slt.Resize((20, 20))(data, return_torch=False).data[1]

        assert res.dtype == bool
        assert res.shape == (20, 20, 1)


def test_keep_ar_of_an_elongated_image_gives_sides_of_at_least_one_pixel():
    res = slt.Resize(8, keep_ar=True, height_first=False)({"image": np.zeros((2, 200, 3), np.uint8)}).data[0]

    assert res.shape == (1, 8, 3)

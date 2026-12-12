"""Data types and numbers of channels of the images (1 or 3), masks and distance maps (one) in the spatial transforms."""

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


@pytest.mark.parametrize("channels", [0, 1])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_mask_keeps_dtype_and_the_form_of_the_shape(name, dtype, channels):
    mask = _values(channels, dtype)

    res = _apply(name, {"image": np.zeros((SIZE, SIZE, 3), np.uint8), "mask": mask})[1]

    assert res.dtype == dtype
    assert res.ndim == mask.ndim


@pytest.mark.parametrize("channels", [0, 1])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_float16_distance_map_is_processed_like_the_float32_one(name, channels):
    dmap = _values(channels, np.float16)
    image = np.zeros((SIZE, SIZE, 3), np.uint8)

    res = _apply(name, slc.DataContainer((image, dmap), "ID"))[1]
    expected = _apply(name, slc.DataContainer((image, dmap.astype(np.float32)), "ID"))[1]

    assert res.dtype == np.float16
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float32), expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("name", ["flip_horizontal", "flip_vertical", "flip_both", "crop"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_images_and_masks_are_flipped_and_cropped_exactly(name, dtype):
    img = _values(3, np.float32).astype(np.uint16)
    mask = _values(1, np.float32).astype(dtype)

    res = _apply(name, {"image": img, "mask": mask})

    for item, orig in zip(res, (img, mask)):
        assert item.dtype == orig.dtype
        assert item.shape[2] == orig.shape[2]
        assert item.size and set(np.unique(item)) <= set(np.unique(orig))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_flip_does_not_change_a_mask_with_one_channel_in_shape(dtype):
    mask = _values(1, np.float32).astype(dtype)

    res = _apply("flip_horizontal", {"mask": mask})[0]

    assert res.shape == mask.shape
    np.testing.assert_array_equal(res, mask[:, ::-1])


def test_keep_ar_of_an_elongated_image_gives_sides_of_at_least_two_pixels():
    res = slt.Resize(8, keep_ar=True, height_first=False)({"image": np.zeros((2, 200, 3), np.uint8)}).data[0]

    assert res.shape == (2, 8, 3)

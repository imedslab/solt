"""Intensity transforms of floating point images, blurs and colour conversion of all the floating point types, and
clear errors for the types of images, which are not supported."""

import random

import numpy as np
import pytest
from scipy import ndimage

import solt.transforms as slt

SIZE = 12
FLOAT_DTYPES = [np.float16, np.float32, np.float64]


def _image(dtype=np.uint8, channels=3, high=256):
    shape = (SIZE, SIZE) if channels == 0 else (SIZE, SIZE, channels)
    values = np.random.RandomState(0).randint(0, high, size=shape)
    return values.astype(dtype)


def _float_image(dtype, channels=3):
    """A float image, which has exactly the values of a uint8 one divided by 255."""
    return (_image(np.uint8, channels) / 255.0).astype(dtype)


def _apply(trf, img, seed=5):
    random.seed(seed)
    return trf({"image": img}, return_torch=False).data[0]


def _tolerance(dtype):
    return 2e-3 if dtype == np.float16 else 1e-5


def _assert_matches_uint8(make, dtype, channels=3):
    """A float image gives the result of the uint8 one, up to the rounding of the uint8 result."""
    res = _apply(make(), _float_image(dtype, channels))
    expected = _apply(make(), _image(np.uint8, channels))

    assert res.dtype == dtype
    assert res.shape == expected.shape
    assert res.min() >= 0 and res.max() <= 1
    np.testing.assert_allclose(res.astype(np.float64), expected / 255.0, rtol=0, atol=1 / 255 + _tolerance(dtype))


INTENSITY = {
    "gamma": lambda: slt.GammaCorrection(p=1, gamma_range=(0.5, 0.5)),
    "gamma_dark": lambda: slt.GammaCorrection(p=1, gamma_range=(2, 2)),
    "contrast_up": lambda: slt.Contrast(p=1, contrast_range=(1.5, 1.5)),
    "contrast_down": lambda: slt.Contrast(p=1, contrast_range=(0.5, 0.5)),
    "brightness_up": lambda: slt.Brightness(p=1, brightness_range=(40, 40)),
    "brightness_down": lambda: slt.Brightness(p=1, brightness_range=(-40, -40)),
    "brightness_relative": lambda: slt.Brightness(p=1, brightness_range=(0.5, 0.5), relative=True),
    "brightness_relative_down": lambda: slt.Brightness(p=1, brightness_range=(-0.5, -0.5), relative=True),
    "brightness_contrast": lambda: slt.BrightnessContrast(p=1, brightness_range=(30, 30), contrast_range=(1.5, 1.5)),
    "brightness_contrast_relative": lambda: slt.BrightnessContrast(
        p=1, brightness_range=(0.25, 0.25), contrast_range=(0.75, 0.75), relative=True
    ),
}


@pytest.mark.parametrize("channels", [0, 1, 3])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("name", list(INTENSITY))
def test_intensity_transform_of_a_float_image_is_consistent_with_the_uint8_one(name, dtype, channels):
    _assert_matches_uint8(INTENSITY[name], dtype, channels)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("name", list(INTENSITY))
def test_intensity_transform_does_not_change_its_float_input(name, dtype):
    img = _float_image(dtype)
    original = img.copy()

    _apply(INTENSITY[name](), img)

    np.testing.assert_array_equal(img, original)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_float_results_are_clipped_to_the_0_1_range(dtype):
    img = np.array([[0.0, 0.5, 1.0]], dtype=dtype).reshape(1, 3, 1)

    bright = _apply(slt.Brightness(p=1, brightness_range=(255, 255)), img)
    dark = _apply(slt.Brightness(p=1, brightness_range=(-255, -255)), img)
    contrast = _apply(slt.Contrast(p=1, contrast_range=(2, 2)), img)

    np.testing.assert_array_equal(bright, np.ones_like(img))
    np.testing.assert_array_equal(dark, np.zeros_like(img))
    np.testing.assert_allclose(contrast.ravel().astype(float), [0, 1, 1])


def test_float_brightness_shift_is_given_on_the_0_255_scale():
    img = np.full((SIZE, SIZE, 1), 0.25, np.float32)

    res = _apply(slt.Brightness(p=1, brightness_range=(51, 51)), img)

    np.testing.assert_allclose(res, 0.25 + 51 / 255, rtol=0, atol=1e-6)


def test_relative_float_brightness_is_a_fraction_of_the_mean():
    img = np.full((SIZE, SIZE, 1), 0.25, np.float32)

    res = _apply(slt.Brightness(p=1, brightness_range=(0.5, 0.5), relative=True), img)

    np.testing.assert_allclose(res, 0.375, rtol=0, atol=1e-6)


@pytest.mark.parametrize("make", list(INTENSITY.values()), ids=list(INTENSITY))
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_intensity_transforms_of_integer_images_keep_their_dtype(make, dtype):
    res = _apply(make(), _image(dtype, high=200))

    assert res.dtype == dtype


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint32, np.uint64, bool])
@pytest.mark.parametrize("name", list(INTENSITY))
def test_intensity_transforms_reject_unsupported_types_with_a_clear_error(name, dtype):
    img = np.zeros((SIZE, SIZE, 3), dtype)

    with pytest.raises(TypeError, match=rf"\b{np.dtype(dtype).name}\b"):
        _apply(INTENSITY[name](), img)


# --- Blurs --------------------------------------------------------------------------------------------------------

BLURS = {
    "gaussian": lambda: slt.Blur(p=1, blur_type="g", k_size=5, gaussian_sigma=1.5),
    "median_3": lambda: slt.Blur(p=1, blur_type="m", k_size=3),
    "median_5": lambda: slt.Blur(p=1, blur_type="m", k_size=5),
    "median_7": lambda: slt.Blur(p=1, blur_type="m", k_size=7),
    "median_9": lambda: slt.Blur(p=1, blur_type="m", k_size=9),
    "motion": lambda: slt.Blur(p=1, blur_type="mo", k_size=5),
}


@pytest.mark.parametrize("channels", [0, 1, 3])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("name", list(BLURS))
def test_blur_of_a_float_image_keeps_the_dtype_and_matches_the_float32_result(name, dtype, channels):
    img = _float_image(dtype, channels)

    res = _apply(BLURS[name](), img)
    expected = _apply(BLURS[name](), img.astype(np.float32))

    assert res.dtype == dtype
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float64), expected, rtol=0, atol=1e-3 if dtype == np.float16 else 1e-6)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32, np.float64])
@pytest.mark.parametrize("channels", [0, 1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("k", [3, 5, 7, 9])
def test_median_blur_is_the_median_of_the_neighbourhood_for_any_type_and_number_of_channels(k, channels, dtype):
    img = _image(dtype, channels, high=100)

    res = _apply(slt.Blur(p=1, blur_type="m", k_size=k), img)

    size = (k, k) if channels == 0 else (k, k, 1)
    expected = ndimage.median_filter(img, size=size, mode="nearest")
    assert res.dtype == dtype
    np.testing.assert_array_equal(res.reshape(expected.shape), expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("blur_type", ["g", "mo"])
def test_blur_of_many_channels_is_the_blur_of_every_channel(blur_type, dtype):
    img = _image(dtype, 6, high=100)

    res = _apply(slt.Blur(p=1, blur_type=blur_type, k_size=5, gaussian_sigma=1.5), img)
    blur = slt.Blur(p=1, blur_type=blur_type, k_size=5, gaussian_sigma=1.5)
    channels = [_apply(blur, img[:, :, c]) for c in range(6)]

    assert res.dtype == dtype
    np.testing.assert_allclose(res.astype(np.float64), np.dstack(channels).astype(np.float64), rtol=0, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint32, np.uint64, bool])
@pytest.mark.parametrize("name", list(BLURS))
def test_blur_rejects_unsupported_types_with_a_clear_error(name, dtype):
    with pytest.raises(TypeError, match=rf"\b{np.dtype(dtype).name}\b"):
        _apply(BLURS[name](), np.zeros((SIZE, SIZE, 3), dtype))


# --- Colour conversion --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("keep_dim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rgb2gs_of_a_float_image_keeps_the_dtype_and_matches_the_uint8_result(dtype, keep_dim):
    img = _float_image(dtype)

    res = _apply(slt.CvtColor("rgb2gs", keep_dim=keep_dim), img)
    expected = _apply(slt.CvtColor("rgb2gs", keep_dim=keep_dim), _image(np.uint8))

    assert res.dtype == dtype
    assert res.shape == expected.shape
    np.testing.assert_allclose(res.astype(np.float64), expected / 255.0, rtol=0, atol=1 / 255 + _tolerance(dtype))


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_rgb2gs_keeps_the_other_supported_types(dtype):
    assert _apply(slt.CvtColor("rgb2gs"), _image(dtype, high=100)).dtype == dtype


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint32, bool])
def test_rgb2gs_rejects_unsupported_types_with_a_clear_error(dtype):
    with pytest.raises(TypeError, match=rf"\b{np.dtype(dtype).name}\b"):
        _apply(slt.CvtColor("rgb2gs"), np.zeros((SIZE, SIZE, 3), dtype))

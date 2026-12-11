"""Intensity transforms, blurs and colour conversion of uint8 and uint16 images."""

import random

import numpy as np
import pytest
from scipy import ndimage

import solt.transforms as slt

SIZE = 12
IMAGE_DTYPES = [np.uint8, np.uint16]


def _image(dtype=np.uint8, channels=3, high=256):
    shape = (SIZE, SIZE) if channels == 0 else (SIZE, SIZE, channels)
    values = np.random.RandomState(0).randint(0, high, size=shape)
    return values.astype(dtype)


def _apply(trf, img, seed=5):
    random.seed(seed)
    return trf({"image": img}, return_torch=False).data[0]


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


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("name", list(INTENSITY))
def test_intensity_transform_does_not_change_its_input(name, dtype):
    img = _image(dtype)
    original = img.copy()

    _apply(INTENSITY[name](), img)

    np.testing.assert_array_equal(img, original)


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
def test_results_are_clipped_to_the_range_of_the_dtype(dtype):
    max_value = np.iinfo(dtype).max
    img = np.array([[0, max_value // 2, max_value]], dtype=dtype).reshape(1, 3, 1)

    bright = _apply(slt.Brightness(p=1, brightness_range=(255, 255)), img)
    dark = _apply(slt.Brightness(p=1, brightness_range=(-255, -255)), img)
    contrast = _apply(slt.Contrast(p=1, contrast_range=(2, 2)), img)

    assert bright.dtype == dark.dtype == contrast.dtype == dtype
    assert bright.max() == max_value
    assert dark.min() == 0
    np.testing.assert_array_equal(contrast.ravel(), [0, max_value - 1, max_value])


@pytest.mark.parametrize("make", list(INTENSITY.values()), ids=list(INTENSITY))
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_intensity_transforms_of_integer_images_keep_their_dtype(make, dtype):
    res = _apply(make(), _image(dtype, high=200))

    assert res.dtype == dtype


# --- Blurs --------------------------------------------------------------------------------------------------------

BLURS = {
    "gaussian": lambda: slt.Blur(p=1, blur_type="g", k_size=5, gaussian_sigma=1.5),
    "median_3": lambda: slt.Blur(p=1, blur_type="m", k_size=3),
    "median_5": lambda: slt.Blur(p=1, blur_type="m", k_size=5),
    "median_7": lambda: slt.Blur(p=1, blur_type="m", k_size=7),
    "median_9": lambda: slt.Blur(p=1, blur_type="m", k_size=9),
    "motion": lambda: slt.Blur(p=1, blur_type="mo", k_size=5),
}


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("channels", [0, 1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("k", [3, 5, 7, 9])
def test_median_blur_is_the_median_of_the_neighbourhood_for_any_number_of_channels(k, channels, dtype):
    img = _image(dtype, channels, high=100)

    res = _apply(slt.Blur(p=1, blur_type="m", k_size=k), img)

    size = (k, k) if channels == 0 else (k, k, 1)
    expected = ndimage.median_filter(img, size=size, mode="nearest")
    assert res.dtype == dtype
    np.testing.assert_array_equal(res.reshape(expected.shape), expected)


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("blur_type", ["g", "mo"])
def test_blur_of_many_channels_is_the_blur_of_every_channel(blur_type, dtype):
    img = _image(dtype, 6, high=100)

    res = _apply(slt.Blur(p=1, blur_type=blur_type, k_size=5, gaussian_sigma=1.5), img)
    blur = slt.Blur(p=1, blur_type=blur_type, k_size=5, gaussian_sigma=1.5)
    channels = [_apply(blur, img[:, :, c]) for c in range(6)]

    assert res.dtype == dtype
    np.testing.assert_allclose(res.astype(np.float64), np.dstack(channels).astype(np.float64), rtol=0, atol=1e-4)


# --- Colour conversion --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
def test_rgb2gs_keeps_the_dtype(dtype):
    assert _apply(slt.CvtColor("rgb2gs"), _image(dtype, high=100)).dtype == dtype

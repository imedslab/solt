"""Images of the supported shapes and dtypes must be processed, keeping their shape and dtype."""

import random

import numpy as np
import pytest
import torch

import solt.core as slc
import solt.transforms as slt

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def _rgb(value=100, dtype=np.uint8, channels=3):
    return np.full((16, 16, channels), value, dtype=dtype)


# --- Conversion to torch ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(8, 8), (8, 8, 1)], ids=["hw", "hw1"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_grayscale_image_goes_through_a_stream_with_default_arguments(shape, dtype):
    res = slc.Stream([])({"image": np.zeros(shape, dtype)})
    assert res["image"].shape == (1, 8, 8)
    assert torch.isfinite(res["image"]).all()


@pytest.mark.parametrize(
    "mean, std",
    [((0, 0, 0), (1, 1, 1)), ([0, 0, 0], [1, 1, 1]), (np.array([0, 0, 0]), np.array([1, 1, 1]))],
    ids=["tuple", "list", "array"],
)
def test_integer_mean_and_std_work_with_several_images(mean, std):
    res = slc.Stream([])({"images": [_rgb(255), _rgb(255)]}, mean=mean, std=std)
    for img in res["images"]:
        torch.testing.assert_close(img, torch.ones(3, 16, 16))


def test_mean_without_std_is_used():
    res = slc.Stream([])({"image": _rgb(255)}, mean=(0.0, 0.0, 0.0))
    torch.testing.assert_close(res["image"], torch.ones(3, 16, 16) / IMAGENET_STD)


def test_std_without_mean_is_used():
    res = slc.Stream([])({"image": _rgb(255)}, std=(1.0, 1.0, 1.0))
    torch.testing.assert_close(res["image"], torch.ones(3, 16, 16) - IMAGENET_MEAN)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_image_is_not_divided_by_255(dtype):
    res = slc.Stream([])({"image": _rgb(0.5, dtype)}, normalize=False)
    torch.testing.assert_close(res["image"].float(), torch.full((3, 16, 16), 0.5))


# --- 2D grayscale images ------------------------------------------------------------------------------------------

TRANSFORMS_OF_GRAYSCALE_IMAGES = {
    "flip_vertical": lambda: slt.Flip(p=1, axis=0),
    "flip_horizontal": lambda: slt.Flip(p=1, axis=1),
    "flip_both": lambda: slt.Flip(p=1, axis=-1),
    "noise": lambda: slt.Noise(p=1),
    "rotate": lambda: slt.Rotate(angle_range=(10, 10), p=1),
    "rotate_90": lambda: slt.Rotate90(k=1, p=1),
    "crop": lambda: slt.Crop(8),
    "pad": lambda: slt.Pad(20),
    "resize": lambda: slt.Resize((16, 16)),
    "salt_and_pepper": lambda: slt.SaltAndPepper(p=1),
    "gamma": lambda: slt.GammaCorrection(p=1),
    "blur": lambda: slt.Blur(p=1),
    "cutout": lambda: slt.CutOut(2, p=1),
    "gridmask": lambda: slt.GridMask(p=1),
}


@pytest.mark.parametrize("name", list(TRANSFORMS_OF_GRAYSCALE_IMAGES))
def test_transform_accepts_a_grayscale_image_without_channel_axis(name):
    res = TRANSFORMS_OF_GRAYSCALE_IMAGES[name]()({"image": np.zeros((16, 16), np.uint8)}).data[0]
    assert res.ndim == 3
    assert res.shape[2] == 1


# --- uint16 and multi-channel images ------------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_gamma_correction_of_a_uint16_image(gamma):
    img = np.array([[0, 1000], [30000, 65535]], dtype=np.uint16).reshape((2, 2, 1))
    res = slt.GammaCorrection(p=1, gamma_range=(gamma, gamma))({"image": img}).data[0]

    assert res.dtype == np.uint16
    np.testing.assert_allclose(res.astype(float), (img / 65535.0) ** (1 / gamma) * 65535, rtol=0, atol=1)


def test_contrast_of_a_uint16_image():
    res = slt.Contrast(p=1, contrast_range=(0.5, 0.5))({"image": _rgb(30000, np.uint16)}).data[0]
    assert res.dtype == np.uint16
    np.testing.assert_allclose(res, 15000, rtol=0, atol=1)


# The unit of the brightness shift of uint16 images is not fixed here, only its direction
def test_brightness_of_a_uint16_image():
    res = slt.Brightness(p=1, brightness_range=(10, 10))({"image": _rgb(30000, np.uint16)}).data[0]
    assert res.dtype == np.uint16
    assert (res > 30000).all()


def test_brightness_contrast_of_a_uint16_image():
    trf = slt.BrightnessContrast(p=1, brightness_range=(10, 10), contrast_range=(0.5, 0.5))
    res = trf({"image": _rgb(30000, np.uint16)}).data[0]
    assert res.dtype == np.uint16
    assert ((res > 15000) & (res < 30000)).all()


@pytest.mark.parametrize("channels", [1, 3])
def test_jpeg_compression_keeps_the_dtype_of_uint16_images(channels):
    img = _rgb(30000, np.uint16, channels)
    res = slt.JPEGCompression(p=1, quality_range=(80, 80))({"image": img}).data[0]

    assert res.dtype == np.uint16
    assert res.shape == img.shape
    # JPEG has 8 bits, so the intensities stay close to the original ones, but not exact
    np.testing.assert_allclose(res.astype(float), img.astype(float), rtol=0, atol=2 * 257)


def test_jpeg_compression_keeps_the_fourth_channel():
    img = _rgb(100, channels=4)
    img[..., 3] = 200
    res = slt.JPEGCompression(p=1, quality_range=(80, 80))({"image": img}).data[0]

    assert res.shape == img.shape
    np.testing.assert_array_equal(res[..., 3], img[..., 3])


def test_noise_of_the_selected_images_only_ignores_the_dtype_of_the_others():
    random.seed(0)
    data = {"images": [_rgb(100, np.uint8), _rgb(30000, np.uint16)]}
    res = slt.Noise(p=1, data_indices=(1,))(data).data

    np.testing.assert_array_equal(res[0], data["images"][0])
    assert res[1].dtype == np.uint16
    assert not np.array_equal(res[1], data["images"][1])

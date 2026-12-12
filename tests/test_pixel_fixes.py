import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt


def _run(trf, img, types="I"):
    items = img if isinstance(img, tuple) else (img,)
    return trf(slc.DataContainer(items, types), return_torch=False)


# Item 1: the messages of the shared validators name the real argument
@pytest.mark.parametrize(
    "name,build",
    [
        ("gain_range", lambda: slt.Noise(gain_range=(0.7, 0.3))),
        ("gain_range", lambda: slt.SaltAndPepper(gain_range=(0.7, 0.3))),
        ("salt_p", lambda: slt.SaltAndPepper(salt_p=(0.7, 0.3))),
        ("blur_type", lambda: slt.Blur(blur_type="x")),
        ("blur_type", lambda: slt.Blur(blur_type=1)),
        ("gaussian_sigma", lambda: slt.Blur(gaussian_sigma=(3, 1))),
        ("dx_range", lambda: slt.KeypointsJitter(dx_range=(0.7, 0.3))),
        ("dy_range", lambda: slt.KeypointsJitter(dy_range=(0.7, 0.3))),
        ("quality_range", lambda: slt.JPEGCompression(quality_range=(90, 10))),
        ("gamma_range", lambda: slt.GammaCorrection(gamma_range=(3, 1))),
        ("contrast_range", lambda: slt.Contrast(contrast_range=(3, 1))),
        ("contrast_range", lambda: slt.BrightnessContrast(contrast_range=(3, 1))),
        ("brightness_range", lambda: slt.Brightness(brightness_range=(3, 1))),
        ("brightness_range", lambda: slt.BrightnessContrast(brightness_range=(3, 1))),
        ("h_range", lambda: slt.HSV(h_range=(3, 1))),
        ("s_range", lambda: slt.HSV(s_range=(3, 1))),
        ("v_range", lambda: slt.HSV(v_range=(3, 1))),
        ("mode", lambda: slt.CvtColor(mode="x")),
        ("mode", lambda: slt.GridMask(mode="x")),
        ("d_range", lambda: slt.GridMask(d_range=(5, 2))),
    ],
)
def test_validator_messages_name_the_argument(name, build):
    with pytest.raises((TypeError, ValueError)) as info:
        build()
    message = str(info.value)
    assert f"{name} must" in message, message


# Item 2: linear look-up tables round to the nearest integer
@pytest.mark.parametrize("dtype,scale", [(np.uint8, 1), (np.uint16, 257)])
def test_brightness_rounds_to_nearest(dtype, scale):
    img = np.full((4, 4, 1), 10 * scale, dtype)
    res = _run(slt.Brightness(brightness_range=(3.7, 3.7), p=1), img).data[0]
    assert res[0, 0, 0] == np.rint(10 * scale + 3.7 * scale)
    assert res.dtype == dtype


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_contrast_rounds_to_nearest(dtype):
    img = np.full((4, 4, 1), 7, dtype)
    res = _run(slt.Contrast(contrast_range=(1.4, 1.4), p=1), img).data[0]
    assert res[0, 0, 0] == 10  # 9.8


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_brightness_contrast_rounds_to_nearest(dtype):
    img = np.full((4, 4, 1), 7, dtype)
    trf = slt.BrightnessContrast(brightness_range=(0, 0), contrast_range=(1.4, 1.4), p=1)
    assert _run(trf, img).data[0][0, 0, 0] == 10


def test_relative_brightness_rounds_to_nearest():
    img = np.full((4, 4, 1), 10, np.uint8)
    res = _run(slt.Brightness(brightness_range=(0.37, 0.37), relative=True, p=1), img).data[0]
    assert res[0, 0, 0] == 14  # 10 + 3.7


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_linear_transforms_keep_clipping_and_identity(dtype):
    info = np.iinfo(dtype)
    img = np.array([[0, 1, info.max // 2, info.max - 1, info.max]], dtype)[:, :, None]
    img = np.repeat(img, 2, axis=0)
    np.testing.assert_array_equal(_run(slt.Contrast(contrast_range=(1, 1), p=1), img).data[0], img)
    np.testing.assert_array_equal(_run(slt.Brightness(brightness_range=(0, 0), p=1), img).data[0], img)
    np.testing.assert_array_equal(_run(slt.BrightnessContrast(contrast_range=(1, 1), p=1), img).data[0], img)
    up = _run(slt.Brightness(brightness_range=(100, 100), p=1), img).data[0]
    assert up.max() == info.max
    down = _run(slt.Brightness(brightness_range=(-100, -100), p=1), img).data[0]
    assert down.min() == 0


# Item 3: CutOut sizes
@pytest.mark.parametrize(
    "size",
    [
        1.01,
        2.5,
        0.0,
        -0.5,
        0,
        -1,
        (1.5, 0.5),
        (0.5, 1.2),
        ((0.0, 0.0), 0.5),
        ((0, 0), 2),
        ((-1, 3), 2),
        ((0.5, 1.5), (0.1, 0.2)),
    ],
)
def test_cutout_rejects_sizes_out_of_range(size):
    with pytest.raises((TypeError, ValueError)) as info:
        slt.CutOut(cutout_size=size)
    assert "cutout_size" in str(info.value)
    assert "must be" in str(info.value)


def test_cutout_message_shows_the_received_value():
    with pytest.raises(ValueError, match=r"CutOut: cutout_size must be a fraction.*1\.01"):
        slt.CutOut(cutout_size=1.01)


@pytest.mark.parametrize("size", [1.0, 0.5, 1, 3, (1.0, 1.0), ((0.1, 1.0), 0.2), ((1, 4), (2, 3)), ((0, 4), 2), ((0.0, 0.5), 0.5)])
def test_cutout_accepts_valid_sizes(size):
    slt.CutOut(cutout_size=size)


def test_cutout_of_the_whole_image():
    img = np.full((5, 5, 1), 9, np.uint8)
    res = _run(slt.CutOut(cutout_size=1.0, p=1), img).data[0]
    assert res.sum() == 0


# Item 3: JPEG quality
@pytest.mark.parametrize(
    "quality,expected",
    [
        (0.29, (29, 100)),
        (0.5, (50, 100)),
        ((0.29, 0.57), (29, 57)),
        (0.0, (0, 100)),
        (1.0, (100, 100)),
        (np.float32(0.75), (75, 100)),
    ],
)
def test_jpeg_float_quality_is_rounded_to_a_percent(quality, expected):
    assert slt.JPEGCompression(quality_range=quality).quality_range == expected


@pytest.mark.parametrize(
    "quality", [float("nan"), (0.5, float("nan")), (float("nan"), float("nan")), float("inf"), (0.1, float("inf"))]
)
def test_jpeg_quality_range_rejects_non_finite(quality):
    with pytest.raises(ValueError, match="quality_range.*(nan|inf)"):
        slt.JPEGCompression(quality_range=quality)


@pytest.mark.parametrize("quality", [1.5, -0.1, (0.2, 1.1), 101, -5])
def test_jpeg_quality_out_of_range(quality):
    with pytest.raises(ValueError, match="quality_range"):
        slt.JPEGCompression(quality_range=quality)


# Item 3: dtype problems are TypeError, shape problems are ValueError
@pytest.mark.parametrize(
    "build,img,exc,words",
    [
        (lambda: slt.HSV(p=1), np.zeros((4, 4, 3), np.uint16), TypeError, ("HSV", "uint8", "uint16")),
        (lambda: slt.HSV(p=1), np.zeros((4, 4, 1), np.uint8), ValueError, ("HSV", "3 channels", "(4, 4, 1)")),
        (
            lambda: slt.IntensityRemap(p=1),
            np.zeros((4, 4), np.uint16),
            TypeError,
            ("IntensityRemap", "uint8", "uint16"),
        ),
        (lambda: slt.IntensityRemap(p=1), np.zeros((4, 4, 1), np.uint16), TypeError, ("IntensityRemap", "uint16")),
        (lambda: slt.IntensityRemap(p=1), np.zeros((4, 4, 3), np.uint8), ValueError, ("IntensityRemap", "(4, 4, 3)")),
    ],
)
def test_dtype_is_type_error_and_shape_is_value_error(build, img, exc, words):
    with pytest.raises(exc) as info:
        _run(build(), img)
    for word in words:
        assert word in str(info.value)


# Item 4: CvtColor with a 2-D image works like HxWx1
@pytest.mark.parametrize("keep_dim", [True, False])
def test_cvt_color_gs2rgb_of_a_2d_image(keep_dim):
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    res = _run(slt.CvtColor("gs2rgb", keep_dim=keep_dim), img).data[0]
    assert res.shape == (4, 4, 3)
    for c in range(3):
        np.testing.assert_array_equal(res[:, :, c], img)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_cvt_color_rgb2gs_of_a_2d_image_is_a_no_op(dtype):
    img = np.arange(16, dtype=dtype).reshape(4, 4)
    for keep_dim in (True, False):
        res = _run(slt.CvtColor("rgb2gs", keep_dim=keep_dim), img).data[0]
        # The data container returns a 2-D image with a channel axis, as for the other transforms
        np.testing.assert_array_equal(res[:, :, 0], img)
        assert res.shape == (4, 4, 1)
        assert res.dtype == dtype


def test_cvt_color_of_a_2d_image_matches_the_one_channel_image():
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    for mode in ("gs2rgb", "rgb2gs"):
        flat = _run(slt.CvtColor(mode), img).data[0]
        deep = _run(slt.CvtColor(mode), img[:, :, None]).data[0]
        np.testing.assert_array_equal(flat.reshape(deep.shape), deep)


# Item 5: SaltAndPepper probabilities
@pytest.mark.parametrize(
    "salt_p,expected", [(0, (0.0, 0.0)), (1, (1.0, 1.0)), (np.int64(1), (1.0, 1.0)), (0.0, (0.0, 0.0))]
)
def test_salt_and_pepper_accepts_int_salt_p(salt_p, expected):
    assert slt.SaltAndPepper(salt_p=salt_p).salt_p == expected


@pytest.mark.parametrize("gain,expected", [(0, (0.0, 0.0)), (1, (0.0, 1.0)), (np.int64(1), (0.0, 1.0))])
def test_salt_and_pepper_accepts_int_gain_range(gain, expected):
    assert slt.SaltAndPepper(gain_range=gain).gain_range == expected


def test_salt_and_pepper_int_probabilities_work():
    img = np.full((8, 8, 1), 100, np.uint8)
    salt = _run(slt.SaltAndPepper(p=1, gain_range=(1, 1), salt_p=1), img).data[0]
    assert (salt == 255).all()
    pepper = _run(slt.SaltAndPepper(p=1, gain_range=(1, 1), salt_p=0), img).data[0]
    assert (pepper == 0).all()


@pytest.mark.parametrize("value", [2, -1, 5])
def test_salt_and_pepper_out_of_range_ints_are_value_errors(value):
    with pytest.raises(ValueError, match="salt_p"):
        slt.SaltAndPepper(salt_p=value)
    with pytest.raises(ValueError, match="gain_range"):
        slt.SaltAndPepper(gain_range=value)


@pytest.mark.parametrize("value", [True, False, np.bool_(True), "1", 1j])
def test_salt_and_pepper_still_rejects_other_types(value):
    with pytest.raises(TypeError, match="salt_p"):
        slt.SaltAndPepper(salt_p=value)
    with pytest.raises(TypeError, match="gain_range"):
        slt.SaltAndPepper(gain_range=value)


def test_salt_and_pepper_none_salt_p_means_only_pepper():
    assert slt.SaltAndPepper(salt_p=None).salt_p == (0, 0)
    img = np.full((8, 8, 1), 100, np.uint8)
    res = _run(slt.SaltAndPepper(p=1, gain_range=(1.0, 1.0), salt_p=None), img).data[0]
    assert (res == 0).all()


# Item 6: Noise of images with their own shapes
def test_noise_of_images_with_different_shapes_and_channels_has_their_own_shapes():
    imgs = (np.full((6, 8, 1), 50, np.uint8), np.full((6, 8, 3), 50, np.uint16), np.full((6, 8, 3), 50, np.uint8))
    res = _run(slt.Noise(gain_range=(0.5, 0.5), p=1), imgs, "III").data
    assert [r.shape for r in res] == [i.shape for i in imgs]
    assert [r.dtype for r in res] == [i.dtype for i in imgs]
    assert all(r.std() > 0 for r in res)

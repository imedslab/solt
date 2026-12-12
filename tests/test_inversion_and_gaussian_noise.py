import random

import numpy as np
import pytest

import solt.core as slc
import solt.utils as slu
import solt.transforms as slt


def _img(dtype, shape=(20, 30, 3), seed=0):
    rng = np.random.RandomState(seed)
    return rng.randint(0, np.iinfo(dtype).max + 1, shape).astype(dtype)


# IntensityInversion


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 1), (20, 30, 3)])
def test_inversion_is_max_minus_x_and_keeps_dtype(dtype, shape):
    img = _img(dtype, shape)
    res = slt.IntensityInversion(p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0]
    assert res.dtype == dtype
    np.testing.assert_array_equal(res.reshape(img.shape), np.iinfo(dtype).max - img.astype(np.int64))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_inversion_twice_restores_the_image(dtype):
    img = _img(dtype)
    trf = slt.IntensityInversion(p=1)
    res = trf(slc.DataContainer((trf(slc.DataContainer((img,), "I"), return_torch=False).data[0],), "I"), return_torch=False)
    np.testing.assert_array_equal(res.data[0], img)


def test_inversion_leaves_masks_distance_maps_and_the_input_alone():
    img, mask, dmap = _img(np.uint8), _img(np.uint8, (20, 30), 1), np.random.rand(20, 30).astype(np.float32)
    img_before = img.copy()
    res = slt.IntensityInversion(p=1)(slc.DataContainer((img, mask, dmap), "IMD"), return_torch=False)
    np.testing.assert_array_equal(res.data[1].squeeze(), mask)
    np.testing.assert_array_equal(res.data[2].squeeze(), dmap)
    np.testing.assert_array_equal(img, img_before)


def test_inversion_p_zero_does_nothing_and_data_indices_select_the_image():
    a, b = _img(np.uint8, seed=1), _img(np.uint8, seed=2)
    res = slt.IntensityInversion(p=0)(slc.DataContainer((a, b), "II"), return_torch=False)
    np.testing.assert_array_equal(res.data[0], a)
    res = slt.IntensityInversion(p=1, data_indices=(1,))(slc.DataContainer((a, b), "II"), return_torch=False)
    np.testing.assert_array_equal(res.data[0], a)
    np.testing.assert_array_equal(res.data[1], 255 - b)


# GaussianNoise


def test_gaussian_noise_sigma_range_parsing():
    assert slt.GaussianNoise().sigma_range == (0, 5)
    assert slt.GaussianNoise(sigma_range=None).sigma_range == (0, 5)
    assert slt.GaussianNoise(sigma_range=3).sigma_range == (0, 3)
    assert slt.GaussianNoise(sigma_range=np.float32(2)).sigma_range == (0, 2.0)
    assert slt.GaussianNoise(sigma_range=(1, 2)).sigma_range == (1, 2)


@pytest.mark.parametrize(
    "value, exc",
    [
        (-1, ValueError),
        ((-1, 2), ValueError),
        ((3, 1), ValueError),
        (float("nan"), ValueError),
        ((0, float("inf")), ValueError),
        ("a", TypeError),
        (True, TypeError),
        ((1, 2, 3), ValueError),
    ],
)
def test_gaussian_noise_rejects_bad_sigma_range(value, exc):
    with pytest.raises(exc, match="sigma_range"):
        slt.GaussianNoise(sigma_range=value)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gaussian_noise_zero_sigma_is_identity(dtype):
    img = _img(dtype)
    res = slt.GaussianNoise(sigma_range=(0, 0), p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0]
    np.testing.assert_array_equal(res, img)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gaussian_noise_has_the_requested_std_mean_and_the_same_in_every_channel(dtype):
    maxv = np.iinfo(dtype).max
    img = np.full((200, 200, 3), maxv // 2, dtype)
    sigma = 10
    res = slt.GaussianNoise(sigma_range=(sigma, sigma), p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0]
    assert res.dtype == dtype
    diff = res.astype(np.float64) - img
    scale = maxv / 255
    assert abs(diff.mean()) < 0.05 * sigma * scale
    assert abs(diff.std() - sigma * scale) < 0.05 * sigma * scale
    np.testing.assert_array_equal(res[..., 0], res[..., 1])
    np.testing.assert_array_equal(res[..., 0], res[..., 2])


def test_gaussian_noise_clips_and_does_not_wrap_around():
    for value in (0, 255):
        img = np.full((100, 100), value, np.uint8)
        res = slt.GaussianNoise(sigma_range=(50, 50), p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0]
        assert (res.astype(int) - value).max() <= 255 - value and res.min() >= 0
        if value == 0:
            assert res.min() == 0 and res.max() > 0
        else:
            assert res.max() == 255 and res.min() < 255


@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 1), (20, 30, 3)])
def test_gaussian_noise_keeps_the_shape_conventions(shape):
    img = _img(np.uint8, shape)
    res = slt.GaussianNoise(p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0]
    assert res.shape == (20, 30, 1 if len(shape) == 2 else shape[-1])


def test_gaussian_noise_is_reproducible_with_random_seed_only():
    img = _img(np.uint8)
    out = []
    for _ in range(2):
        random.seed(42)
        np.random.seed(len(out))  # the NumPy global state must not matter
        out.append(slt.GaussianNoise(sigma_range=(1, 8), p=1)(slc.DataContainer((img,), "I"), return_torch=False).data[0])
    np.testing.assert_array_equal(out[0], out[1])


def test_gaussian_noise_masks_and_input_are_untouched_and_images_of_the_same_size_share_noise():
    img, mask = _img(np.uint8), _img(np.uint8, (20, 30), 1)
    before = img.copy()
    res = slt.GaussianNoise(sigma_range=(5, 5), p=1)(slc.DataContainer((img, mask, img.copy()), "IMI"), return_torch=False)
    np.testing.assert_array_equal(res.data[1].squeeze(), mask)
    np.testing.assert_array_equal(img, before)
    np.testing.assert_array_equal(res.data[0], res.data[2])


def test_gaussian_x_get_noise_of_their_shape():
    res = slt.GaussianNoise(sigma_range=(5, 5), p=1)(
        slc.DataContainer((_img(np.uint8, (20, 30, 3)), _img(np.uint8, (20, 30))), "II"), return_torch=False
    )
    assert res.data[0].shape == (20, 30, 3) and res.data[1].shape == (20, 30, 1)


def test_gaussian_noise_serialization_round_trip():
    stream = slc.Stream([slt.GaussianNoise(sigma_range=(1, 2), p=0.3, data_indices=(0,))])
    loaded = slu.from_json(stream.to_json())
    assert loaded.to_dict() == stream.to_dict()
    assert loaded.transforms[0].sigma_range == (1, 2)

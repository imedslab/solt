"""Any valid NumPy array must be accepted, or rejected with a clear error, without changing its shape or dtype."""

import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt

SIZE = 16

# Transforms defined by a matrix, which interpolate the data
WARPS = {
    "rotate": lambda: slt.Rotate(angle_range=(30, 30), p=1),
    "rotate_nearest": lambda: slt.Rotate(angle_range=(30, 30), interpolation="nearest", p=1),
    "rotate_bicubic": lambda: slt.Rotate(angle_range=(30, 30), interpolation="bicubic", p=1),
    "shear": lambda: slt.Shear(range_x=(0.2, 0.2), p=1),
    "scale": lambda: slt.Scale(range_x=(1.3, 1.3), p=1),
    "translate": lambda: slt.Translate(range_x=(2, 2), p=1),
    "projection": lambda: slt.Projection(v_range=(0.002, 0.002), p=1),
    "fused_stream": lambda: slc.Stream(
        [slt.Rotate90(k=1, p=1), slt.Rotate(angle_range=(30, 30), p=1)], optimize_stack=True
    ),
}

# Transforms, which move or resize the data, without a matrix
SPATIAL = {
    "flip_vertical": lambda: slt.Flip(p=1, axis=0),
    "flip_horizontal": lambda: slt.Flip(p=1, axis=1),
    "flip_both": lambda: slt.Flip(p=1, axis=-1),
    "pad": lambda: slt.Pad(24),
    "pad_reflect": lambda: slt.Pad(24, padding="r"),
    "resize": lambda: slt.Resize((20, 12)),
    "random_resized_crop": lambda: slt.RandomResizedCrop((8, 8)),
}

# Transforms, which can only select or reorder the pixels of masks, or do not touch masks at all
EXACT = {
    "rotate_90": lambda: slt.Rotate90(k=1, p=1),
    "pad_none": lambda: slt.Pad(),
    "resize_none": lambda: slt.Resize(),
    "crop": lambda: slt.Crop(8),
    "crop_none": lambda: slt.Crop(),
    "random_crop_without_resize": lambda: slt.RandomResizedCrop(None),
    "noise": lambda: slt.Noise(p=1),
    "gamma": lambda: slt.GammaCorrection(p=1),
    "salt_and_pepper": lambda: slt.SaltAndPepper(p=1),
    "blur_gaussian": lambda: slt.Blur(p=1),
    "blur_median": lambda: slt.Blur(p=1, blur_type="m"),
    "blur_motion": lambda: slt.Blur(p=1, blur_type="mo"),
    "hsv": lambda: slt.HSV(h_range=(10, 10), p=1),
    "intensity_remap": lambda: slt.IntensityRemap(p=1),
    "gs2rgb": lambda: slt.CvtColor("gs2rgb"),
    "rgb2gs": lambda: slt.CvtColor("rgb2gs"),
    "contrast": lambda: slt.Contrast(p=1, contrast_range=(0.5, 0.5)),
    "brightness": lambda: slt.Brightness(p=1, brightness_range=(10, 10)),
    "brightness_relative": lambda: slt.Brightness(p=1, brightness_range=(0.2, 0.2), relative=True),
    "brightness_contrast": lambda: slt.BrightnessContrast(p=1, brightness_range=(10, 10)),
    "cutout": lambda: slt.CutOut(6, p=1),
    "gridmask": lambda: slt.GridMask(d_range=(4, 4), p=1),
    "gridmask_rotated": lambda: slt.GridMask(d_range=(4, 4), rotate=(30, 30), p=1),
    "keypoints_jitter": lambda: slt.KeypointsJitter(p=1, dx_range=0.1),
    "jpeg": lambda: slt.JPEGCompression(p=1, quality_range=(50, 50)),
    "jpeg_lossless": lambda: slt.JPEGCompression(p=1),
}

TRANSFORMS = {**WARPS, **SPATIAL, **EXACT}


def _apply(name, data, **kwargs):
    """Applies a transform with the same random parameters at every call."""
    random.seed(7)
    kwargs.setdefault("return_torch", False)
    return TRANSFORMS[name]()(data, **kwargs)


def _image(name="", dtype=np.uint8, channels=None):
    """A random image, which the transform of the given name supports."""
    if channels is None:
        channels = 1 if name == "intensity_remap" else 3
    shape = (SIZE, SIZE) if channels == 0 else (SIZE, SIZE, channels)
    values = np.random.RandomState(0).randint(1, 200, size=shape)
    if np.issubdtype(dtype, np.floating):
        return (values / 255.0).astype(dtype)
    return values.astype(dtype)


def _mask(shape=(SIZE, SIZE), dtype=np.uint8, n_labels=4):
    return np.random.RandomState(1).randint(0, n_labels, size=shape).astype(dtype)


def _distance_map():
    return np.random.RandomState(2).rand(SIZE, SIZE).astype(np.float32)


def _read_only(arr):
    arr = arr.copy()
    arr.flags.writeable = False
    return arr


def test_every_transform_is_covered_by_these_tests():
    covered = set()
    for make in TRANSFORMS.values():
        trf = make()
        covered |= {type(t).__name__ for t in getattr(trf, "transforms", [trf])}
    assert covered == set(slt.__all__)


# --- Strides ------------------------------------------------------------------------------------------------------

# Views of the data with negative strides, e.g. BGR to RGB conversion or flipping
VIEWS = {
    "reversed_columns": lambda a: a[:, ::-1],
    "reversed_rows": lambda a: a[::-1],
    "reversed_channels": lambda a: a[..., ::-1],
}


@pytest.mark.parametrize("view", list(VIEWS))
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_image_with_negative_strides_is_converted_to_torch_as_its_contiguous_copy(name, view):
    img = VIEWS[view](_image(name))
    contiguous = img.copy()

    res = _apply(name, {"image": img}, return_torch=True)["image"]
    expected = _apply(name, {"image": contiguous}, return_torch=True)["image"]

    np.testing.assert_array_equal(res.numpy(), expected.numpy())


@pytest.mark.parametrize("view", list(VIEWS))
@pytest.mark.parametrize(
    "dtype, channels",
    [(np.uint8, 0), (np.uint8, 3), (np.uint16, 3), (np.float32, 3), (np.float64, 3)],
    ids=["uint8_hw", "uint8", "uint16", "float32", "float64"],
)
def test_array_with_negative_strides_goes_through_an_empty_stream(dtype, channels, view):
    img = VIEWS[view](_image(dtype=dtype, channels=channels))

    res = slc.Stream([])(img)["image"]
    expected = slc.Stream([])(img.copy())["image"]

    np.testing.assert_array_equal(res.numpy(), expected.numpy())


@pytest.mark.parametrize("view", ["reversed_columns", "reversed_rows"])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_masks_and_distance_maps_with_negative_strides_are_processed_as_contiguous_copies(name, view):
    mask, dmap = VIEWS[view](_mask()), VIEWS[view](_distance_map())

    res = _apply(name, {"image": _image(name), "mask": mask, "distance_map": dmap}, return_torch=True)
    expected = _apply(
        name, {"image": _image(name), "mask": mask.copy(), "distance_map": dmap.copy()}, return_torch=True
    )

    for key in ("mask", "distance_map"):
        np.testing.assert_array_equal(res[key].numpy(), expected[key].numpy())


# --- Read-only arrays ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("return_torch", [False, True], ids=["numpy", "torch"])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_read_only_arrays_are_processed_and_stay_unchanged(name, return_torch):
    originals = (_image(name), _mask(), _distance_map())
    inputs = tuple(_read_only(a) for a in originals)

    res = _apply(name, dict(zip(("image", "mask", "distance_map"), inputs)), return_torch=return_torch)
    expected = _apply(
        name,
        dict(zip(("image", "mask", "distance_map"), (a.copy() for a in originals))),
        return_torch=return_torch,
    )

    if return_torch:
        for key in expected:
            np.testing.assert_array_equal(res[key].numpy(), expected[key].numpy())
    else:
        for item, item_expected in zip(res.data, expected.data):
            np.testing.assert_array_equal(item, item_expected)
    for item, original in zip(inputs, originals):
        np.testing.assert_array_equal(item, original)


@pytest.mark.parametrize(
    "dtype, channels",
    [(np.uint8, 0), (np.uint16, 3), (np.float32, 3)],
    ids=["uint8_hw", "uint16", "float32"],
)
@pytest.mark.parametrize("name", ["cutout", "gridmask", "gridmask_rotated"])
def test_occlusion_of_read_only_images_of_other_types(name, dtype, channels):
    original = _image(dtype=dtype, channels=channels)
    img = _read_only(original)

    res = _apply(name, {"image": img}).data[0]
    expected = _apply(name, {"image": original.copy()}).data[0]

    assert res.dtype == dtype
    np.testing.assert_array_equal(res, expected)
    np.testing.assert_array_equal(img, original)


def test_cutout_after_crop_of_a_read_only_image():
    original = _image()
    img = _read_only(original)
    stream = slc.Stream([slt.Crop(8), slt.CutOut(4, p=1)])

    res = stream({"image": img}, return_torch=False).data[0]

    assert (res == 0).sum() == 4 * 4 * 3
    np.testing.assert_array_equal(img, original)


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.float32],
    ids=["uint8", "float32"],
)
@pytest.mark.parametrize(
    "make",
    [lambda: slc.Stream([]), lambda: slc.Stream([slt.Crop(8)]), lambda: slc.Stream([slt.Flip(p=0)])],
    ids=["empty_stream", "crop", "skipped_transform"],
)
def test_changing_the_tensors_in_place_does_not_change_read_only_inputs(make, dtype):
    originals = (_image(dtype=dtype), _mask(dtype=dtype), _distance_map())
    inputs = tuple(_read_only(a) for a in originals)

    res = make()(dict(zip(("image", "mask", "distance_map"), inputs)), normalize=False)
    for tensor in res.values():
        tensor.add_(1)

    for item, original in zip(inputs, originals):
        np.testing.assert_array_equal(item, original)


@pytest.mark.parametrize("view", [lambda a: a, lambda a: a[:, ::-1]], ids=["contiguous", "reversed_columns"])
@pytest.mark.parametrize("channels", [0, 3], ids=["hw", "hwc"])
@pytest.mark.parametrize("name", ["cutout", "gridmask", "gridmask_rotated"])
def test_occlusion_of_a_writeable_image_is_done_in_place(name, channels, view):
    img = view(_image(channels=channels))
    original = img.copy()

    res = _apply(name, {"image": img}).data[0]

    assert np.shares_memory(res, img)
    assert not np.array_equal(img, original)
    np.testing.assert_array_equal(res.reshape(img.shape), img)


# --- Floating point images ----------------------------------------------------------------------------------------

FLOAT_DTYPES = [np.float16, np.float32, np.float64]


@pytest.mark.parametrize("channels", [0, 1, 3])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_salt_and_pepper_of_a_float_image_uses_the_0_1_range(dtype, channels):
    shape = (SIZE, SIZE) if channels == 0 else (SIZE, SIZE, channels)
    img = np.full(shape, 0.5, dtype=dtype)
    trf = slt.SaltAndPepper(p=1, gain_range=(0.5, 0.5), salt_p=(0.5, 0.5))

    # The positions of salt and pepper do not depend on the type of the image
    random.seed(3)
    reference = trf({"image": np.full(shape, 128, np.uint8)}).data[0]
    random.seed(3)
    res = trf({"image": img}).data[0]

    expected = np.full(reference.shape, 0.5, dtype=dtype)
    expected[reference == 255] = 1
    expected[reference == 0] = 0
    assert (reference == 255).any() and (reference == 0).any()
    assert res.dtype == dtype
    np.testing.assert_array_equal(res, expected)
    np.testing.assert_array_equal(img, np.full(shape, 0.5, dtype=dtype))


def test_salt_and_pepper_of_a_uint16_image_uses_the_whole_range():
    random.seed(3)
    img = np.full((SIZE, SIZE, 1), 1000, np.uint16)
    res = slt.SaltAndPepper(p=1, gain_range=(0.5, 0.5), salt_p=(0.5, 0.5))({"image": img}).data[0]

    assert res.dtype == np.uint16
    assert set(np.unique(res)) == {0, 1000, 65535}


@pytest.mark.parametrize("channels", [0, 1, 3])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("name", list(WARPS) + ["rotate_90"])
def test_matrix_transform_of_a_float_image_keeps_its_dtype(name, dtype, channels):
    img = _image(dtype=dtype, channels=channels)

    res = _apply(name, {"image": img}).data[0]
    expected = _apply(name, {"image": img.astype(np.float32)}).data[0]

    assert res.dtype == dtype
    assert res.shape == expected.shape
    # OpenCV interpolates float32 and float64 with different precision, and bicubic ones differently at the borders
    if (name, dtype) != ("rotate_bicubic", np.float64):
        np.testing.assert_allclose(res.astype(np.float32), expected, rtol=0, atol=3e-2)


# --- Boolean masks ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(SIZE, SIZE), (SIZE, SIZE, 3)], ids=["hw", "hwc"])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_bool_mask_stays_bool_and_is_transformed_with_nearest_neighbours(name, shape):
    mask = _mask(shape, n_labels=2)

    res = _apply(name, {"image": _image(name), "mask": mask.astype(bool)}).data[1]
    expected = _apply(name, {"image": _image(name), "mask": mask}).data[1]

    assert res.dtype == bool
    np.testing.assert_array_equal(res, expected.astype(bool))


def test_bool_mask_is_converted_to_torch_after_a_rotation():
    mask = _mask(n_labels=2)

    res = _apply("rotate", {"mask": mask.astype(bool)}, return_torch=True)["mask"]
    expected = _apply("rotate", {"mask": mask}, return_torch=True)["mask"]

    np.testing.assert_array_equal(res.numpy(), expected.numpy())


# --- Unsupported types --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [bool, np.int8, np.int16, np.int32, np.int64, np.uint32, np.uint64])
def test_salt_and_pepper_rejects_images_of_unsupported_types(dtype):
    img = np.zeros((SIZE, SIZE, 1), dtype)

    with pytest.raises(TypeError, match=rf"\b{np.dtype(dtype).name}\b"):
        slt.SaltAndPepper(p=1)({"image": img})


@pytest.mark.parametrize("shape", [(SIZE, SIZE), (SIZE, SIZE, 3)], ids=["hw", "hwc"])
@pytest.mark.parametrize("name", list(WARPS))
def test_matrix_transform_rejects_uint32_masks(name, shape):
    with pytest.raises(TypeError, match=r"\buint32\b"):
        _apply(name, {"mask": _mask(shape, np.uint32)})


@pytest.mark.parametrize("name", list(SPATIAL) + list(EXACT))
def test_uint32_mask_values_are_exact_in_other_transforms(name):
    labels = np.array([0, 7, 2**31 + 5, 2**32 - 1], dtype=np.uint32)
    indices = _mask(dtype=np.uint8)

    res = _apply(name, {"image": _image(name), "mask": labels[indices]}).data[1]
    expected = _apply(name, {"image": _image(name), "mask": indices}).data[1]

    assert res.dtype == np.uint32
    np.testing.assert_array_equal(res, labels[expected])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [2, 5, 7])
def test_jpeg_compression_rejects_unsupported_numbers_of_channels(channels, dtype):
    with pytest.raises(ValueError, match="channels"):
        _apply("jpeg", {"image": _image(dtype=dtype, channels=channels)})


@pytest.mark.parametrize("channels", [0, 1, 3, 4])
def test_jpeg_compression_accepts_supported_numbers_of_channels(channels):
    res = _apply("jpeg", {"image": _image(channels=channels)}).data[0]
    assert res.shape == (SIZE, SIZE, max(channels, 1))


# --- Shapes of masks ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_mask_keeps_its_channel_axis(name, channels):
    mask = _mask((SIZE, SIZE, channels))

    res = _apply(name, {"image": _image(name), "mask": mask}).data[1]
    per_channel = [_apply(name, {"image": _image(name), "mask": mask[:, :, c].copy()}).data[1] for c in range(channels)]

    expected = np.stack(per_channel, axis=-1)
    assert res.shape == expected.shape
    assert res.dtype == expected.dtype
    # OpenCV warps more than 4 channels differently from a single one, which is outside of the scope of this test
    if channels <= 4:
        np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_mask_without_channel_axis_does_not_get_one(name):
    assert _apply(name, {"image": _image(name), "mask": _mask()}).data[1].ndim == 2


# --- int64 masks --------------------------------------------------------------------------------------------------

INT64_SHAPES = {"hw": (SIZE, SIZE), "hwc": (SIZE, SIZE, 3)}


@pytest.mark.parametrize("shape", list(INT64_SHAPES.values()), ids=list(INT64_SHAPES))
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_int64_mask_stays_int64_with_exact_values(name, shape):
    labels = np.array([-(2**31), -1, 100_000, 2**31 - 1], dtype=np.int64)
    mask = labels[_mask(shape)]

    res = _apply(name, {"image": _image(name), "mask": mask}).data[1]
    expected = _apply(name, {"image": _image(name), "mask": mask.astype(np.int32)}).data[1]

    np.testing.assert_array_equal(res, expected.astype(np.int64), strict=True)


# Values, which do not fit in int32 or even float64. Zero is the value of the padding.
LARGE_LABELS = np.array([0, 2**31, -(2**31) - 1, 2**40 + 3, 2**62 + 1], dtype=np.int64)


def _large_int64_mask(shape):
    """A mask with large values, and the mask of their indices in ``LARGE_LABELS``."""
    indices = _mask(shape, np.uint8) + 1
    return LARGE_LABELS[indices], indices


@pytest.mark.parametrize("shape", list(INT64_SHAPES.values()), ids=list(INT64_SHAPES))
@pytest.mark.parametrize("name", list(EXACT))
def test_large_int64_values_are_kept_by_transforms_which_do_not_interpolate(name, shape):
    mask, indices = _large_int64_mask(shape)

    res = _apply(name, {"image": _image(name), "mask": mask}).data[1]
    expected = _apply(name, {"image": _image(name), "mask": indices}).data[1]

    np.testing.assert_array_equal(res, LARGE_LABELS[expected], strict=True)


@pytest.mark.parametrize("shape", list(INT64_SHAPES.values()), ids=list(INT64_SHAPES))
@pytest.mark.parametrize("name", list(WARPS) + list(SPATIAL))
def test_large_int64_values_are_kept_or_rejected_but_never_corrupted(name, shape):
    mask, indices = _large_int64_mask(shape)
    expected = _apply(name, {"image": _image(name), "mask": indices}).data[1]

    try:
        res = _apply(name, {"image": _image(name), "mask": mask}).data[1]
    except ValueError as e:
        assert "int64" in str(e) or "int32" in str(e)
        return

    np.testing.assert_array_equal(res, LARGE_LABELS[expected], strict=True)

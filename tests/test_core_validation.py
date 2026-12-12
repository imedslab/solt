"""Validation of the inputs of the data container and clear error messages of the core classes."""

import numpy as np
import pytest
import torch

import solt
import solt.core as slc
import solt.transforms as slt
from solt.core import BoundingBoxes, Keypoints
from solt.utils import validate_numeric_range_parameter, validate_parameter

SUPPORTED = (np.uint8, np.uint16)
UNSUPPORTED = (bool, np.int8, np.int16, np.float16, np.float32, np.float64, np.int32, np.int64, np.uint32, np.uint64, object)


def _img(dtype=np.uint8, shape=(6, 7, 3)):
    return np.zeros(shape, dtype=dtype)


def _check(exc_info, *parts):
    msg = str(exc_info.value)
    assert msg, "the message is empty"
    for part in parts:
        assert part in msg, f"{part!r} not in {msg!r}"


@pytest.mark.parametrize("dtype", SUPPORTED)
def test_supported_image_dtypes(dtype):
    assert slc.DataContainer((_img(dtype),), "I").data[0].dtype == dtype


@pytest.mark.parametrize("dtype", UNSUPPORTED)
def test_unsupported_image_dtype_container(dtype):
    with pytest.raises(TypeError) as e:
        slc.DataContainer((_img(dtype),), "I")
    _check(e, np.dtype(dtype).name, "uint8", "uint16")


@pytest.mark.parametrize("dtype", UNSUPPORTED)
@pytest.mark.parametrize(
    "wrap",
    [
        lambda x: {"image": x},
        lambda x: {"images": (x,)},
        lambda x: x,
        lambda x: slc.DataContainer((x,), "I"),
        lambda x: slc.DataContainer.from_dict({"image": x}),
    ],
    ids=["dict", "dict-images", "array", "container", "from_dict"],
)
def test_unsupported_image_dtype_entry_paths(dtype, wrap):
    img = _img(dtype)
    for trf in (slt.Flip(p=1), solt.Stream([slt.Flip(p=1)]), solt.SelectiveStream([slt.Flip(p=1)], n=1)):
        with pytest.raises(TypeError) as e:
            trf(wrap(img))
        _check(e, np.dtype(dtype).name)


@pytest.mark.parametrize("dtype", UNSUPPORTED)
def test_other_items_keep_any_dtype(dtype):
    # Only the images and the masks are restricted in the dtype (the latter is checked in the tests below)
    slc.DataContainer((_img(), np.zeros(3, dtype=dtype)), "IL")


@pytest.mark.parametrize("key", ["image", "mask", "distance_map"])
def test_non_array_items(key):
    with pytest.raises(TypeError) as e:
        slc.DataContainer.from_dict({"image": _img(), key: [[1, 2], [3, 4]]} if key != "image" else {key: [[1]]})
    _check(e, key, "list")


def test_non_array_in_plural_keys():
    with pytest.raises(TypeError) as e:
        slc.DataContainer.from_dict({"image": _img(), "masks": (_img(shape=(6, 7)), "abc")})
    _check(e, "mask", "str")


def test_from_dict_not_a_dict():
    with pytest.raises(TypeError) as e:
        slc.DataContainer.from_dict([_img()])
    _check(e, "dict", "list")


def test_unknown_dict_key():
    with pytest.raises(ValueError) as e:
        slt.Flip(p=1)({"imag": _img()})
    _check(e, "imag", "image", "mask", "keypoints")
    with pytest.raises(ValueError) as e:
        slc.DataContainer.from_dict({"image": _img(), "extra": 1, "labl": 1})
    _check(e, "extra", "labl")


def test_empty_dict():
    with pytest.raises(ValueError) as e:
        slc.DataContainer.from_dict({})
    _check(e, "image")


def test_mask_without_image_is_supported():
    assert slc.DataContainer.from_dict({"mask": np.zeros((4, 5), np.uint8)}).data_format == "M"


@pytest.mark.parametrize("shape", [(5,), (5, 6, 3, 2)])
def test_mask_wrong_ndim(shape):
    with pytest.raises(ValueError) as e:
        slc.DataContainer((np.zeros(shape, np.uint8),), "M")
    _check(e, "mask", str(len(shape)))


@pytest.mark.parametrize("shape", [(5,), (5, 6, 3, 2)])
def test_image_wrong_ndim(shape):
    with pytest.raises(ValueError) as e:
        slc.DataContainer((np.zeros(shape, np.uint8),), "I")
    _check(e, "image", str(len(shape)))


def test_bad_format_character():
    with pytest.raises(TypeError) as e:
        slc.DataContainer((_img(),), "X")
    _check(e, "X", "I")


def test_format_not_a_string():
    with pytest.raises(TypeError) as e:
        slc.DataContainer((_img(),), 5)
    _check(e, "fmt", "int")


def test_length_mismatch():
    with pytest.raises(ValueError) as e:
        slc.DataContainer((_img(),), "IM")
    _check(e, "1", "2")


def test_data_not_tuple():
    with pytest.raises(TypeError) as e:
        slc.DataContainer([_img(), _img()], "II")
    _check(e, "data", "list")
    with pytest.raises(TypeError) as e:
        slc.DataContainer([_img()], "I")
    _check(e, "data", "list")


def test_transform_settings_errors():
    with pytest.raises(TypeError) as e:
        slc.DataContainer((_img(),), "I", transform_settings=[1])
    _check(e, "transform_settings", "list")
    with pytest.raises(ValueError) as e:
        slc.DataContainer((_img(),), "I", transform_settings={3: {}})
    _check(e, "transform_settings", "3")
    with pytest.raises(TypeError) as e:
        slc.DataContainer((_img(),), "I", transform_settings={0: 5})
    _check(e, "transform_settings", "int")
    with pytest.raises(TypeError) as e:
        slc.DataContainer((np.zeros(3), _img()), "LI", transform_settings={0: {"padding": "z"}})
    _check(e, "padding", "L")


def test_keypoints_eq_other_types():
    kp = Keypoints(np.zeros((2, 2)), 5, 5)
    assert not (kp == None)  # noqa: E711
    assert kp != "a"
    assert kp == Keypoints(np.zeros((2, 2)), 5, 5)


def test_keypoints_setitem_type():
    kp = Keypoints(np.zeros((2, 2)), 5, 5)
    with pytest.raises(TypeError) as e:
        kp[0] = [1, 2]
    _check(e, "list", "ndarray")


def test_utils_messages():
    with pytest.raises(ValueError) as e:
        validate_parameter(("a", "b", "c"), {"a"}, "a")
    _check(e, "'c'")
    with pytest.raises(TypeError) as e:
        validate_parameter((1, "strict"), {"a"}, "a")
    _check(e, "str", "1")
    with pytest.raises(ValueError) as e:
        validate_parameter(("q", "strict"), {"a"}, "a")
    _check(e, "'q'", "'a'")
    with pytest.raises(ValueError) as e:
        validate_parameter(("a", "bad"), {"a"}, "a")
    _check(e, "'bad'", "inherit", "strict")
    with pytest.raises(TypeError) as e:
        validate_parameter(5, {"a"}, "a")
    _check(e, "int", "5")
    with pytest.raises(TypeError) as e:
        validate_numeric_range_parameter((1, 2), 5)
    _check(e, "default")
    with pytest.raises(TypeError) as e:
        validate_numeric_range_parameter(5, (1, 2))
    _check(e, "int")
    with pytest.raises(ValueError) as e:
        validate_numeric_range_parameter((1, 2, 3), (1, 2))
    _check(e, "(1, 2, 3)")
    with pytest.raises(ValueError) as e:
        validate_numeric_range_parameter((3, 2), (1, 2))
    _check(e, "(3, 2)")
    with pytest.raises(ValueError) as e:
        validate_numeric_range_parameter((0, 2), (1, 2), min_val=1)
    _check(e, "(0, 2)", "1")
    with pytest.raises(ValueError) as e:
        validate_numeric_range_parameter((0, 2), (1, 2), max_val=1)
    _check(e, "(0, 2)", "1")


def test_validator_decorator_messages():
    from solt.utils import img_shape_checker

    @img_shape_checker
    def f(self):
        return np.zeros(5)

    with pytest.raises(ValueError) as e:
        f(None)
    _check(e, "shape", "(5,)")


def test_unknown_data_type_message():
    with pytest.raises(TypeError) as e:
        slt.Flip(p=1)([1, 2])
    _check(e, "list")


def test_bounding_boxes_messages():
    with pytest.raises(ValueError) as e:
        BoundingBoxes(np.zeros((1, 4)), 0, 5)
    _check(e, "height", "0")
    with pytest.raises(ValueError) as e:
        BoundingBoxes(np.zeros((3, 3)), 5, 5)
    _check(e, "(3, 3)")
    with pytest.raises(ValueError) as e:
        BoundingBoxes(np.array([[3.0, 3, 1, 1]]), 5, 5)
    _check(e, "x_max")
    with pytest.raises(ValueError) as e:
        BoundingBoxes(np.zeros((1, 4)), 5, 5, labels=np.zeros(3))
    _check(e, "labels", "3", "1")
    with pytest.raises(ValueError) as e:
        BoundingBoxes(np.zeros((1, 4)), 5, 5, unclipped=np.zeros((2, 4)))
    _check(e, "unclipped", "(2, 4)")


@pytest.mark.parametrize("with_image", [False, True])
def test_keypoints_without_frame_raise_clear_error(with_image):
    kp = Keypoints(np.zeros((2, 2)))
    items, fmt = ((_img(), kp), "IP") if with_image else ((kp,), "P")
    with pytest.raises(ValueError) as e:
        slc.DataContainer(items, fmt)
    _check(e, "DataContainer: keypoints must have a coordinate frame", "height=None", "width=None", "Keypoints")


def test_keypoints_with_frame_and_no_image_work_through_transforms_and_to_torch():
    pts = np.array([[1.0, 2.0], [3.0, 1.0]])
    dc = slc.DataContainer((Keypoints(pts.copy(), 6, 8),), "P")
    res = slt.Flip(axis=1, p=1)(dc)
    assert np.allclose(res.data[0].data, [[6.0, 2.0], [4.0, 1.0]])
    t = solt.Stream([slt.Pad((2, 2))])(dc, return_torch=True, as_dict=False)
    assert t.shape == (2, 2)


@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 1), (6, 7, 3)])
def test_image_with_one_or_three_channels_is_accepted(shape):
    assert slc.DataContainer((_img(shape=shape),), "I").data[0].shape == shape


@pytest.mark.parametrize("channels", [0, 2, 4, 5, 8])
@pytest.mark.parametrize("entry", ["init", "from_dict_image", "from_dict_images"])
def test_image_with_other_numbers_of_channels_is_rejected(channels, entry):
    img = _img(shape=(6, 7, channels))
    with pytest.raises(ValueError) as e:
        if entry == "init":
            slc.DataContainer((img,), "I")
        elif entry == "from_dict_image":
            slc.DataContainer.from_dict({"image": img})
        else:
            slc.DataContainer.from_dict({"images": (_img(), img)})
    _check(e, "DataContainer: image must have 1 or 3 channels", f"got {channels}", str(img.shape))


@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 1)])
def test_distance_map_with_one_channel_is_accepted(shape):
    assert slc.DataContainer((np.zeros(shape, np.float32),), "D").data[0].shape == shape


@pytest.mark.parametrize("channels", [0, 2, 3, 5])
@pytest.mark.parametrize("entry", ["init", "from_dict"])
def test_distance_map_with_many_channels_is_rejected(channels, entry):
    dmap = np.zeros((6, 7, channels), np.float32)
    with pytest.raises(ValueError) as e:
        if entry == "init":
            slc.DataContainer((dmap,), "D")
        else:
            slc.DataContainer.from_dict({"distance_map": dmap})
    _check(e, "DataContainer: distance_map must have 1 channel", f"got {channels}", str(dmap.shape), "'D' item")


MASK_REJECTED_DTYPES = (bool, np.int8, np.int16, np.int32, np.int64, np.uint32, np.uint64, np.float16, np.float32, np.float64)


@pytest.mark.parametrize("dtype", SUPPORTED)
@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 1)])
def test_single_channel_uint8_and_uint16_masks_are_accepted(dtype, shape):
    mask = np.zeros(shape, dtype)
    assert slc.DataContainer((mask,), "M").data[0].shape == shape
    assert slc.DataContainer.from_dict({"image": _img(), "mask": mask}).data[1].dtype == dtype
    assert slc.DataContainer.from_dict({"image": _img(), "masks": (mask, mask)}).data[2].dtype == dtype


def _mask_wrappers(mask):
    return [
        lambda: slc.DataContainer((mask,), "M"),
        lambda: slc.DataContainer((_img(), mask), "IM"),
        lambda: slc.DataContainer.from_dict({"image": _img(), "mask": mask}),
        lambda: slc.DataContainer.from_dict({"image": _img(), "masks": (mask,)}),
        lambda: slc.DataContainer.from_dict({"image": _img(), "masks": (np.zeros((6, 7), np.uint8), mask)}),
    ]


@pytest.mark.parametrize("channels", [2, 3, 4, 5, 9])
@pytest.mark.parametrize("dtype", SUPPORTED)
def test_mask_with_not_one_channel_is_rejected(channels, dtype):
    mask = np.zeros((6, 7, channels), dtype)
    for make in _mask_wrappers(mask):
        with pytest.raises(ValueError) as e:
            make()
        _check(e, "DataContainer: mask must have 1 channel", "mask", f"got {channels}", str(mask.shape), "separate", "'M'")


@pytest.mark.parametrize("dtype", MASK_REJECTED_DTYPES)
@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 1)])
def test_mask_with_an_unsupported_dtype_is_rejected(dtype, shape):
    mask = np.zeros(shape, dtype)
    for make in _mask_wrappers(mask):
        with pytest.raises(TypeError) as e:
            make()
        _check(e, "DataContainer: mask", np.dtype(dtype).name, "uint8", "uint16")


@pytest.mark.parametrize("dtype", MASK_REJECTED_DTYPES)
def test_mask_with_an_unsupported_dtype_is_rejected_by_transforms(dtype):
    mask = np.zeros((6, 7), dtype)
    for trf in (slt.Flip(p=1), solt.Stream([slt.Flip(p=1)])):
        with pytest.raises(TypeError) as e:
            trf({"image": _img(), "mask": mask})
        _check(e, np.dtype(dtype).name, "uint8", "uint16")


@pytest.mark.parametrize("dtype", SUPPORTED)
@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 1)])
def test_mask_to_torch_gives_a_float32_tensor_with_one_channel(dtype, shape):
    mask = np.arange(42).reshape(6, 7).astype(dtype).reshape(shape)
    res = slc.DataContainer((mask,), "M").to_torch(as_dict=True)["mask"]
    assert res.dtype == torch.float32
    assert tuple(res.shape) == (1, 6, 7)
    assert np.array_equal(res.numpy()[0], mask.reshape(6, 7))


# --- Minimum size of the frame -------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (1, 5, 3), (5, 1, 3), (0, 5), (5, 0)])
@pytest.mark.parametrize("fmt, make", [("I", lambda s: np.zeros(s, np.uint8)), ("M", lambda s: np.zeros(s[:2] + (1,) * (len(s) - 2), np.uint8))])
def test_items_with_a_side_below_two_pixels_are_rejected(shape, fmt, make):
    with pytest.raises(ValueError, match="at least 2 pixels") as info:
        slc.DataContainer((make(shape),), fmt)

    assert f"{shape[0]}x{shape[1]}" in str(info.value)


def test_distance_map_with_a_side_of_one_pixel_is_rejected():
    with pytest.raises(ValueError, match="at least 2 pixels"):
        slc.DataContainer((np.zeros((1, 5), np.float32),), "D")


@pytest.mark.parametrize("h, w", [(1, 5), (5, 1), (1, 1)])
def test_keypoints_with_a_frame_of_one_pixel_are_rejected(h, w):
    with pytest.raises(ValueError, match="at least 2 pixels"):
        slc.DataContainer((slc.Keypoints(np.zeros((1, 2)), h, w),), "P")


def test_images_of_two_pixels_are_accepted():
    slc.DataContainer((np.zeros((2, 2), np.uint8),), "I")
    slc.DataContainer((np.zeros((2, 2, 3), np.uint8),), "I")


def test_to_torch_rejects_the_output_of_a_transform_which_gives_a_side_of_one_pixel():
    trf = slt.Crop(crop_to=2)
    trf.crop_to = (1, 1)  # the constructor rejects sides below 2 pixels

    with pytest.raises(ValueError, match="at least 2 pixels"):
        trf({"image": np.zeros((5, 5, 3), np.uint8)})


@pytest.mark.parametrize("shape", [(8, 8), (8, 8, 3)], ids=["hw", "hwc"])
@pytest.mark.parametrize(
    "trf",
    [
        slt.Rotate(angle_range=(30, 30), p=1),
        slt.Shear(range_x=(0.1, 0.1), p=1),
        slt.Scale(range_x=(1.2, 1.2), p=1),
        slt.Translate(range_x=(2, 2), p=1),
        slt.Projection(v_range=(0.002, 0.002), p=1),
        slt.Rotate90(k=1, p=1),
    ],
    ids=lambda trf: type(trf).__name__,
)
def test_matrix_transforms_reject_uint32_masks(trf, shape):
    with pytest.raises(TypeError, match=r"\buint32\b"):
        trf({"mask": np.zeros(shape, np.uint32)})

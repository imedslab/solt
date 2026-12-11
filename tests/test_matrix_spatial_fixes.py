"""Overflow of the keypoints, validation of the sizes, degenerate frames, centring, negative ranges, ``ignore_state``."""

import random
import warnings

import numpy as np
import pytest

import solt
import solt.core as slc
import solt.transforms as slt


def _apply(trf, data):
    return trf(data, return_torch=False)


# ----------------------------------------------------------------------------------------------------------------------
# 1. Integer keypoints of any type do not overflow
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64])
@pytest.mark.parametrize("name", ["flip", "pad", "crop"])
def test_integer_keypoints_of_any_type_do_not_overflow(dtype, name):
    info = np.iinfo(dtype)
    side = min(int(info.max) - 1, 60000)
    half = min(int(info.max), 2**40) // 2 + 1
    # Values, for which the arithmetic leaves the range of the type
    x = half if name == "pad" else (int(info.min) // 2 if info.min < 0 else 3)
    pts = slc.Keypoints(np.array([[x, 5]], dtype=dtype), 100, side)
    original = pts.data.copy()
    if name == "flip":
        trf, expected = slt.Flip(p=1, axis=1), [side - 1 - x, 5]
    elif name == "pad":
        trf, expected = slt.Pad(pad_to=(3 * side, 100)), [x + side, 5]
    else:
        trf, expected = slt.Crop(crop_to=(2, 2), crop_mode="rb"), [x - (side - 2), 5 - 98]
    res = _apply(trf, slc.DataContainer((pts,), "P"))[0][0]
    assert [int(v) for v in res.data[0]] == expected
    assert res.data.dtype.kind in "if"
    np.testing.assert_array_equal(pts.data, original)
    assert pts.data.dtype == dtype


def test_int16_keypoints_example_of_the_audit():
    pts = slc.Keypoints(np.array([[30000, 5]], np.int16), 100, 31000)
    res = _apply(slt.Pad(pad_to=(40000, 100)), slc.DataContainer((pts,), "P"))[0][0]
    assert res.data[0, 0] == 30000 + 4500


def test_int8_keypoints_are_padded():
    pts = slc.Keypoints(np.array([[100, 5]], np.int8), 10, 120)
    res = _apply(slt.Pad(pad_to=(400, 10)), slc.DataContainer((pts,), "P"))[0][0]
    assert res.data[0, 0] == 100 + 140


# ----------------------------------------------------------------------------------------------------------------------
# 2. The sizes are validated at construction
# ----------------------------------------------------------------------------------------------------------------------

SIZE_ARGUMENTS = [
    (slt.Resize, "resize_to"),
    (slt.Pad, "pad_to"),
    (slt.Crop, "crop_to"),
    (slt.RandomResizedCrop, "resize_to"),
]
SIZE_IDS = [f"{cls.__name__}" for cls, _ in SIZE_ARGUMENTS]

INVALID_SIZES = [
    (0, ValueError, "0"),
    (1, ValueError, "1"),
    (-1, ValueError, "-1"),
    ((0, 0), ValueError, "(0, 0)"),
    ((-1, 3), ValueError, "(-1, 3)"),
    ((3, 1), ValueError, "(3, 1)"),
    ((1,), ValueError, "(1,)"),
    ((1, 2, 3), ValueError, "(1, 2, 3)"),
    ((), ValueError, "()"),
    ((5.5, 2), TypeError, "5.5"),
    (("a", 2), TypeError, "'a'"),
    (4.0, TypeError, "4.0"),
    ("ab", TypeError, "'ab'"),
    (True, TypeError, "True"),
    ((True, 4), TypeError, "True"),
    (np.bool_(True), TypeError, "True"),
    (np.int64(-5), ValueError, "-5"),
    (np.float32(4), TypeError, "4.0"),
]


@pytest.mark.parametrize("cls, name", SIZE_ARGUMENTS, ids=SIZE_IDS)
@pytest.mark.parametrize("value, exception, shown", INVALID_SIZES)
def test_invalid_sizes_raise_at_construction(cls, name, value, exception, shown):
    with pytest.raises(exception) as info:
        cls(**{name: value})
    message = str(info.value)
    assert cls.__name__ in message and name in message and shown in message
    assert message.startswith(f"{cls.__name__}: {name} must be")


@pytest.mark.parametrize("cls, name", SIZE_ARGUMENTS, ids=SIZE_IDS)
@pytest.mark.parametrize("value", [2, (2, 2), [3, 4], np.int64(5), (np.int32(2), np.uint8(7))])
def test_valid_sizes_are_accepted_and_normalised(cls, name, value):
    trf = cls(**{name: value})
    stored = getattr(trf, name)
    if cls is slt.Resize and not isinstance(value, (tuple, list)):
        # An int is kept as is: with keep_ar it is the size of one side
        assert type(stored) is int and stored == int(value)
        return
    assert isinstance(stored, tuple) and len(stored) == 2
    assert all(type(v) is int for v in stored)


@pytest.mark.parametrize("cls, name", SIZE_ARGUMENTS[:3], ids=SIZE_IDS[:3])
def test_none_size_is_still_accepted(cls, name):
    assert getattr(cls(**{name: None}), name) is None


def test_huge_size_is_not_limited_at_construction():
    assert slt.Resize(10**10).resize_to == 10**10


def test_crop_larger_than_the_image_still_raises_at_call_time():
    img = np.zeros((6, 6, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="crop_to"):
        _apply(slt.Crop(crop_to=(7, 3)), slc.DataContainer((img,), "I"))


# ----------------------------------------------------------------------------------------------------------------------
# 4. Pad followed by the centre Crop restores the data for every pair of sizes
# ----------------------------------------------------------------------------------------------------------------------

SIDE_PAIRS = [(small, big) for small in range(2, 12) for big in range(small, small + 9)]


@pytest.mark.parametrize("small, big", SIDE_PAIRS)
def test_pad_and_centre_crop_restore_the_data(small, big):
    other_small, other_big = 3 + small % 2, 4 + (big % 3)  # The other side has a different parity as well
    for (w, h, new_w, new_h) in [(small, other_small, big, other_big), (other_small, small, other_big, big)]:
        rng = np.random.default_rng(w * 100 + h)
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        mask = rng.integers(0, 3, (h, w), dtype=np.uint8)
        pts = slc.Keypoints(np.array([[0, 0], [w - 1, h - 1], [w // 2, h // 3]], dtype=float), h, w)
        boxes = slc.BoundingBoxes([[0, 0, w, h], [0, 1, 1, 2]], h, w)
        data = {"image": img, "mask": mask, "keypoints": pts, "bboxes": boxes}
        stream = slc.Stream([slt.Pad(pad_to=(new_w, new_h)), slt.Crop(crop_to=(w, h), crop_mode="c")])
        res = dict(zip(["image", "mask", "keypoints", "bboxes"], stream(data, return_torch=False).data))
        np.testing.assert_array_equal(res["image"], img)
        np.testing.assert_array_equal(res["mask"], mask)
        np.testing.assert_array_equal(res["keypoints"].data, pts.data)
        assert (res["keypoints"].height, res["keypoints"].width) == (h, w)
        np.testing.assert_array_equal(res["bboxes"].data, boxes.data)


def test_centre_crop_offset_is_half_of_the_difference():
    img = np.arange(8 * 8, dtype=np.uint8).reshape(8, 8, 1)
    res = _apply(slt.Crop(crop_to=(5, 3)), slc.DataContainer((img,), "I"))[0][0]
    np.testing.assert_array_equal(res, img[2:5, 1:6])


# ----------------------------------------------------------------------------------------------------------------------
# 5. Negative scalar ranges
# ----------------------------------------------------------------------------------------------------------------------

NEGATIVE_SCALARS = [
    (slt.Rotate, "angle_range", -30),
    (slt.Rotate, "angle_range", -0.5),
    (slt.Rotate, "angle_range", np.int64(-30)),
    (slt.Shear, "range_x", -0.2),
    (slt.Shear, "range_y", -1),
    (slt.Translate, "range_x", -3),
    (slt.Translate, "range_y", -0.5),
    (slt.Scale, "range_x", -0.5),
    (slt.Scale, "range_y", -2),
]


@pytest.mark.parametrize("cls, name, value", NEGATIVE_SCALARS)
def test_negative_scalar_range_is_rejected_and_the_tuple_is_suggested(cls, name, value):
    with pytest.raises(ValueError) as info:
        cls(**{name: value})
    message = str(info.value)
    assert message.startswith(f"{cls.__name__}: {name} must")
    assert str(float(value) if isinstance(value, float) else int(value)) in message
    assert "(min, max)" in message


@pytest.mark.parametrize("cls, name", [(c, n) for c, n, _ in NEGATIVE_SCALARS[:1] + NEGATIVE_SCALARS[3:4]])
def test_negative_tuple_range_is_still_accepted(cls, name):
    assert getattr(cls(**{name: (-30, -10)}), name) == (-30, -10)


@pytest.mark.parametrize(
    "cls, name, value, expected",
    [
        (slt.Rotate, "angle_range", 30, (-30, 30)),
        (slt.Rotate, "angle_range", 0, (0, 0)),
        (slt.Shear, "range_x", 0.2, (-0.2, 0.2)),
        (slt.Translate, "range_y", 3, (-3, 3)),
        (slt.Scale, "range_x", 1.5, (1, 1.5)),
        (slt.Scale, "range_x", 0.5, (0.5, 1)),
    ],
)
def test_non_negative_scalar_ranges_are_symmetric_or_around_one(cls, name, value, expected):
    assert getattr(cls(**{name: value}), name) == expected


# ----------------------------------------------------------------------------------------------------------------------
# 3. Degenerate frames
# ----------------------------------------------------------------------------------------------------------------------


def _image_container(size=40, keypoints=False):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    if keypoints:
        return slc.DataContainer((img, slc.Keypoints(np.array([[3.0, 4.0]]), size, size)), "IP")
    return slc.DataContainer((img,), "I")


@pytest.mark.parametrize("keypoints, ignore_fast_mode", [(True, False), (False, True), (True, True)])
def test_frame_below_two_pixels_raises_with_the_transform_and_the_frame(keypoints, ignore_fast_mode):
    trf = slt.Scale(range_x=(0.01, 0.01), p=1, ignore_fast_mode=ignore_fast_mode)
    with pytest.raises(ValueError) as info:
        _apply(trf, _image_container(keypoints=keypoints))
    message = str(info.value)
    assert message.startswith("Scale:")
    assert "(width, height) = (0, 0)" in message
    assert "at least 2 pixels" in message
    assert "0.01" in message and "40" in message


def test_frame_of_exactly_two_pixels_is_fine():
    res = _apply(slt.Scale(range_x=(0.05, 0.05), p=1, ignore_fast_mode=True), _image_container())
    assert res[0][0].shape[:2] == (2, 2)


def test_fast_mode_scale_to_a_tiny_content_is_not_a_degenerate_frame():
    res = _apply(slt.Scale(range_x=(0.01, 0.01), p=1), _image_container())
    assert res[0][0].shape[:2] == (40, 40)


@pytest.mark.parametrize("ignore_fast_mode", [False, True])
@pytest.mark.parametrize("v", [0.02, 0.03])
def test_projection_with_points_beyond_the_horizon_raises(v, ignore_fast_mode):
    trf = slt.Projection(v_range=(v, v), p=1, ignore_fast_mode=ignore_fast_mode)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError) as info:
        _apply(trf, slc.DataContainer((img,), "I"))
    message = str(info.value)
    assert message.startswith("Projection:") and "horizon" in message and str(v) in message


def test_projection_in_front_of_the_horizon_is_fine():
    trf = slt.Projection(v_range=(0.002, 0.002), p=1, ignore_fast_mode=True)
    res = _apply(trf, slc.DataContainer((np.zeros((100, 100, 3), dtype=np.uint8),), "I"))
    assert res[0][0].shape[0] > 100


def test_frame_over_the_limit_of_pixels_raises():
    trf = slt.Scale(range_x=(300, 300), p=1, ignore_fast_mode=True)
    with pytest.raises(ValueError, match="megapixels") as info:
        _apply(trf, _image_container())
    assert "Scale" in str(info.value) and "12000" in str(info.value)


def test_frame_just_below_the_limit_is_allowed_by_the_static_method():
    side = int(np.sqrt(slc.MatrixTransform.max_frame_pixels))
    h, w = slc.MatrixTransform.recompute_coordinate_frame(np.diag([float(side), float(side), 1.0]), 1, 1)
    assert (h, w) == (side, side)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_frame_raises_with_the_transform(bad):
    trf = slt.Rotate(angle_range=(10, 10), p=1, ignore_fast_mode=True)
    trf.sample_transform(_image_container())
    trf.state_dict["transform_matrix"][0, 0] = bad
    with pytest.raises(ValueError) as info:
        trf.correct_transform()
    assert str(info.value).startswith("Rotate:") and "finite" in str(info.value)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_matrix_raises_in_the_fast_mode(bad):
    trf = slt.Rotate(angle_range=(10, 10), p=1)
    trf.sample_transform(_image_container())
    trf.state_dict["transform_matrix"][0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        trf.correct_transform()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_recompute_coordinate_frame_rejects_non_finite_frames(bad):
    with pytest.raises(ValueError, match="finite"):
        slc.MatrixTransform.recompute_coordinate_frame(np.diag([bad, 1.0, 1.0]), 10, 10)


# ----------------------------------------------------------------------------------------------------------------------
# 6. The dead ``ignore_state`` argument
# ----------------------------------------------------------------------------------------------------------------------

MATRIX_CLASSES = [slt.Rotate, slt.Shear, slt.Scale, slt.Translate, slt.Projection]


@pytest.mark.parametrize("cls", MATRIX_CLASSES)
def test_ignore_state_is_deprecated_ignored_and_not_stored(cls):
    with pytest.warns(DeprecationWarning, match="ignore_state"):
        trf = cls(p=1, ignore_state=False)
    assert not hasattr(trf, "ignore_state")
    assert "ignore_state" not in trf.to_dict()


@pytest.mark.parametrize("cls", MATRIX_CLASSES)
def test_no_warning_without_ignore_state(cls):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trf = cls(p=1)
    assert "ignore_state" not in trf.to_dict()


def test_old_serialized_pipeline_with_ignore_state_still_loads():
    old = {
        "stream": {
            "transforms": [
                {"rotate": {"angle_range": (-10, 10), "p": 1, "ignore_state": True, "ignore_fast_mode": False}},
                {"shear": {"range_x": (-0.1, 0.1), "ignore_state": False}},
                {"scale": {"range_x": (0.9, 1.1), "ignore_state": True}},
                {"translate": {"range_x": (-2, 2), "ignore_state": True}},
                {"projection": {"v_range": (0, 0.001), "ignore_state": True}},
            ]
        }
    }
    with pytest.warns(DeprecationWarning, match="ignore_state"):
        stream = solt.from_dict(old)
    assert "ignore_state" not in stream.to_json()
    assert len(stream.transforms) == 5


def test_matrix_transform_has_no_dead_attributes():
    trf = slt.Rotate(p=1)
    assert not hasattr(trf, "fast_mode")
    assert "fast_mode" in trf.state_dict

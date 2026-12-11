"""Edge cases of the geometry: the size of the output of fused matrix transforms, sub-pixel jittering, unsigned integer
keypoints, and images, which are only a few pixels wide or high.
"""

import random

import numpy as np
import pytest
import torch

import solt.core as slc
import solt.transforms as slt

# --- Size of the output of an optimized stream --------------------------------------------------------------------
# It follows the same rule as in a stream without optimization: the size of the input is kept, unless the data have
# keypoints or the fast mode is ignored.


def _noise_image(h, w):
    return np.random.RandomState(0).randint(1, 256, size=(h, w, 1)).astype(np.uint8)


def _centred_box(h, w):
    return slc.BoundingBoxes([[w / 2 - 2, h / 2 - 2, w / 2 + 2, h / 2 + 2]], h, w)


def _rotate(angle):
    return slt.Rotate(angle_range=(angle, angle), p=1, interpolation="nearest")


def _items(h, w, keypoints=None):
    img = _noise_image(h, w)
    data = [
        img,
        img[..., 0].copy(),
        img[..., 0].astype(np.float32),
        slc.BoundingBoxes([[2, 1, w - 3, h - 4]], h, w),
    ]
    fmt = "IMDB"
    if keypoints is not None:
        data.append(slc.Keypoints(keypoints, h, w))
        fmt += "P"
    # Distance maps are interpolated bilinearly by default, nearest allows to compare them exactly
    return slc.DataContainer(tuple(data), fmt, {2: {"interpolation": "nearest"}})


def _assert_same_items(res, expected):
    assert res.data_format == expected.data_format
    for item, expected_item, fmt in zip(res.data, expected.data, res.data_format):
        if fmt == "B":
            assert (item.height, item.width) == (expected_item.height, expected_item.width)
            np.testing.assert_allclose(item.data, expected_item.data, atol=1e-6)
        elif fmt == "P":
            assert (item.height, item.width) == (expected_item.height, expected_item.width)
            np.testing.assert_allclose(item.data, expected_item.data, atol=1e-6)
        else:
            assert item.shape == expected_item.shape
            np.testing.assert_allclose(item, expected_item, atol=1e-4)


_FUSED_PAIRS = {
    "two_rotations": lambda: [_rotate(30), _rotate(30)],
    "shear_and_rotation": lambda: [slt.Shear(range_x=(0.3, 0.3), p=1, interpolation="nearest"), _rotate(20)],
    "two_scalings": lambda: [
        slt.Scale(range_x=(1.5, 1.5), p=1, interpolation="nearest"),
        slt.Scale(range_x=(1.2, 1.2), p=1, interpolation="nearest"),
    ],
    "rotation_and_projection": lambda: [_rotate(20), slt.Projection(v_range=(1e-3, 1e-3), p=1)],
}


@pytest.fixture(params=list(_FUSED_PAIRS), ids=list(_FUSED_PAIRS))
def fused_pair(request):
    return _FUSED_PAIRS[request.param]


@pytest.mark.parametrize("fmt", ["I", "IM", "IB", "IMDB"])
def test_optimized_stream_keeps_the_size_of_the_image(fused_pair, fmt):
    h, w = 20, 31
    img = _noise_image(h, w)
    items = {"I": img, "M": img[..., 0].copy(), "D": img[..., 0].astype(np.float32), "B": _centred_box(h, w)}
    data = slc.DataContainer(tuple(items[t] for t in fmt), fmt)

    res = slc.Stream(fused_pair(), optimize_stack=True)(data, return_torch=False)

    for item, t in zip(res.data, res.data_format):
        if t == "B":
            assert (item.height, item.width) == (h, w)
        else:
            assert item.shape[:2] == (h, w)


@pytest.mark.parametrize("shape", [(20, 30), (21, 31), (20, 31)], ids=["even", "odd", "mixed_parity"])
@pytest.mark.parametrize("name", ["two_rotations", "shear_and_rotation", "two_scalings"])
def test_optimized_stream_keeps_the_content_in_the_centre_of_the_image(name, shape):
    h, w = shape
    img = _noise_image(h, w)
    data = {"image": img, "mask": img[..., 0].copy(), "bboxes": _centred_box(h, w)}

    res = slc.Stream(_FUSED_PAIRS[name](), optimize_stack=True)(data, return_torch=False)

    img_res, mask_res, boxes = res.data
    assert img_res.shape == img.shape
    # The image and the mask have the same content before, so they must have it after the transforms
    np.testing.assert_array_equal(mask_res, img_res[..., 0])
    # The transforms are linear around the centre, so a box in the centre stays there
    np.testing.assert_allclose((boxes.data[0, :2] + boxes.data[0, 2:]) / 2, [w / 2, h / 2], atol=1e-6)


@pytest.mark.parametrize("shape", [(10, 20), (11, 15), (10, 15), (21, 12)])
@pytest.mark.parametrize("angles", [(10, 20), (45, 45), (60, 30), (100, 80)], ids=lambda a: f"{a[0]}+{a[1]}")
def test_fused_rotations_equal_a_single_rotation(shape, angles):
    data = _items(*shape)

    res = slc.Stream([_rotate(angles[0]), _rotate(angles[1])], optimize_stack=True)(data, return_torch=False)
    expected = slc.Stream([_rotate(sum(angles))])(data, return_torch=False)

    _assert_same_items(res, expected)


@pytest.mark.parametrize("shape", [(4, 6), (6, 4), (5, 8), (5, 5)])
def test_two_fused_rotations_by_90_degrees_rotate_the_image_by_180_degrees(shape):
    img = _noise_image(*shape)

    res = slc.Stream([_rotate(90), _rotate(90)], optimize_stack=True)({"image": img}, return_torch=False)

    np.testing.assert_array_equal(res.data[0], img[::-1, ::-1])


@pytest.mark.parametrize("shape", [(10, 20), (11, 15), (10, 15)])
@pytest.mark.parametrize("angle", [20, 180])
@pytest.mark.parametrize("rotate_90_first", [True, False], ids=["Rotate90_first", "Rotate90_last"])
def test_optimized_stream_with_rotate_90_has_the_frame_of_the_unoptimized_one(shape, angle, rotate_90_first):
    # Rotate90 swaps the width and the height, also without keypoints
    def make_transforms():
        transforms = [slt.Rotate90(k=1, p=1), _rotate(angle)]
        return transforms if rotate_90_first else transforms[::-1]

    data = _items(*shape)

    # Rotate90 has no interpolation setting of its own, so it is set for the whole stream
    res = slc.Stream(make_transforms(), interpolation="nearest", optimize_stack=True)(data, return_torch=False)
    expected = slc.Stream(make_transforms(), interpolation="nearest")(data, return_torch=False)

    assert res.data[0].shape[:2] == shape[::-1]
    _assert_same_items(res, expected)


@pytest.mark.parametrize("shape", [(10, 20), (11, 15)])
def test_optimized_stream_keeps_the_translation_without_enlarging_the_frame(shape):
    def make_transforms():
        return [_rotate(180), slt.Translate(range_x=(3, 3), range_y=(-2, -2), p=1, interpolation="nearest")]

    data = _items(*shape)

    res = slc.Stream(make_transforms(), optimize_stack=True)(data, return_torch=False)
    expected = slc.Stream(make_transforms())(data, return_torch=False)

    _assert_same_items(res, expected)


@pytest.mark.parametrize("seed", range(3))
def test_optimized_selective_stream_keeps_the_size_of_the_image(seed):
    random.seed(seed)
    img = _noise_image(20, 31)
    stream = slc.SelectiveStream([_rotate(30), _rotate(30), _rotate(30)], n=2, optimize_stack=True)

    res = stream({"image": img}, return_torch=False)
    expected = slc.Stream([_rotate(60)])({"image": img}, return_torch=False)

    _assert_same_items(res, expected)


@pytest.mark.parametrize("stream_cls", [slc.Stream, slc.SelectiveStream])
@pytest.mark.parametrize("with_keypoints", [True, False], ids=["keypoints", "ignore_fast_mode"])
def test_optimized_stream_enlarges_the_frame_when_not_in_fast_mode(stream_cls, with_keypoints):
    h, w = 20, 31
    data = _items(h, w, np.array([[0.0, 0.0], [w - 1.0, h - 1.0]]) if with_keypoints else None)
    kwargs = {"n": 2} if stream_cls is slc.SelectiveStream else {}
    stream = stream_cls([_rotate(30), _rotate(30)], optimize_stack=True, ignore_fast_mode=not with_keypoints, **kwargs)

    res = stream(data, return_torch=False)
    expected = slc.Stream([_rotate(60)], ignore_fast_mode=not with_keypoints)(data, return_torch=False)

    assert res.data[0].shape[0] > h
    _assert_same_items(res, expected)


def test_size_of_the_output_of_an_optimized_stream_depends_on_the_data_of_every_call():
    h, w = 20, 31
    stream = slc.Stream([_rotate(45), _rotate(45)], optimize_stack=True)
    img = _noise_image(h, w)
    kpts = slc.Keypoints(np.array([[1.0, 2.0]]), h, w)

    shapes = [
        stream(data, return_torch=False).data[0].shape[:2]
        for data in ({"image": img}, {"image": img, "keypoints": kpts}, {"image": img})
    ]

    assert shapes == [(h, w), (w, h), (h, w)]


@pytest.mark.parametrize("with_keypoints", [True, False], ids=["keypoints", "image_only"])
def test_projection_with_fused_affine_transforms_has_the_size_of_the_projection(with_keypoints):
    h, w = 20, 31
    data = {"image": _noise_image(h, w)}
    if with_keypoints:
        data["keypoints"] = slc.Keypoints(np.array([[0.0, 0.0], [w - 1.0, h - 1.0]]), h, w)
    trf = slt.Projection(slc.Stream([_rotate(45), _rotate(45)]), v_range=(0, 0), p=1, interpolation="nearest")

    res = trf(data)

    assert res.data[0].shape[:2] == ((w, h) if with_keypoints else (h, w))


# --- Keypoints jitter ---------------------------------------------------------------------------------------------


def _jitter(data, dx_range, dy_range):
    return slt.KeypointsJitter(p=1, dx_range=dx_range, dy_range=dy_range)(slc.DataContainer((data,), "P")).data[0]


@pytest.mark.parametrize(
    "shift, size, expected",
    [(0.1, 5, 2.5), (-0.1, 5, 1.5), (0.25, 10, 4.5), (-0.15, 10, 0.5)],
    ids=["right_down", "left_up", "more_than_a_pixel", "left_up_more_than_a_pixel"],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_jitter_moves_keypoints_by_fractions_of_a_pixel(shift, size, expected, dtype):
    kpts = slc.Keypoints(np.array([[2, 2]], dtype=dtype), size, size)

    res = _jitter(kpts, (shift, shift), (shift, shift))

    np.testing.assert_allclose(res.data, [[expected, expected]], rtol=0, atol=1e-6)
    assert (res.height, res.width) == (size, size)


def test_small_jitter_moves_every_keypoint_of_a_small_image_within_the_range():
    random.seed(0)
    h, w = 8, 6
    pts = np.tile([3.0, 4.0], (200, 1))

    offsets = _jitter(slc.Keypoints(pts.copy(), h, w), (-0.1, 0.1), (-0.1, 0.1)).data - pts

    assert np.all(np.abs(offsets) <= [0.1 * w, 0.1 * h])
    assert np.all(offsets != 0)
    # Both directions in both dimensions
    assert np.all(offsets.min(axis=0) < 0) and np.all(offsets.max(axis=0) > 0)


@pytest.mark.parametrize(
    "shift, point, expected",
    [(0.05, [8.8, 3.0], [9.0, 3.5]), (-0.05, [0.2, 3.0], [0.0, 2.5])],
    ids=["right", "left"],
)
def test_sub_pixel_jitter_is_clipped_to_the_image(shift, point, expected):
    res = _jitter(slc.Keypoints(np.array([point]), 10, 10), (shift, shift), (shift, shift))

    np.testing.assert_allclose(res.data, [expected])


def test_jitter_does_not_change_the_keypoints_of_the_caller():
    pts = np.array([[2.0, 2.0], [3.0, 1.0]])

    _jitter(slc.Keypoints(pts, 5, 5), (0.1, 0.1), (0.1, 0.1))

    np.testing.assert_array_equal(pts, [[2.0, 2.0], [3.0, 1.0]])


# --- Unsigned integer keypoints -----------------------------------------------------------------------------------
# E.g. coordinates read from an image-like file. They must not wrap around, when the result is negative or large.

_H, _W = 20, 30

_POINT_TRANSFORMS = {
    "flip_vertical": lambda: slt.Flip(p=1, axis=0),
    "flip_horizontal": lambda: slt.Flip(p=1, axis=1),
    "flip_both": lambda: slt.Flip(p=1, axis=-1),
    "pad": lambda: slt.Pad((40, 50)),
    "crop_center": lambda: slt.Crop((10, 8)),
    "crop_random": lambda: slt.Crop((10, 8), crop_mode="r"),
    "crop_right_bottom": lambda: slt.Crop((10, 8), crop_mode="rb"),
    "random_resized_crop": lambda: slt.RandomResizedCrop((16, 12)),
    "random_resized_crop_without_resize": lambda: slt.RandomResizedCrop(None),
    "resize": lambda: slt.Resize((60, 10)),
    "rotate": lambda: slt.Rotate(angle_range=(180, 180), p=1),
    "rotate_90": lambda: slt.Rotate90(k=1, p=1),
    "shear": lambda: slt.Shear(range_x=(-0.5, -0.5), p=1),
    "scale": lambda: slt.Scale(range_x=(0.5, 0.5), p=1),
    "translate": lambda: slt.Translate(range_x=(-7, -7), range_y=(-7, -7), p=1),
    "projection": lambda: slt.Projection(v_range=(1e-3, 1e-3), p=1),
    "jitter": lambda: slt.KeypointsJitter(p=1, dx_range=(-0.2, -0.2), dy_range=(-0.2, -0.2)),
    "optimized_stream": lambda: slc.Stream(
        [slt.Translate(range_x=(-7, -7), p=1), slt.Rotate90(k=2, p=1)], optimize_stack=True
    ),
}


@pytest.fixture(params=[np.uint8, np.uint16, np.uint32, np.uint64])
def unsigned_dtype(request):
    return request.param


@pytest.mark.parametrize("name", list(_POINT_TRANSFORMS))
def test_unsigned_keypoints_move_like_the_float_ones(name, unsigned_dtype):
    # The first points are near the left top corner, the last one is outside of the image
    pts = np.array([[0, 0], [1, 2], [29, 19], [35, 24]])

    def augment(dtype):
        random.seed(0)
        kpts = slc.Keypoints(pts.astype(dtype), _H, _W)
        return _POINT_TRANSFORMS[name]()(slc.DataContainer((kpts,), "P"), return_torch=False).data[0]

    expected = augment(np.float64)
    res = augment(unsigned_dtype)

    assert (res.height, res.width) == (expected.height, expected.width)
    np.testing.assert_allclose(res.data.astype(float), expected.data, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: slt.Crop((10, 8), crop_mode="rb"), [[-18, -10]]),
        (lambda: slt.Flip(p=1, axis=-1), [[27, 17]]),
        (lambda: slt.Translate(range_x=(-5, -5), range_y=(-5, -5), p=1), [[-3, -3]]),
    ],
    ids=["crop", "flip", "translate"],
)
def test_unsigned_keypoints_can_get_negative_coordinates(make, expected):
    pts = np.array([[2, 2]], dtype=np.uint16)

    res = make()(slc.DataContainer((slc.Keypoints(pts, _H, _W),), "P")).data[0]

    np.testing.assert_allclose(res.data.astype(float), expected, atol=1e-6)
    np.testing.assert_array_equal(pts, [[2, 2]])
    assert pts.dtype == np.uint16


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda: slt.Flip(p=1, axis=1), [[99, 10]]),
        (lambda: slt.Pad((500, 500)), [[300, 110]]),
    ],
    ids=["flip", "pad"],
)
def test_uint8_keypoints_of_a_large_image_can_get_coordinates_above_255(make, expected):
    pts = np.array([[200, 10]], dtype=np.uint8)

    res = make()(slc.DataContainer((slc.Keypoints(pts, 300, 300),), "P")).data[0]

    np.testing.assert_array_equal(res.data, expected)
    np.testing.assert_array_equal(pts, [[200, 10]])


@pytest.mark.parametrize("name", list(_POINT_TRANSFORMS))
def test_transforms_do_not_change_unsigned_keypoints_of_the_caller(name):
    random.seed(0)
    pts = np.array([[12, 9], [15, 11]], dtype=np.uint16)

    _POINT_TRANSFORMS[name]()(slc.DataContainer((slc.Keypoints(pts, _H, _W),), "P"), return_torch=False)

    assert pts.dtype == np.uint16
    np.testing.assert_array_equal(pts, [[12, 9], [15, 11]])


# --- Resize of very elongated images ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape, resize_to, height_first, expected_shape",
    [
        ((1, 100), 10, False, (1, 10)),
        ((100, 1), 10, True, (10, 1)),
        ((3, 100), 10, False, (1, 10)),
        ((100, 3), 10, True, (10, 1)),
        ((100, 1000), 5, False, (1, 5)),
    ],
    ids=["one_row", "one_column", "wide", "tall", "small_target"],
)
def test_resize_keep_ar_gives_every_side_at_least_one_pixel(shape, resize_to, height_first, expected_shape):
    h, w = shape
    new_h, new_w = expected_shape
    pts = np.array([[0.0, 0.0], [w - 1.0, h - 1.0], [w // 2, h // 2]])
    data = slc.DataContainer(
        (
            np.full((h, w, 3), 7, np.uint8),
            np.ones((h, w), np.uint8),
            np.full((h, w), 10.0, np.float32),
            slc.Keypoints(pts, h, w),
            slc.BoundingBoxes([[0, 0, w, h]], h, w),
        ),
        "IMDPB",
    )

    res = slt.Resize(resize_to=resize_to, keep_ar=True, height_first=height_first)(data).data

    img, mask, dmap, kpts, boxes = res
    np.testing.assert_array_equal(img, np.full((new_h, new_w, 3), 7))
    np.testing.assert_array_equal(mask, np.ones((new_h, new_w)))
    assert dmap.shape == expected_shape
    np.testing.assert_allclose(dmap, 10 * np.sqrt(new_h / h * new_w / w), rtol=1e-5)
    assert (kpts.height, kpts.width) == expected_shape
    np.testing.assert_allclose(kpts.data, slt.Resize.resize_points(pts, new_w / w, new_h / h))
    assert (boxes.height, boxes.width) == expected_shape
    np.testing.assert_allclose(boxes.data, [[0, 0, new_w, new_h]])


@pytest.mark.parametrize("shape, height_first", [((2, 100), False), ((100, 2), True)], ids=["wide", "tall"])
def test_keypoints_of_an_elongated_image_are_finite_after_resize_keep_ar(shape, height_first):
    h, w = shape
    data = {"image": np.zeros((h, w, 3), np.uint8), "keypoints": slc.Keypoints(np.array([[0.0, 0.0]]), h, w)}

    res = slc.Stream([slt.Resize(resize_to=10, keep_ar=True, height_first=height_first)])(data)

    assert torch.isfinite(res["keypoints"]).all()


# --- Scaling of keypoints on images, which are one pixel wide or high ---------------------------------------------


@pytest.mark.parametrize(
    "h, w, point, expected",
    [
        (5, 1, [0.0, 3.0], [0.0, 0.75]),
        (1, 5, [3.0, 0.0], [0.75, 0.0]),
        (1, 1, [0.0, 0.0], [0.0, 0.0]),
        # Points outside of the image, e.g. after a crop
        (5, 1, [2.0, 4.0], [0.0, 1.0]),
        (1, 5, [4.0, -2.0], [1.0, 0.0]),
    ],
    ids=["one_pixel_wide", "one_pixel_high", "one_pixel", "outside_of_wide", "outside_of_high"],
)
def test_keypoints_are_scaled_to_zero_along_a_side_of_one_pixel(h, w, point, expected):
    kpts = slc.Keypoints(np.array([point]), h, w)

    res = slc.DataContainer((kpts,), "P").to_torch(as_dict=True)["keypoints"]

    np.testing.assert_allclose(res.numpy(), [expected])
    np.testing.assert_array_equal(kpts.data, [point])


def test_stream_returns_finite_keypoints_for_an_image_of_one_pixel_width():
    data = {"image": np.zeros((5, 1, 3), np.uint8), "keypoints": slc.Keypoints(np.array([[0.0, 2.0]]), 5, 1)}

    res = slc.Stream([])(data)

    np.testing.assert_allclose(res["keypoints"].numpy(), [[0.0, 0.5]])


def test_unscaled_keypoints_of_an_image_of_one_pixel_width_are_unchanged():
    kpts = slc.Keypoints(np.array([[2.0, 4.0]]), 5, 1)

    res = slc.DataContainer((kpts,), "P").to_torch(as_dict=True, scale_keypoints=False)["keypoints"]

    np.testing.assert_allclose(res.numpy(), [[2.0, 4.0]])

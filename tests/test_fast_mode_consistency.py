"""The default (fast) mode of matrix transforms keeps the size of the image, and must not move it off its centre.
With keypoints in the data, the frame is recomputed to contain the whole rotated image, so that no keypoint is lost.
"""

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt


def _image(h, w):
    return np.arange(1, h * w + 1, dtype=np.uint8).reshape((h, w, 1))


def _augment(trf, img, **items):
    stream = slc.Stream([trf])
    return stream({"image": img, **items}, return_torch=False).data[0]


@pytest.mark.parametrize("size", [3, 4, 5, 6, 8])
@pytest.mark.parametrize("angle, k", [(90, -1), (180, 2), (270, 1)])
def test_default_stream_rotates_around_the_centre_of_the_image(size, angle, k):
    img = _image(size, size)
    res = _augment(slt.Rotate(angle_range=(angle, angle), p=1, interpolation="nearest"), img)
    np.testing.assert_array_equal(res[..., 0], np.rot90(img[..., 0], k))


@pytest.mark.parametrize("shape", [(4, 6), (6, 4), (5, 8)])
def test_default_stream_rotates_rectangles_by_180_around_the_centre(shape):
    img = _image(*shape)
    res = _augment(slt.Rotate(angle_range=(180, 180), p=1, interpolation="nearest"), img)
    np.testing.assert_array_equal(res[..., 0], img[::-1, ::-1, 0])


def _mask(h, w):
    return {"mask": np.ones((h, w), np.uint8)}


def _boxes(h, w):
    return {"bboxes": slc.BoundingBoxes([[0, 0, w, h]], h, w)}


TRANSFORMS = {
    "rotate_90": lambda: slt.Rotate(angle_range=(90, 90), p=1),
    "rotate_30": lambda: slt.Rotate(angle_range=(30, 30), p=1),
    "shear": lambda: slt.Shear(range_x=(0.3, 0.3), p=1),
    "scale": lambda: slt.Scale(range_x=(1.5, 1.5), p=1),
    "translate": lambda: slt.Translate(range_x=(2, 2), range_y=(1, 1), p=1),
}


@pytest.mark.parametrize("extra", [_boxes, _mask], ids=["boxes", "mask"])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_masks_and_boxes_do_not_change_the_augmented_image(name, extra):
    img = _image(10, 20)
    expected = _augment(TRANSFORMS[name](), img)
    res = _augment(TRANSFORMS[name](), img, **extra(10, 20))

    assert res.shape == img.shape
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("angle", [30, 45, 90, 135, 180])
@pytest.mark.parametrize("shape", [(10, 10), (10, 20), (11, 15)])
def test_keypoints_enlarge_the_frame_and_stay_inside_of_it(angle, shape):
    h, w = shape
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
    stream = slc.Stream([slt.Rotate(angle_range=(angle, angle), p=1)])
    res = stream({"image": _image(h, w), "keypoints": slc.Keypoints(corners, h, w)}, return_torch=False)

    img, pts = res.data[0], res.data[1]
    assert (pts.height, pts.width) == img.shape[:2]
    # The frame contains the whole rotated image
    rad = np.deg2rad(angle)
    assert img.shape[1] == pytest.approx(w * abs(np.cos(rad)) + h * abs(np.sin(rad)), abs=1)
    assert img.shape[0] == pytest.approx(w * abs(np.sin(rad)) + h * abs(np.cos(rad)), abs=1)
    assert (pts.data >= -0.5).all()
    assert (pts.data <= [pts.width - 0.5, pts.height - 0.5]).all()


@pytest.mark.parametrize("size", [10, 11])
@pytest.mark.parametrize("tx, ty", [(2, 0), (-2, 0), (2, 3), (1, -1)])
def test_translation_with_keypoints_keeps_the_frame_and_moves_exactly(size, tx, ty):
    img = _image(size, size)
    pts = np.array([[1, 1], [size - 2, size - 2]], dtype=float)
    trf = slt.Translate(range_x=(tx, tx), range_y=(ty, ty), p=1, interpolation="nearest")
    res = slc.Stream([trf])({"image": img, "keypoints": slc.Keypoints(pts, size, size)}, return_torch=False)

    np.testing.assert_array_equal(res.data[0], _augment(trf, img))
    np.testing.assert_allclose(res.data[1].data, pts + [tx, ty])


# --- Reflective padding -------------------------------------------------------------------------------------------
# It mirrors the objects of the image, and the mirrored ones would have no keypoints and no boxes


def _keypoints(h, w):
    return slc.Keypoints(np.array([[1.0, 1.0]]), h, w)


def _box(h, w):
    return slc.BoundingBoxes([[0, 0, 4, 4]], h, w)


PADDING_TRANSFORMS = {
    "rotate": lambda **kw: slt.Rotate(angle_range=(30, 30), p=1, **kw),
    "projection": lambda **kw: slt.Projection(v_range=(0.001, 0.001), p=1, **kw),
    "pad": lambda **kw: slt.Pad(20, **kw),
}


@pytest.mark.parametrize("annotation, fmt", [(_keypoints, "P"), (_box, "B")], ids=["keypoints", "boxes"])
@pytest.mark.parametrize("item_fmt", ["I", "M", "D"])
@pytest.mark.parametrize("name", list(PADDING_TRANSFORMS))
def test_reflective_padding_of_an_item_is_rejected_with_annotations(name, item_fmt, annotation, fmt):
    item = np.zeros((10, 10), np.float32 if item_fmt == "D" else np.uint8)
    data = slc.DataContainer((item, annotation(10, 10)), item_fmt + fmt, {0: {"padding": "r"}})

    with pytest.raises(ValueError, match="reflective padding"):
        PADDING_TRANSFORMS[name]()(data)


@pytest.mark.parametrize("annotation, fmt", [(_keypoints, "P"), (_box, "B")], ids=["keypoints", "boxes"])
def test_reflective_padding_of_an_item_is_rejected_by_an_optimized_stream(annotation, fmt):
    data = slc.DataContainer((_image(10, 10), annotation(10, 10)), "I" + fmt, {0: {"padding": "r"}})
    stream = slc.Stream([PADDING_TRANSFORMS["rotate"](), PADDING_TRANSFORMS["rotate"]()], optimize_stack=True)

    with pytest.raises(ValueError, match="reflective padding"):
        stream(data)


@pytest.mark.parametrize("name", list(PADDING_TRANSFORMS))
def test_reflective_padding_is_allowed_for_images_and_masks(name):
    data = slc.DataContainer((_image(10, 10), np.ones((10, 10), np.uint8)), "IM", {0: {"padding": "r"}})
    assert PADDING_TRANSFORMS[name]()(data).data_format == "IM"


@pytest.mark.parametrize(
    "make",
    [lambda: slt.Flip(p=1), lambda: slt.Rotate90(k=1, p=1), lambda: slt.Crop(5), lambda: slt.Resize(20)],
    ids=["flip", "rotate_90", "crop", "resize"],
)
def test_transforms_without_padding_accept_reflective_items_with_keypoints(make):
    data = slc.DataContainer((_image(10, 10), _keypoints(10, 10)), "IP", {0: {"padding": "r"}})
    assert make()(data).data_format == "IP"

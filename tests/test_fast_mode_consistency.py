"""The default (fast) mode of matrix transforms must not move the image off its centre, and the result for the
image must not depend on which other items are augmented with it.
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


# Items, which must not change the result for the image
def _keypoints(h, w):
    return {"keypoints": slc.Keypoints(np.array([[0.0, 0.0]]), h, w)}


def _boxes(h, w):
    return {"bboxes": slc.BoundingBoxes([[0, 0, w, h]], h, w)}


def _mask(h, w):
    return {"mask": np.ones((h, w), np.uint8)}


@pytest.mark.parametrize("extra", [_keypoints, _boxes, _mask], ids=["keypoints", "boxes", "mask"])
@pytest.mark.parametrize(
    "make",
    [
        lambda: slt.Rotate(angle_range=(90, 90), p=1),
        lambda: slt.Rotate(angle_range=(30, 30), p=1),
        lambda: slt.Shear(range_x=(0.3, 0.3), p=1),
        lambda: slt.Scale(range_x=(1.5, 1.5), p=1),
        lambda: slt.Translate(range_x=(2, 2), range_y=(1, 1), p=1),
    ],
    ids=["rotate_90", "rotate_30", "shear", "scale", "translate"],
)
def test_other_items_do_not_change_the_augmented_image(make, extra):
    img = _image(10, 20)
    expected = _augment(make(), img)
    res = _augment(make(), img, **extra(10, 20))

    assert res.shape == expected.shape
    np.testing.assert_array_equal(res, expected)

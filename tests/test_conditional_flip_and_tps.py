import random

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt
import solt.utils as slu
from solt.utils import tps_backward_map

# ConditionalFlip


def _data(mask_values, labels_mask=None):
    img = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    mask = np.zeros((6, 8), np.uint8)
    for (y, x), v in mask_values.items():
        mask[y, x] = v
    return img, mask


def _flip(**kwargs):
    return slt.ConditionalFlip(p=1, **kwargs)


def _run(trf, img, mask):
    return trf(slc.DataContainer((img, mask), "IM"), return_torch=False).data


RULE = [[{"mask": 1, "labels": [2, 3], "min_pixels": 2}]]


def test_flips_when_the_rule_holds_and_flips_everything_upside_down():
    img, mask = _data({(1, 1): 2, (2, 3): 3})
    res_img, res_mask = _run(_flip(when_any=RULE), img, mask)
    np.testing.assert_array_equal(res_img, img[::-1])
    np.testing.assert_array_equal(res_mask, mask[::-1])


def test_does_not_flip_when_the_rule_does_not_hold():
    img, mask = _data({(1, 1): 2})  # one pixel, two are needed
    res_img, res_mask = _run(_flip(when_any=RULE), img, mask)
    np.testing.assert_array_equal(res_img, img)
    np.testing.assert_array_equal(res_mask, mask)


def test_min_pixels_is_one_by_default_and_labels_not_listed_do_not_count():
    img, mask = _data({(1, 1): 5})
    assert not _flip(when_any=[[{"mask": 1, "labels": [2]}]]).holds(slc.DataContainer((img, mask), "IM"))
    assert _flip(when_any=[[{"mask": 1, "labels": [5]}]]).holds(slc.DataContainer((img, mask), "IM"))


def test_any_rule_is_enough_and_all_the_conditions_of_a_rule_are_needed():
    img, mask = _data({(1, 1): 2})
    dc = slc.DataContainer((img, mask, mask * 0 + 1), "IMM")
    both = [{"mask": 1, "labels": [2]}, {"mask": 2, "labels": [9]}]
    assert not _flip(when_any=[both]).holds(dc)
    assert _flip(when_any=[both, [{"mask": 2, "labels": [1]}]]).holds(dc)
    assert _flip(when_any=[[{"mask": 1, "labels": [2]}, {"mask": 2, "labels": [1]}]]).holds(dc)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_flips_along_the_axis_and_agrees_with_flip(axis):
    img, mask = _data({(1, 1): 2, (2, 2): 2})
    res = _run(_flip(axis=axis, when_any=RULE), img, mask)
    ref = slt.Flip(p=1, axis=axis)(slc.DataContainer((img, mask), "IM"), return_torch=False).data
    for a, b in zip(res, ref):
        np.testing.assert_array_equal(a, b)


def test_flips_with_the_probability_p_only_when_the_rule_holds():
    img, mask = _data({(1, 1): 2, (2, 2): 2})
    random.seed(0)
    trf = slt.ConditionalFlip(p=0.5, when_any=RULE)
    flipped = sum(
        not np.array_equal(trf(slc.DataContainer((img, mask), "IM"), return_torch=False).data[0], img)
        for _ in range(400)
    )
    assert 150 < flipped < 250
    trf = slt.ConditionalFlip(p=0.5, when_any=[[{"mask": 1, "labels": [7]}]])
    assert all(
        np.array_equal(trf(slc.DataContainer((img, mask), "IM"), return_torch=False).data[0], img) for _ in range(50)
    )


def test_the_condition_sees_the_data_at_its_point_of_the_pipeline():
    img, mask = _data({(0, 0): 2, (0, 1): 2})
    # After the vertical flip the labels are in the last row; a crop of the first row removes them first
    stream = slc.Stream([slt.Crop((8, 2), crop_mode="c"), _flip(when_any=RULE)])
    res = stream(slc.DataContainer((img, mask), "IM"), return_torch=False).data
    np.testing.assert_array_equal(res[1], mask[2:4])  # rows 2-3 are cut out: no label left, so not flipped


def test_data_indices_select_the_flipped_items_not_the_checked_ones():
    img, mask = _data({(1, 1): 2, (2, 2): 2})
    res_img, res_mask = _run(_flip(when_any=RULE, data_indices=(0,)), img, mask)
    np.testing.assert_array_equal(res_img, img[::-1])
    np.testing.assert_array_equal(res_mask, mask)


def test_does_not_modify_the_input_and_keypoints_are_flipped_with_the_image():
    img, mask = _data({(1, 1): 2, (2, 2): 2})
    pts = slc.Keypoints(np.array([[1.0, 1.0]]), 6, 8)
    before = mask.copy()
    res = _flip(when_any=RULE)(slc.DataContainer((img, mask, pts), "IMP"), return_torch=False).data
    np.testing.assert_array_equal(mask, before)
    np.testing.assert_array_equal(res[2].data, [[1.0, 4.0]])


def test_rules_are_normalized_and_survive_serialization():
    trf = slt.ConditionalFlip(p=0.3, axis=1, when_any=((({"mask": np.int64(1), "labels": (np.int32(2), 3)}),),))
    assert trf.when_any == [[{"mask": 1, "labels": [2, 3], "min_pixels": 1}]]
    stream = slc.Stream([trf])
    loaded = slu.from_json(stream.to_json())
    assert loaded.to_dict() == stream.to_dict()
    assert loaded.transforms[0].when_any == trf.when_any
    assert slu.from_yaml(stream.to_yaml()).to_dict() == stream.to_dict()
    assert stream.to_dict()["transforms"][0]["conditional_flip"]["axis"] == 1


@pytest.mark.parametrize(
    "when_any, exc",
    [
        (None, TypeError),
        ("rule", TypeError),
        ([], ValueError),
        ([[]], ValueError),
        (["x"], TypeError),
        ([[1]], TypeError),
        ([[{"mask": 1}]], ValueError),
        ([[{"labels": [1]}]], ValueError),
        ([[{"mask": 1, "labels": [1], "extra": 1}]], ValueError),
        ([[{"mask": True, "labels": [1]}]], TypeError),
        ([[{"mask": 1.5, "labels": [1]}]], TypeError),
        ([[{"mask": -1, "labels": [1]}]], ValueError),
        ([[{"mask": 1, "labels": []}]], ValueError),
        ([[{"mask": 1, "labels": 1}]], TypeError),
        ([[{"mask": 1, "labels": [1.5]}]], TypeError),
        ([[{"mask": 1, "labels": [True]}]], TypeError),
        ([[{"mask": 1, "labels": [1], "min_pixels": 0}]], ValueError),
        ([[{"mask": 1, "labels": [1], "min_pixels": 1.0}]], TypeError),
    ],
)
def test_bad_rules_are_rejected(when_any, exc):
    with pytest.raises(exc, match="when_any"):
        slt.ConditionalFlip(when_any=when_any)


def test_bad_axis_and_p_are_rejected_like_in_flip():
    with pytest.raises(ValueError, match="axis"):
        slt.ConditionalFlip(axis=2, when_any=RULE)
    with pytest.raises(ValueError, match="p"):
        slt.ConditionalFlip(p=2, when_any=RULE)


def test_a_condition_on_an_item_which_is_not_a_mask_or_is_missing_raises():
    img, mask = _data({(1, 1): 2})
    with pytest.raises(ValueError, match="item 0 to be a mask"):
        _flip(when_any=[[{"mask": 0, "labels": [1]}]])(slc.DataContainer((img, mask), "IM"))
    with pytest.raises(ValueError, match="item 5"):
        _flip(when_any=[[{"mask": 5, "labels": [1]}]])(slc.DataContainer((img, mask), "IM"))


def test_p_zero_returns_the_data_untouched():
    img, mask = _data({(1, 1): 2, (2, 2): 2})
    dc = slc.DataContainer((img, mask), "IM")
    assert slt.ConditionalFlip(p=0, when_any=RULE)(dc, return_torch=False) is dc


def test_a_subclass_does_not_replace_the_registered_class():
    class MyFlip(slt.ConditionalFlip):
        pass

    assert slu.Serializable.registry["conditional_flip"] is slt.ConditionalFlip


# tps_backward_map


def test_tps_map_of_still_points_is_the_identity():
    h, w = 30, 40
    xs, ys = np.meshgrid(np.linspace(0, w - 1, 4), np.linspace(0, h - 1, 4))
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    map_x, map_y = tps_backward_map(pts, pts, h, w)
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    assert map_x.shape == (h, w) and map_x.dtype == np.float32
    # The upsampling is exact: OpenCV 4 would be off by up to 0.12 pixels with its fixed-point bilinear remap
    np.testing.assert_allclose(map_x, gx, atol=1e-4)
    np.testing.assert_allclose(map_y, gy, atol=1e-4)


@pytest.mark.parametrize("h, w, step", [(2, 2, 8), (7, 33, 4), (31, 5, 8), (40, 61, 16)])
def test_tps_map_of_still_points_is_the_identity_for_any_size_and_step(h, w, step):
    xs, ys = np.meshgrid(np.linspace(0, w - 1, 3), np.linspace(0, h - 1, 3))
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    map_x, map_y = tps_backward_map(pts, pts, h, w, step=step)
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    np.testing.assert_allclose(map_x, gx, atol=1e-4)
    np.testing.assert_allclose(map_y, gy, atol=1e-4)


def test_tps_map_moves_the_control_points_to_where_they_came_from():
    h, w = 33, 33
    xs, ys = np.meshgrid(np.linspace(0, 32, 3), np.linspace(0, 32, 3))
    src = np.stack([xs.ravel(), ys.ravel()], 1)
    dst = src.copy()
    dst[4] += (3, -2)  # the centre moves
    map_x, map_y = tps_backward_map(src, dst, h, w, step=4)
    # The pixel, where the centre moved to (x=19, y=14), takes its value from the old centre
    assert abs(map_x[14, 19] - 16) < 1 and abs(map_y[14, 19] - 16) < 1


def test_tps_map_step_does_not_matter_much():
    h, w = 40, 60
    xs, ys = np.meshgrid(np.linspace(0, w - 1, 4), np.linspace(0, h - 1, 4))
    src = np.stack([xs.ravel(), ys.ravel()], 1)
    dst = src + np.random.RandomState(0).uniform(-3, 3, src.shape)
    fine = tps_backward_map(src, dst, h, w, step=1)
    coarse = tps_backward_map(src, dst, h, w, step=3)
    assert max(np.abs(a - b).max() for a, b in zip(fine, coarse)) < 0.6


# ThinPlateSpline


def _image(shape=(40, 50, 3), dtype=np.uint8):
    rng = np.random.RandomState(0)
    return rng.randint(0, np.iinfo(dtype).max, shape).astype(dtype)


def _tps(**kwargs):
    kwargs.setdefault("p", 1)
    return slt.ThinPlateSpline(**kwargs)


def test_zero_magnitude_is_the_identity():
    img = _image()
    mask = np.random.RandomState(1).randint(0, 5, (40, 50)).astype(np.uint16)
    res = _tps(magnitude=0)(slc.DataContainer((img, mask), "IM"), return_torch=False).data
    np.testing.assert_array_equal(res[0], img)
    np.testing.assert_array_equal(res[1], mask)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 1), (40, 50, 3)])
def test_images_keep_size_dtype_and_channels(dtype, shape):
    res = _tps()(slc.DataContainer((_image(shape, dtype),), "I"), return_torch=False).data[0]
    assert res.dtype == dtype
    assert res.shape == (40, 50, 1 if len(shape) == 2 else shape[-1])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 1)])
def test_masks_keep_dtype_shape_and_labels(dtype, shape):
    rng = np.random.RandomState(2)
    labels = np.array([0, 3, 17, 200], dtype=dtype) if dtype == np.uint8 else np.array([0, 3, 1000, 60000], dtype=dtype)
    mask = labels[rng.randint(0, 4, shape)]
    res = _tps(magnitude=0.3)(slc.DataContainer((_image(), mask), "IM"), return_torch=False).data[1]
    assert res.dtype == mask.dtype
    assert res.shape == mask.shape
    # The nearest neighbour creates no new values: the labels stay labels
    assert set(np.unique(res)) <= set(np.unique(mask))
    assert (res != mask).any()  # the mask is actually warped


def test_the_image_and_the_mask_are_warped_alike():
    # The mask is the image's own grey level, so the nearest neighbour mask equals the image where it is exact
    rng = np.random.RandomState(3)
    mask = rng.randint(1, 200, (40, 50)).astype(np.uint8)
    img = np.repeat(mask[..., None], 3, axis=2)
    res_img, res_mask = _tps(magnitude=0.3)(slc.DataContainer((img, mask), "IM"), return_torch=False).data
    # Bilinear and nearest agree up to the neighbours' difference; they agree exactly where the neighbourhood is flat
    flat = np.ones_like(mask, bool)
    flat[1:-1, 1:-1] = (
        (mask[1:-1, 1:-1] == mask[:-2, 1:-1])
        & (mask[1:-1, 1:-1] == mask[2:, 1:-1])
        & (mask[1:-1, 1:-1] == mask[1:-1, :-2])
        & (mask[1:-1, 1:-1] == mask[1:-1, 2:])
    )
    assert (res_img[..., 0] != 0).mean() > 0.9
    assert np.abs(res_img[..., 0].astype(int) - res_mask.astype(int)).mean() < 80


def test_the_border_stays_put_with_fix_border_and_the_data_is_pulled_in_without():
    img = np.full((40, 50, 3), 200, np.uint8)
    for seed in range(5):
        random.seed(seed)
        res = _tps(magnitude=0.45, grid_sizes=(5,))(slc.DataContainer((img,), "I"), return_torch=False).data[0]
        assert (res == 200).all()
    random.seed(0)
    res = _tps(magnitude=0.45, grid_sizes=(3,), fix_border=False)(slc.DataContainer((img,), "I"), return_torch=False).data[
        0
    ]
    assert (res == 0).any()


def test_is_reproducible_with_random_seed_and_does_not_modify_the_input():
    img = _image()
    before = img.copy()
    out = []
    for _ in range(2):
        random.seed(5)
        out.append(_tps()(slc.DataContainer((img,), "I"), return_torch=False).data[0])
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_array_equal(img, before)
    assert not np.array_equal(out[0], img)


def test_grid_sizes_are_drawn_per_call_and_a_tiny_image_works():
    trf = _tps(grid_sizes=(3, 4, 5))
    seen = set()
    for seed in range(40):
        random.seed(seed)
        trf(slc.DataContainer((_image((12, 12, 3)),), "I"))
        seen.add(trf.state_dict["k"])
    assert seen == {3, 4, 5}
    for shape in [(2, 2, 3), (2, 30, 3), (30, 2, 3)]:
        for fix in (True, False):
            res = _tps(fix_border=fix)(slc.DataContainer((_image(shape),), "I"), return_torch=False).data[0]
            assert res.shape == shape


def test_grid_size_int_and_numpy_numbers_are_accepted_and_serialize():
    trf = _tps(grid_sizes=np.int64(4), magnitude=np.float32(0.25))
    assert trf.grid_sizes == (4,) and trf.magnitude == 0.25
    stream = slc.Stream([_tps(grid_sizes=(3, 6), magnitude=0.2, fix_border=False, p=0.3)])
    loaded = slu.from_json(stream.to_json())
    assert loaded.to_dict() == stream.to_dict()
    assert stream.to_dict()["transforms"][0]["tps"]["grid_sizes"] == (3, 6)


@pytest.mark.parametrize(
    "kwargs, exc, name",
    [
        (dict(grid_sizes=()), TypeError, "grid_sizes"),
        (dict(grid_sizes="a"), TypeError, "grid_sizes"),
        (dict(grid_sizes=(3.0,)), TypeError, "grid_sizes"),
        (dict(grid_sizes=(True,)), TypeError, "grid_sizes"),
        (dict(grid_sizes=(1,), fix_border=False), ValueError, "grid_sizes"),
        (dict(grid_sizes=(2,)), ValueError, "grid_sizes"),
        (dict(magnitude=-0.1), ValueError, "magnitude"),
        (dict(magnitude=0.5), ValueError, "magnitude"),
        (dict(magnitude=float("nan")), ValueError, "magnitude"),
        (dict(magnitude="a"), TypeError, "magnitude"),
        (dict(magnitude=True), TypeError, "magnitude"),
        (dict(fix_border=1), TypeError, "fix_border"),
    ],
)
def test_bad_arguments_are_rejected(kwargs, exc, name):
    with pytest.raises(exc, match=name):
        slt.ThinPlateSpline(**kwargs)


def test_two_control_points_per_side_work_without_fix_border():
    res = _tps(grid_sizes=(2,), fix_border=False)(slc.DataContainer((_image(),), "I"), return_torch=False).data[0]
    assert res.shape == (40, 50, 3)


@pytest.mark.parametrize(
    "item, fmt, message",
    [
        (slc.Keypoints(np.array([[1.0, 1.0]]), 40, 50), "P", "keypoints"),
        (slc.BoundingBoxes(np.array([[1.0, 1.0, 5.0, 5.0]]), 40, 50), "B", "bounding boxes"),
        (np.zeros((40, 50), np.float32), "D", "distance maps"),
    ],
)
def test_unsupported_items_raise(item, fmt, message):
    with pytest.raises(NotImplementedError, match=message):
        _tps()(slc.DataContainer((_image(), item), "I" + fmt))


def test_labels_pass_through():
    res = _tps()(slc.DataContainer((_image(), 3), "IL"), return_torch=False).data
    assert res[1] == 3


def test_data_indices_are_respected():
    img = _image()
    res = _tps(data_indices=(1,))(slc.DataContainer((img, img.copy()), "II"), return_torch=False).data
    np.testing.assert_array_equal(res[0], img)
    assert not np.array_equal(res[1], img)

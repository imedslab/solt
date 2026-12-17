"""The condition of a stream, and the named labels it reads: a stream applies only to the data, for which it holds."""

import random

import numpy as np
import pytest

import solt
import solt.core as slc
import solt.transforms as slt


def _img():
    return np.arange(6 * 8, dtype=np.uint8).reshape(6, 8)


def _gray(img):
    """A one-channel image as HxW: solt keeps HxW or makes HxWx1, depending on the transforms which ran."""
    return img.reshape(img.shape[:2])


def _mask(*values):
    mask = np.zeros((6, 8), np.uint8)
    for i, v in enumerate(values):
        mask[i, 0] = v
    return mask


def _upside_down(condition):
    return slc.Stream([slt.Flip(axis=0, p=1)], condition=condition)


def _run(stream, **data):
    return slc.Stream([stream])(data, return_torch=False)


LATERAL = {"label": "view", "op": "eq", "value": "lateral"}


def _orientations():
    return [slt.Flip(axis=0), slt.Flip(axis=1), slt.Rotate90(k=1)]


# Named labels


def test_named_labels_keep_their_names_and_come_back_as_a_dict():
    dc = slc.DataContainer.from_dict({"image": _img(), "labels": {"view": "pa", "kl": 3}})
    assert dc.data_format == "ILL"
    assert dc.label_names == {"view": 1, "kl": 2}
    assert dc.label("view") == "pa" and dc.label("kl") == 3
    out = slc.Stream([slt.Flip(p=1), slt.Rotate90(k=1, p=1)])(
        {"image": _img(), "labels": {"view": "pa", "kl": 3}}, normalize=False
    )
    assert out["labels"] == {"view": "pa", "kl": 3}


def test_unnamed_labels_are_returned_as_before():
    out = slc.Stream([slt.Flip(p=1)])({"image": _img(), "labels": (1, 2)}, normalize=False)
    assert out["labels"] == [1, 2]
    out = slc.Stream([slt.Flip(p=1)])({"image": _img(), "label": 7}, normalize=False)
    assert out["label"] == 7


def test_names_survive_every_kind_of_transform_and_the_copy():
    stream = slc.Stream(
        [slt.Crop(4, crop_mode="r"), slt.Rotate(angle_range=(10, 10), p=1), slt.Pad(10), slt.Resize(5)],
        in_place=False,
    )
    res = stream({"image": _img(), "mask": _mask(1), "labels": {"view": "pa"}}, return_torch=False)
    assert res.label_names == {"view": 2} and res.label("view") == "pa"


@pytest.mark.parametrize(
    "data, exc, match",
    [
        ({"image": _img(), "label": 1, "labels": {"view": "pa"}}, ValueError, "mixed"),
        ({"image": _img(), "labels": {}}, ValueError, "not be empty"),
        ({"image": _img(), "labels": {1: "pa"}}, TypeError, "non-empty str"),
        ({"image": _img(), "labels": {"": "pa"}}, TypeError, "non-empty str"),
    ],
)
def test_bad_named_labels_are_refused(data, exc, match):
    with pytest.raises(exc, match=match):
        slc.DataContainer.from_dict(data)


def test_names_only_for_labels_and_only_once():
    with pytest.raises(TypeError, match="labels"):
        slc.DataContainer((_img(), 1), "IL", {0: {"name": "view"}})
    with pytest.raises(ValueError, match="own name"):
        slc.DataContainer((_img(), 1, 2), "ILL", {1: {"name": "view"}, 2: {"name": "view"}})
    with pytest.raises(KeyError, match="no label named"):
        slc.DataContainer.from_dict({"image": _img(), "labels": {"view": "pa"}}).label("side")


# The condition of a stream


def test_without_a_condition_a_stream_applies_to_everything():
    stream = slc.Stream([slt.Flip(axis=0, p=1)])
    assert stream.condition is None and stream.holds({"image": _img()})
    np.testing.assert_array_equal(_gray(_run(stream, image=_img()).data[0]), _img()[::-1])


@pytest.mark.parametrize("view, flipped", [("lateral", True), ("pa", False)])
def test_applies_only_when_the_label_holds(view, flipped):
    img, mask = _img(), _mask(1, 2)
    res = _run(_upside_down(LATERAL), image=img, mask=mask, labels={"view": view})
    np.testing.assert_array_equal(_gray(res.data[0]), img[::-1] if flipped else img)
    np.testing.assert_array_equal(res.data[1], mask[::-1] if flipped else mask)
    assert res.label("view") == view


@pytest.mark.parametrize(
    "op, value, label, holds",
    [
        ("eq", "pa", "pa", True),
        ("eq", "pa", "lateral", False),
        ("ne", "pa", "lateral", True),
        ("ne", "pa", "pa", False),
        ("in", ["pa", "lateral"], "lateral", True),
        ("in", ["pa", "lateral"], "skyline", False),
        ("eq", 2, 2, True),
        ("eq", 2, np.int64(2), True),
        ("eq", 2, np.array(2), True),
        ("gt", 2, 3, True),
        ("gt", 2, 2, False),
        ("ge", 2, 2, True),
        ("ge", 2, 1, False),
        ("lt", 2, 1, True),
        ("lt", 2, 2, False),
        ("le", 2, 2, True),
        ("le", 2.5, 3, False),
        ("eq", True, True, True),
        ("eq", "2", 2, False),
    ],
)
def test_every_operator(op, value, label, holds):
    stream = _upside_down({"label": "kl", "op": op, "value": value})
    assert stream.holds({"image": _img(), "labels": {"kl": label}}) is holds


def test_all_any_and_not_combine_and_nest():
    data = {"image": _img(), "masks": (_mask(1), _mask(0)), "labels": {"view": "pa", "kl": 3}}
    pa = {"label": "view", "op": "eq", "value": "pa"}
    kl4 = {"label": "kl", "op": "ge", "value": 4}
    femur = {"mask": 1, "labels": [1]}
    fibula = {"mask": 2, "labels": [1]}
    assert _upside_down({"all": [pa, femur]}).holds(data)
    assert not _upside_down({"all": [pa, kl4]}).holds(data)
    assert _upside_down({"any": [kl4, femur]}).holds(data)
    assert not _upside_down({"any": [kl4, fibula]}).holds(data)
    assert _upside_down({"not": kl4}).holds(data)
    assert _upside_down({"any": [{"all": [pa, fibula]}, {"all": [pa, {"not": kl4}]}]}).holds(data)


def test_mask_conditions_count_pixels():
    data = {"image": _img(), "mask": _mask(2, 3, 5)}
    assert _upside_down({"mask": 1, "labels": [2, 3], "min_pixels": 2}).holds(data)
    assert not _upside_down({"mask": 1, "labels": [2, 3], "min_pixels": 3}).holds(data)
    assert _upside_down({"mask": 1, "labels": [5]}).holds(data)
    assert not _upside_down({"mask": 1, "labels": [7]}).holds(data)


def test_checked_on_the_data_as_the_stream_gets_it():
    # The crop leaves the only class-1 pixel out, so the condition after it does not hold
    mask = np.zeros((6, 8), np.uint8)
    mask[0, 0] = 1
    cond = _upside_down({"mask": 1, "labels": [1]})
    res = slc.Stream([slt.Crop((4, 4), crop_mode="c"), cond])({"image": _img(), "mask": mask}, return_torch=False)
    np.testing.assert_array_equal(_gray(res.data[0]), _img()[1:5, 2:6])


def test_condition_with_n_checks_first_then_chooses():
    img = _img()
    one_of_two = slc.Stream([slt.Flip(axis=0, p=1), slt.Flip(axis=1, p=1)], n=1, condition=LATERAL)
    random.seed(0)
    seen = {_gray(_run(one_of_two, image=img, labels={"view": "lateral"}).data[0]).tobytes() for _ in range(50)}
    assert seen == {img[::-1].tobytes(), img[:, ::-1].tobytes()}
    np.testing.assert_array_equal(_gray(_run(one_of_two, image=img, labels={"view": "pa"}).data[0]), img)


def test_nested_conditions():
    inner = _upside_down({"label": "kl", "op": "ge", "value": 2})
    outer = slc.Stream([inner], condition=LATERAL)
    img = _img()
    for view, kl, flipped in (("lateral", 3, True), ("lateral", 1, False), ("pa", 3, False)):
        res = slc.Stream([slc.Stream([outer], n=1)])(
            {"image": img, "labels": {"view": view, "kl": kl}}, return_torch=False
        )
        np.testing.assert_array_equal(_gray(res.data[0]), img[::-1] if flipped else img)


def test_stream_settings_reach_the_transforms_of_a_stream_with_a_condition():
    rot = slt.Rotate(angle_range=(10, 10), p=1)
    slc.Stream([slc.Stream([rot], condition=LATERAL)], padding="r", interpolation="nearest")
    assert rot.padding[0] == "r" and rot.interpolation[0] == "nearest"


def test_draws_no_random_numbers_when_it_does_not_apply():
    random.seed(0)
    _run(slc.Stream(_orientations(), condition=LATERAL), image=_img(), labels={"view": "pa"})
    after = random.random()
    random.seed(0)
    assert random.random() == after


def test_same_seed_same_result():
    stream = slc.Stream([slc.Stream(_orientations(), condition=LATERAL)])
    data = {"image": _img(), "mask": _mask(1, 2), "labels": {"view": "lateral"}}
    outs = []
    for _ in range(2):
        random.seed(3)
        np.random.seed(3)
        outs.append(stream(data, return_torch=False).data[0].copy())
    np.testing.assert_array_equal(*outs)


def test_the_eight_orientations_of_the_lateral_views_are_all_drawn():
    stream = slc.Stream([slc.Stream(_orientations(), condition=LATERAL)])
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    random.seed(0)
    seen = {
        stream({"image": img, "labels": {"view": "lateral"}}, return_torch=False).data[0].tobytes() for _ in range(400)
    }
    assert len(seen) == 8


def test_the_positional_arguments_of_stream_are_those_of_0_3_then_the_new_ones():
    names = list(slc.Stream.__init__.__code__.co_varnames[1:13])
    assert names == [
        "transforms",
        "interpolation",
        "padding",
        "optimize_stack",
        "ignore_fast_mode",
        "shuffle",
        "in_place",
        "max_bbox_area_loss",
        "max_bbox_outside",
        "n",
        "probs",
        "condition",
    ]
    stream = slc.Stream([slt.Flip()], "nearest", "r")
    assert stream.interpolation == "nearest" and stream.padding == "r"


def test_from_dict_yaml_and_json():
    cfg = {
        "stream": {
            "transforms": [
                {
                    "stream": {
                        "transforms": [{"flip": {"axis": 0, "p": 1}}],
                        "condition": {"all": [LATERAL, {"not": {"label": "kl", "op": "lt", "value": 2}}]},
                    }
                },
                {"stream": {"transforms": [{"flip": {"axis": 1}}, {"flip": {"axis": 0}}], "n": 1}},
            ]
        }
    }
    stream = solt.from_dict(cfg)
    assert stream.transforms[0].condition["all"][0] == LATERAL and stream.transforms[1].n == 1
    assert solt.from_yaml(stream.to_yaml()).to_dict() == stream.to_dict()
    assert solt.from_json(stream.to_json()).to_dict() == stream.to_dict()


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        (dict(condition=[LATERAL]), TypeError, "must be a dict"),
        (dict(condition={}), ValueError, "exactly one of"),
        (dict(condition={"all": []}), ValueError, "at least one condition"),
        (dict(condition={"any": LATERAL}), TypeError, "list of conditions"),
        (dict(condition={"all": [LATERAL], "label": "x"}), ValueError, "exactly one of"),
        (dict(condition={"not": LATERAL, "x": 1}), ValueError, "no other keys"),
        (dict(condition={"label": "view", "op": "is", "value": "pa"}), ValueError, "op must be one of"),
        (dict(condition={"label": "view", "op": "eq"}), ValueError, "exactly the keys"),
        (dict(condition={"label": 3, "op": "eq", "value": "pa"}), TypeError, "name of a label"),
        (dict(condition={"label": "kl", "op": "gt", "value": "2"}), TypeError, "compares numbers"),
        (dict(condition={"label": "kl", "op": "gt", "value": True}), TypeError, "compares numbers"),
        (dict(condition={"label": "kl", "op": "in", "value": "pa"}), TypeError, "list of values"),
        (dict(condition={"label": "kl", "op": "in", "value": []}), ValueError, "not be empty"),
        (dict(condition={"label": "kl", "op": "eq", "value": [1]}), TypeError, "string, a number or a bool"),
        (dict(condition={"label": "kl", "op": "eq", "value": float("nan")}), ValueError, "finite"),
        (dict(condition={"mask": 1, "label": "kl"}), ValueError, "exactly one of"),
        (dict(condition={"mask": 1}), ValueError, "mask and labels"),
        (dict(condition={"mask": -1, "labels": [1]}), ValueError, "at least 0"),
        (dict(probs=[0.5, 0.5]), ValueError, "give n too"),
        (dict(n=1, shuffle=True), ValueError, "random order already"),
    ],
)
def test_bad_settings_are_refused_when_built(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        slc.Stream([slt.Flip(), slt.Flip()], **kwargs)


@pytest.mark.parametrize(
    "condition, data, exc, match",
    [
        (LATERAL, {"image": _img()}, KeyError, "needs the label 'view'"),
        (LATERAL, {"image": _img(), "labels": {"side": "L"}}, KeyError, "needs the label 'view'"),
        (LATERAL, {"image": _img(), "labels": {"view": np.array([1, 2])}}, ValueError, "single value"),
        (LATERAL, {"image": _img(), "labels": {"view": None}}, TypeError, "string, a number"),
        ({"label": "kl", "op": "gt", "value": 2}, {"image": _img(), "labels": {"kl": "3"}}, TypeError, "numbers"),
        ({"mask": 0, "labels": [1]}, {"image": _img()}, ValueError, "to be a mask"),
        ({"mask": 4, "labels": [1]}, {"image": _img()}, ValueError, "item 4"),
    ],
)
def test_bad_data_is_refused_when_checked(condition, data, exc, match):
    with pytest.raises(exc, match=match):
        _upside_down(condition).holds(data)


def test_the_removed_streams_and_flip_are_gone():
    registry = solt.utils.Serializable.registry
    for name in ("selective_stream", "conditional_stream", "conditional_flip"):
        assert name not in registry
    assert not hasattr(slc, "SelectiveStream") and not hasattr(slt, "ConditionalFlip")
    with pytest.raises(ValueError, match="registered"):
        solt.from_dict({"selective_stream": {"transforms": [], "n": 0}})

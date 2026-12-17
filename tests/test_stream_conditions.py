"""The condition of a stream, the conditions of solt.conditions, and the named labels they read: a stream applies only
to the data, for which its condition holds."""

import random

import numpy as np
import pytest

import solt
import solt.core as slc
import solt.transforms as slt
from solt.conditions import AllOf, AnyOf, Condition, LabelIn, MaskHas, NoneOf, as_condition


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


LATERAL = LabelIn("view", ["lateral"])
LATERAL_CFG = {"label_in": {"name": "view", "values": ["lateral"]}}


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


class KLAtLeast(Condition):
    """A custom condition, as a user writes one."""

    serializable_name = "test_kl_at_least"

    def __init__(self, grade):
        super().__init__()
        self.grade = grade

    def __call__(self, data):
        return data.label("kl") >= self.grade


class IsAnnotated(Condition):
    """A custom condition without parameters."""

    serializable_name = "is_annotated"

    def __call__(self, data):
        return "annotated" in data.label_names


class NotABool(Condition):
    serializable_name = "not_a_bool"

    def __call__(self, data):
        return 1


def test_without_a_condition_a_stream_applies_to_everything():
    stream = slc.Stream([slt.Flip(axis=0, p=1)])
    assert stream.condition is None and stream.holds({"image": _img()})
    np.testing.assert_array_equal(_gray(_run(stream, image=_img()).data[0]), _img()[::-1])


@pytest.mark.parametrize("view, flipped", [("lateral", True), ("pa", False)])
@pytest.mark.parametrize("condition", [LATERAL, LATERAL_CFG])
def test_applies_only_when_the_label_holds(condition, view, flipped):
    img, mask = _img(), _mask(1, 2)
    res = _run(_upside_down(condition), image=img, mask=mask, labels={"view": view})
    np.testing.assert_array_equal(_gray(res.data[0]), img[::-1] if flipped else img)
    np.testing.assert_array_equal(res.data[1], mask[::-1] if flipped else mask)
    assert res.label("view") == view


@pytest.mark.parametrize(
    "values, label, holds",
    [
        (["pa"], "pa", True),
        (["pa"], "lateral", False),
        (["pa", "lateral"], "lateral", True),
        (("pa", "lateral"), "skyline", False),
        ([2], 2, True),
        ([2], np.int64(2), True),
        ([2], np.array(2), True),
        ([np.int64(2)], 2, True),
        (np.array([1, 2]), 2, True),
        ([2.5], 2.5, True),
        ([True], True, True),
        (["2"], 2, False),
    ],
)
def test_label_in(values, label, holds):
    assert _upside_down(LabelIn("kl", values)).holds({"image": _img(), "labels": {"kl": label}}) is holds


def test_all_any_and_none_of_combine_and_nest():
    data = {"image": _img(), "masks": (_mask(1), _mask(0)), "labels": {"view": "pa", "kl": 3}}
    pa = LabelIn("view", ["pa"])
    kl4 = LabelIn("kl", [4])
    femur = MaskHas(1, [1])
    fibula = MaskHas(2, [1])
    assert AllOf([pa, femur]).holds(data_container(data))
    assert not AllOf([pa, kl4]).holds(data_container(data))
    assert AnyOf([kl4, femur]).holds(data_container(data))
    assert not AnyOf([kl4, fibula]).holds(data_container(data))
    assert NoneOf([kl4]).holds(data_container(data))
    assert not NoneOf([kl4, femur]).holds(data_container(data))
    assert _upside_down(AnyOf([AllOf([pa, fibula]), AllOf([pa, NoneOf([kl4])])])).holds(data)


def data_container(data):
    return slc.DataContainer.from_dict(data)


def test_mask_has_counts_pixels():
    data = {"image": _img(), "mask": _mask(2, 3, 5)}
    assert _upside_down(MaskHas(1, [2, 3], min_pixels=2)).holds(data)
    assert not _upside_down(MaskHas(1, [2, 3], min_pixels=3)).holds(data)
    assert _upside_down(MaskHas(1, [5])).holds(data)
    assert not _upside_down(MaskHas(1, [7])).holds(data)


def test_checked_on_the_data_as_the_stream_gets_it():
    # The crop leaves the only class-1 pixel out, so the condition after it does not hold
    mask = np.zeros((6, 8), np.uint8)
    mask[0, 0] = 1
    cond = _upside_down(MaskHas(1, [1]))
    res = slc.Stream([slt.Crop((4, 4), crop_mode="c"), cond])({"image": _img(), "mask": mask}, return_torch=False)
    np.testing.assert_array_equal(_gray(res.data[0]), _img()[1:5, 2:6])


def test_condition_with_n_checks_first_then_chooses():
    img = _img()
    one_of_two = slc.Stream([slt.Flip(axis=0, p=1), slt.Flip(axis=1, p=1)], n=1, condition=LATERAL)
    random.seed(0)
    seen = {_gray(_run(one_of_two, image=img, labels={"view": "lateral"}).data[0]).tobytes() for _ in range(50)}
    assert seen == {img[::-1].tobytes(), img[:, ::-1].tobytes()}
    np.testing.assert_array_equal(_gray(_run(one_of_two, image=img, labels={"view": "pa"}).data[0]), img)


def test_nested_streams_with_conditions():
    inner = _upside_down(KLAtLeast(2))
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


# The conditions: a registry, the forms, serialization


def test_custom_conditions():
    img = _img()
    for condition in (KLAtLeast(2), {"test_kl_at_least": {"grade": 2}}):
        stream = _upside_down(condition)
        assert isinstance(stream.condition, KLAtLeast) and stream.condition.grade == 2
        np.testing.assert_array_equal(_gray(_run(stream, image=img, labels={"kl": 3}).data[0]), img[::-1])
        np.testing.assert_array_equal(_gray(_run(stream, image=img, labels={"kl": 1}).data[0]), img)
    for condition in (IsAnnotated(), "is_annotated", {"is_annotated": None}, {"is_annotated": {}}):
        stream = _upside_down(condition)
        assert stream.holds({"image": img, "labels": {"annotated": True}})
        assert not stream.holds({"image": img, "labels": {"view": "pa"}})


def test_the_conditions_have_their_own_registry():
    assert set(Condition.registry) >= {"label_in", "mask_has", "all_of", "any_of", "none_of", "test_kl_at_least"}
    assert not set(Condition.registry) & set(solt.utils.Serializable.registry)
    with pytest.raises(ValueError, match="registered transform"):
        solt.from_dict({"label_in": {"name": "view", "values": ["pa"]}})
    with pytest.raises(ValueError, match="not a registered condition"):
        as_condition({"flip": {"axis": 0}})
    with pytest.raises(ValueError, match="unique"):

        class Other(Condition):
            serializable_name = "label_in"

    # A condition may share its name with a transform
    class Flip(Condition):
        serializable_name = "flip"

        def __call__(self, data):
            return True

    assert Condition.registry["flip"] is Flip and solt.utils.Serializable.registry["flip"] is slt.Flip
    del Condition.registry["flip"]


def test_from_dict_yaml_and_json():
    cfg = {
        "stream": {
            "transforms": [
                {
                    "stream": {
                        "transforms": [{"flip": {"axis": 0, "p": 1}}],
                        "condition": {
                            "all_of": [
                                LATERAL_CFG,
                                {"none_of": [{"test_kl_at_least": {"grade": 4}}, "is_annotated"]},
                                {"any_of": [{"mask_has": {"item": 1, "classes": [1, 2], "min_pixels": 5}}]},
                            ]
                        },
                    }
                },
                {"stream": {"transforms": [{"flip": {"axis": 1}}, {"flip": {"axis": 0}}], "n": 1}},
            ]
        }
    }
    stream = solt.from_dict(cfg)
    cond = stream.transforms[0].condition
    assert isinstance(cond, AllOf) and isinstance(cond.conditions[1].conditions[1], IsAnnotated)
    assert stream.transforms[1].n == 1 and stream.transforms[1].condition is None
    saved = stream.to_dict()["transforms"][0]["stream"]["condition"]
    assert saved == {
        "all_of": [
            LATERAL_CFG,
            {"none_of": [{"test_kl_at_least": {"grade": 4}}, {"is_annotated": {}}]},
            {"any_of": [{"mask_has": {"item": 1, "classes": [1, 2], "min_pixels": 5}}]},
        ]
    }
    assert solt.from_dict({"stream": stream.to_dict()}).to_dict() == stream.to_dict()
    assert solt.from_yaml(stream.to_yaml()).to_dict() == stream.to_dict()
    assert solt.from_json(stream.to_json()).to_dict() == stream.to_dict()
    assert as_condition({"all_of": cond.to_dict()}).to_dict() == cond.to_dict()


def test_numpy_parameters_are_stored_as_builtins():
    cond = MaskHas(np.int64(1), np.array([1, 2]), np.int32(3))
    assert cond.to_dict() == {"item": 1, "classes": [1, 2], "min_pixels": 3}
    assert all(type(v) is int for v in [cond.item, cond.min_pixels, *cond.classes])
    assert LabelIn("kl", np.array([1, 2])).to_dict() == {"name": "kl", "values": [1, 2]}


def test_repr():
    cond = AllOf([LATERAL, NoneOf([MaskHas(1, [2])])])
    assert repr(cond) == "AllOf([LabelIn(name='view', values=['lateral']), NoneOf([MaskHas(item=1, classes=[2], min_pixels=1)])])"


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        (dict(condition=[LATERAL_CFG]), TypeError, "a list is not a condition"),
        (dict(condition=3), TypeError, "a Condition, a dict or a str"),
        (dict(condition={}), ValueError, "one key"),
        (dict(condition={**LATERAL_CFG, "mask_has": {"item": 1, "classes": [1]}}), ValueError, "one key"),
        (dict(condition="lateral"), ValueError, "not a registered condition"),
        (dict(condition={"all_of": []}), ValueError, "at least one condition"),
        (dict(condition={"any_of": LATERAL_CFG}), TypeError, "any_of takes a list of conditions"),
        (dict(condition={"label_in": {"name": "view"}}), TypeError, "missing a required argument"),
        (dict(condition={"label_in": {"name": "view", "values": ["pa"], "op": "eq"}}), TypeError, "unexpected"),
        (dict(condition={"label_in": ["view", ["pa"]]}), TypeError, "must be a dict"),
        (dict(condition="label_in"), TypeError, "missing a required argument"),
        (dict(condition={"test_kl_at_least": {"level": 2}}), TypeError, "unexpected"),
        (dict(condition={"label_in": {"name": 3, "values": ["pa"]}}), TypeError, "name of a label"),
        (dict(condition={"label_in": {"name": "view", "values": "pa"}}), TypeError, "must be a list"),
        (dict(condition={"label_in": {"name": "view", "values": []}}), ValueError, "not be empty"),
        (dict(condition={"label_in": {"name": "kl", "values": [[1]]}}), TypeError, "string, a number or a bool"),
        (dict(condition={"label_in": {"name": "kl", "values": [float("nan")]}}), ValueError, "finite"),
        (dict(condition={"mask_has": {"item": 1}}), TypeError, "missing a required argument"),
        (dict(condition={"mask_has": {"item": -1, "classes": [1]}}), ValueError, "at least 0"),
        (dict(condition={"mask_has": {"item": 1.0, "classes": [1]}}), TypeError, "integer"),
        (dict(condition={"mask_has": {"item": 1, "classes": [1], "min_pixels": 0}}), ValueError, "at least 1"),
        (dict(condition={"mask_has": {"item": 1, "classes": [True]}}), TypeError, "integer"),
        (dict(condition={"none_of": [{"label_in": {"name": "view"}}]}), TypeError, "NoneOf: the condition"),
        (dict(probs=[0.5, 0.5]), ValueError, "give n too"),
        (dict(n=1, shuffle=True), ValueError, "random order already"),
    ],
)
def test_bad_settings_are_refused_when_built(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        slc.Stream([slt.Flip(), slt.Flip()], **kwargs)


def test_a_combination_takes_a_list():
    with pytest.raises(TypeError, match="list of conditions"):
        AllOf(LATERAL)


@pytest.mark.parametrize(
    "condition, data, exc, match",
    [
        (LATERAL, {"image": _img()}, KeyError, "no label named 'view'"),
        (LATERAL, {"image": _img(), "labels": {"side": "L"}}, KeyError, "no label named 'view'"),
        (LATERAL, {"image": _img(), "labels": {"view": np.array([1, 2])}}, ValueError, "single value"),
        (LATERAL, {"image": _img(), "labels": {"view": None}}, TypeError, "string, a number"),
        (MaskHas(0, [1]), {"image": _img()}, ValueError, "must be a mask"),
        (MaskHas(4, [1]), {"image": _img()}, ValueError, "item 4"),
        (NotABool(), {"image": _img()}, TypeError, "must return a bool"),
        (AnyOf([NotABool()]), {"image": _img()}, TypeError, "AnyOf: the condition NotABool must return a bool"),
    ],
)
def test_bad_data_is_refused_when_checked(condition, data, exc, match):
    with pytest.raises(exc, match=match):
        _upside_down(condition).holds(data)


def test_a_condition_must_implement_call():
    class Unfinished(Condition):
        pass

    with pytest.raises(NotImplementedError, match="__call__"):
        _upside_down(Unfinished()).holds({"image": _img()})


def test_the_removed_streams_and_flip_are_gone():
    registry = solt.utils.Serializable.registry
    for name in ("selective_stream", "conditional_stream", "conditional_flip"):
        assert name not in registry
    assert not hasattr(slc, "SelectiveStream") and not hasattr(slt, "ConditionalFlip")
    with pytest.raises(ValueError, match="registered"):
        solt.from_dict({"selective_stream": {"transforms": [], "n": 0}})


def test_a_condition_with_keyword_arguments_takes_any_parameters():
    class AnyLabelIs(Condition):
        serializable_name = "test_any_label_is"

        def __init__(self, **labels):
            super().__init__()
            self.labels = labels

        def __call__(self, data):
            return any(data.label(k) == v for k, v in self.labels.items())

    stream = _upside_down({"test_any_label_is": {"view": "lateral", "side": "L"}})
    assert stream.holds({"image": _img(), "labels": {"view": "pa", "side": "L"}})
    assert not stream.holds({"image": _img(), "labels": {"view": "pa", "side": "R"}})


def test_values_must_be_a_flat_list():
    with pytest.raises(TypeError, match="an array of the shape"):
        LabelIn("kl", np.array([[1, 2]]))


def test_a_label_name_given_to_the_container_must_be_a_str():
    with pytest.raises(TypeError, match="non-empty str"):
        slc.DataContainer((_img(), 1), "IL", {1: {"name": 3}})


def test_named_and_several_unnamed_labels_cannot_both_be_returned():
    dc = slc.DataContainer((_img(), 1, 2, 3), "ILLL", {1: {"name": "view"}})
    with pytest.raises(ValueError, match="cannot both be returned"):
        dc.to_torch(as_dict=True)

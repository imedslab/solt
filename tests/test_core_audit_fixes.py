"""Tests of the audited bugs of the core: registry, stream arguments, bounding box filtering, data validation."""

import json
import math

import numpy as np
import pytest
import torch

import solt.core as slc
import solt.transforms as slt
import solt.utils as slu
from solt.constants import ALLOWED_INTERPOLATIONS, ALLOWED_PADDINGS


def img(h=20, w=24, c=3):
    return np.full((h, w, c), 100, dtype=np.uint8)


def _check(excinfo, *parts):
    message = str(excinfo.value)
    for part in parts:
        assert part in message, f"{part!r} not in {message!r}"


# ---------------------------------------------------------------------------------------------------------- 1. Registry


def test_subclass_without_own_name_does_not_replace_the_registry():
    class MyFlip(slt.Flip):
        pass

    assert slu.Serializable.registry["flip"] is slt.Flip
    MyFlip(p=1)
    assert slu.Serializable.registry["flip"] is slt.Flip
    restored = slu.from_dict({"stream": slc.Stream([MyFlip(p=1)]).to_dict()})
    assert type(restored.transforms[0]) is slt.Flip


def test_instantiation_does_not_register_the_class():
    class Unnamed(slt.Flip):
        serializable_name = "audit_unnamed_for_init"

    del slu.Serializable.registry["audit_unnamed_for_init"]
    Unnamed(p=1)
    assert "audit_unnamed_for_init" not in slu.Serializable.registry


def test_subclass_with_own_name_is_registered():
    class Named(slt.Flip):
        serializable_name = "audit_named_flip"

    assert slu.Serializable.registry["audit_named_flip"] is Named
    del slu.Serializable.registry["audit_named_flip"]


def test_two_classes_with_the_same_name_raise():
    with pytest.raises(ValueError) as e:

        class Hijack(slt.Flip):
            serializable_name = "flip"

    _check(e, "flip", "Flip")
    assert slu.Serializable.registry["flip"] is slt.Flip


def test_two_streams_with_the_same_name_raise():
    with pytest.raises(ValueError) as e:

        class MyStream(slc.Stream):
            serializable_name = "stream"

    _check(e, "stream")
    assert slu.Serializable.registry["stream"] is slc.Stream


def test_stream_subclass_without_name_serializes_as_parent():
    class MyStream(slc.Stream):
        pass

    assert slu.Serializable.registry["stream"] is slc.Stream
    restored = slu.from_json(MyStream([slt.Flip(p=1)]).to_json())
    assert type(restored) is slc.Stream


# ---------------------------------------------------------------------------------------- 2. Bounding box tolerance


def test_no_loss_boxes_are_kept_with_zero_limits_after_fused_scale_and_rotation():
    stream = slc.Stream(
        [slt.Scale(range_x=(1, 1), range_y=(1, 1), p=1), slt.Rotate90(k=1, p=1)],
        optimize_stack=True,
        max_bbox_outside=0.0,
        max_bbox_area_loss=0.0,
    )
    boxes = slc.BoundingBoxes([[0, 0, 67, 24]], 24, 67, labels=[3])
    res = stream({"image": img(24, 67), "bboxes": boxes}, return_torch=False)
    assert len(res.data[1]) == 1
    assert res.data[1].labels.tolist() == [3]


def test_no_loss_boxes_are_kept_with_zero_limits_after_resize():
    stream = slc.Stream([slt.Resize((111, 50))], max_bbox_outside=0.0, max_bbox_area_loss=0.0)
    boxes = slc.BoundingBoxes([[0, 0, 22, 20]], 20, 22)
    res = stream({"image": img(20, 22), "bboxes": boxes}, return_torch=False)
    assert len(res.data[1]) == 1


def test_boxes_which_really_exceed_zero_limits_are_dropped():
    shift = slt.Translate(range_x=(10, 10), range_y=(0, 0), p=1)
    # The first box is moved partly out of the image
    boxes = slc.BoundingBoxes([[20, 0, 40, 20], [0, 0, 10, 10]], 40, 40, labels=[1, 2])
    res = slc.Stream([shift], max_bbox_outside=0.0)({"image": img(40, 40), "bboxes": boxes}, return_torch=False)
    assert res.data[1].labels.tolist() == [2]


def test_boxes_which_really_lose_area_are_dropped_with_zero_limit():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20]], 40, 40)
    scale = slt.Scale(range_x=(0.9, 0.9), range_y=(0.9, 0.9), p=1)
    res = slc.Stream([scale], max_bbox_area_loss=0.0)({"image": img(40, 40), "bboxes": boxes}, return_torch=False)
    assert len(res.data[1]) == 0


# ------------------------------------------------------------------------------- 3. Stream interpolation and padding


@pytest.mark.parametrize("value", ["a", "r2"])
def test_stream_interpolation_value_is_validated(value):
    with pytest.raises(ValueError) as e:
        slc.Stream([slt.Resize(5)], interpolation=value)
    _check(e, "interpolation", repr(value))


@pytest.mark.parametrize("value", [1, ("nearest", "strict"), 2.5])
def test_stream_interpolation_type_is_validated(value):
    with pytest.raises(TypeError) as e:
        slc.Stream([slt.Resize(5)], interpolation=value)
    _check(e, "interpolation", repr(value))


def test_stream_padding_is_validated():
    with pytest.raises(ValueError) as e:
        slc.Stream([slt.Pad(5)], padding="q")
    _check(e, "padding", "'q'")
    with pytest.raises(TypeError) as e:
        slc.Stream([slt.Pad(5)], padding=3)
    _check(e, "padding", "3")


def test_stream_reset_interpolation_and_padding_are_validated():
    stream = slc.Stream([slt.Resize(5)])
    with pytest.raises(ValueError) as e:
        stream.reset_interpolation("a")
    _check(e, "interpolation", "'a'")
    with pytest.raises(TypeError) as e:
        stream.reset_padding(1)
    _check(e, "padding", "1")
    with pytest.raises(ValueError) as e:
        stream.reset_padding("x")
    _check(e, "padding", "'x'")
    # The failed calls did not change anything
    assert stream.interpolation is None and stream.padding is None


def test_valid_stream_modes_are_still_accepted():
    for mode in ALLOWED_INTERPOLATIONS:
        assert slc.Stream([slt.Resize(5)], interpolation=mode).interpolation == mode
    for mode in ALLOWED_PADDINGS:
        assert slc.Stream([slt.Pad(5)], padding=mode).padding == mode


@pytest.mark.parametrize("trf", [lambda **k: slt.Rotate(**k), lambda **k: slt.Pad(5, **k)])
def test_wrong_type_of_transform_padding_is_a_type_error(trf):
    with pytest.raises(TypeError) as e:
        trf(padding=1)
    _check(e, "padding", "1")


def test_wrong_type_of_transform_interpolation_is_a_type_error():
    with pytest.raises(TypeError) as e:
        slt.Resize(5, interpolation=1.5)
    _check(e, "interpolation", "1.5")


def test_validate_parameter_wrong_type_is_a_type_error():
    with pytest.raises(TypeError) as e:
        slu.validate_parameter(5, {"a"}, "a", name="mode")
    _check(e, "mode", "5")


# ---------------------------------------------------------------------------------------------- 4. Stream arguments


def test_stream_accepts_a_generator():
    stream = slc.Stream(t for t in [slt.Flip(p=1), slt.Flip(p=1, axis=0)])
    assert len(stream.transforms) == 2
    assert isinstance(stream.transforms, list)
    assert len(slc.Stream(tuple([slt.Flip(p=1)])).transforms) == 1


@pytest.mark.parametrize("value", [3, "flip", slt.Flip(p=1)])
def test_stream_transforms_wrong_type(value):
    with pytest.raises(TypeError) as e:
        slc.Stream(transforms=value)
    _check(e, "transforms")


def test_selective_stream_probs_wrong_type():
    with pytest.raises(TypeError) as e:
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], probs=0.5)
    _check(e, "probs", "0.5")
    with pytest.raises(TypeError) as e:
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], probs=["a", "b"])
    _check(e, "probs", "'a'")


def test_from_dict_transforms_none():
    with pytest.raises(TypeError) as e:
        slu.from_dict({"stream": {"transforms": None}})
    _check(e, "transforms", "None")


def test_from_dict_arguments_not_a_dict():
    with pytest.raises(TypeError) as e:
        slu.from_dict({"flip": None})
    _check(e, "flip", "None")


@pytest.mark.parametrize("name", ["optimize_stack", "shuffle", "in_place", "ignore_fast_mode"])
@pytest.mark.parametrize("value", ["no", 1, None])
def test_stream_flags_must_be_bool(name, value):
    with pytest.raises(TypeError) as e:
        slc.Stream([slt.Flip(p=1)], **{name: value})
    _check(e, name, repr(value))


@pytest.mark.parametrize("name", ["optimize_stack", "in_place", "ignore_fast_mode"])
def test_selective_stream_flags_must_be_bool(name):
    with pytest.raises(TypeError) as e:
        slc.SelectiveStream([slt.Flip(p=1)], **{name: "no"})
    _check(e, name, "'no'")


def test_selective_stream_n_bool():
    with pytest.raises(TypeError) as e:
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], n=True)
    _check(e, "n", "True")
    with pytest.raises(TypeError):
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], n=(1, True))


@pytest.mark.parametrize(
    "probs, exc, part",
    [
        ([0, 0], ValueError, "sum"),
        ([-1, 2], ValueError, "-1"),
        ([float("nan"), 1], ValueError, "nan"),
        ([float("inf"), 1], ValueError, "inf"),
        ([1, 2, 3], ValueError, "3"),
        ([0, 1], ValueError, "non-zero"),
    ],
)
def test_selective_stream_probs_are_validated_at_construction(probs, exc, part):
    with pytest.raises(exc) as e:
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], n=2, probs=probs)
    _check(e, "probs", part)


def test_selective_stream_unnormalized_probs_work():
    stream = slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1, axis=0)], n=1, probs=[2, 2])
    stream({"image": img()}, return_torch=False)
    assert stream.probs == [2, 2]
    assert slu.from_dict({"selective_stream": stream.to_dict()}).probs == [2, 2]


def test_selective_stream_numpy_probs_serialize():
    stream = slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1, axis=0)], n=1, probs=np.array([0.3, 0.7]))
    assert json.loads(stream.to_json())["selective_stream"]["probs"] == [0.3, 0.7]


# ----------------------------------------------------------------------------------------- 6. DataContainer content


@pytest.mark.parametrize("key", ["images", "masks", "distance_maps", "keypoints_array", "bboxes_array"])
def test_from_dict_plural_keys_must_be_lists_or_tuples(key):
    with pytest.raises(TypeError) as e:
        slc.DataContainer.from_dict({key: np.zeros((4, 4, 3), dtype=np.uint8)})
    _check(e, key, "ndarray")


def test_from_dict_plural_keys_accept_lists_and_tuples():
    res = slc.DataContainer.from_dict({"images": [img(), img()], "masks": (img(c=1), img(c=1))})
    assert res.data_format == "IIMM"


@pytest.mark.parametrize("value", ["abc", 5, None])
def test_from_dict_labels_wrong_type(value):
    with pytest.raises(TypeError) as e:
        slc.DataContainer.from_dict({"image": img(), "labels": value})
    _check(e, "labels", type(value).__name__)


def test_from_dict_labels_accepts_list_tuple_and_array():
    for labels in ([1, 2], (1, 2), np.array([1, 2])):
        assert slc.DataContainer.from_dict({"image": img(), "labels": labels}).data_format == "ILL"


def test_keypoints_item_must_be_keypoints():
    boxes = slc.BoundingBoxes([[0, 0, 5, 5]], 20, 24)
    with pytest.raises(TypeError) as e:
        slc.DataContainer((img(), boxes), "IP")
    _check(e, "keypoints", "BoundingBoxes")
    with pytest.raises(TypeError) as e:
        slc.DataContainer((img(), np.zeros((3, 2))), "IP")
    _check(e, "keypoints", "ndarray")
    with pytest.raises(TypeError) as e:
        slc.DataContainer((img(), [[1, 2]]), "IP")
    _check(e, "keypoints", "list")


def test_keypoints_item_without_data():
    with pytest.raises(ValueError) as e:
        slc.DataContainer((img(), slc.Keypoints(None, 20, 24)), "IP")
    _check(e, "keypoints", "None")


@pytest.mark.parametrize(
    "pts, shape",
    [
        (np.zeros(4), "(4,)"),
        (np.zeros((3, 1)), "(3, 1)"),
        (np.zeros((3, 3)), "(3, 3)"),
        (np.zeros((2, 3, 2)), "(2, 3, 2)"),
        (np.zeros((0,)), "(0,)"),
    ],
)
def test_keypoints_shape_is_validated(pts, shape):
    with pytest.raises(ValueError) as e:
        slc.Keypoints(pts, 10, 10)
    _check(e, "Keypoints", shape)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_keypoints_must_be_finite(bad):
    with pytest.raises(ValueError) as e:
        slc.Keypoints(np.array([[1.0, bad]]), 10, 10)
    _check(e, "Keypoints", str(bad))


def test_keypoints_must_be_numeric_array():
    with pytest.raises(TypeError) as e:
        slc.Keypoints([[1, 2]], 10, 10)
    _check(e, "Keypoints", "list")
    with pytest.raises(TypeError) as e:
        slc.Keypoints(np.array([["a", "b"]]), 10, 10)
    _check(e, "Keypoints", "<U1")


def test_keypoints_valid_inputs():
    assert slc.Keypoints(np.zeros((0, 2)), 10, 10).data.shape == (0, 2)
    assert slc.Keypoints(np.array([[1, 2]]), 10, 10).data.dtype == np.int64
    assert slc.Keypoints().data is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_bounding_boxes_must_be_finite(bad):
    with pytest.raises(ValueError) as e:
        slc.BoundingBoxes([[0, 0, bad, 5]], 10, 10)
    _check(e, "BoundingBoxes", str(bad))
    with pytest.raises(ValueError) as e:
        slc.BoundingBoxes([[0, 0, 4, 5]], 10, 10, unclipped=[[0, 0, bad, 5]])
    _check(e, "BoundingBoxes", str(bad))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_bounding_boxes_frame_must_be_finite(bad):
    with pytest.raises(ValueError) as e:
        slc.BoundingBoxes([[0, 0, 4, 5]], bad, 10)
    _check(e, "BoundingBoxes", str(bad))
    with pytest.raises(ValueError) as e:
        slc.BoundingBoxes([[0, 0, 4, 5]], 10, bad)
    _check(e, "BoundingBoxes", str(bad))


# ----------------------------------------------------------------------------------------------- 7. Range validators


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), np.float32("nan")])
def test_range_validator_rejects_non_finite(bad):
    for parameter in [(bad, 1), (0, bad), (bad, bad)]:
        with pytest.raises(ValueError) as e:
            slu.validate_numeric_range_parameter(parameter, (0, 1), name="angle_range")
        _check(e, "angle_range", str(float(bad)))


def test_range_validator_finite_values_unchanged():
    assert slu.validate_numeric_range_parameter((-1, 2.5), (0, 1), name="x") == (-1, 2.5)
    assert slu.validate_numeric_range_parameter((np.float32(1), np.int64(2)), (0, 1)) == (1.0, 2)
    assert slu.validate_numeric_range_parameter(None, (0, 1)) == (0, 1)


@pytest.mark.parametrize("p", ["a", True, False, [0.5], 1j, (0.5,)])
def test_transform_p_wrong_type(p):
    with pytest.raises(TypeError) as e:
        slt.Flip(p=p)
    _check(e, "Flip", "p", repr(p))


def test_transform_p_numpy_numbers_and_ranges():
    assert slt.Flip(p=np.float32(0.25)).p == 0.25
    assert slt.Flip(p=np.int64(1)).p == 1
    assert type(slt.Flip(p=np.int64(1)).p) is int
    with pytest.raises(ValueError):
        slt.Flip(p=1.5)
    with pytest.raises(ValueError) as e:
        slt.Flip(p=float("nan"))
    _check(e, "p", "nan")


# ------------------------------------------------------------------------------------------- 8. from_json and mean/std


def test_from_json_file_without_json_extension(tmp_path):
    stream = slc.Stream([slt.Flip(p=1)])
    path = tmp_path / "pipeline.txt"
    path.write_text(stream.to_json())
    assert isinstance(slu.from_json(str(path)), slc.Stream)
    assert isinstance(slu.from_json(path), slc.Stream)
    json_path = tmp_path / "p.json"
    stream.to_json(json_path)
    assert isinstance(slu.from_json(json_path), slc.Stream)


def test_from_json_invalid_string_and_missing_file(tmp_path):
    with pytest.raises(ValueError) as e:
        slu.from_json(str(tmp_path / "missing.txt"))
    _check(e, "from_json", "missing.txt", "JSON", "file")
    with pytest.raises(ValueError) as e:
        slu.from_json("{not json")
    _check(e, "from_json", "{not json")
    with pytest.raises(FileNotFoundError):
        slu.from_json(str(tmp_path / "missing.json"))


def test_from_json_long_invalid_string_is_shortened():
    with pytest.raises(ValueError) as e:
        slu.from_json("x" * 5000)
    assert len(str(e.value)) < 500


def _normalized(**kwargs):
    stream = slc.Stream([slt.Flip(p=0)])
    return stream({"image": img(c=3)}, **kwargs)


def test_mean_std_wrong_tensor_shape():
    with pytest.raises(ValueError) as e:
        _normalized(mean=torch.zeros(3, 1), std=(1, 1, 1))
    _check(e, "mean", "(3, 1)")
    with pytest.raises(ValueError) as e:
        _normalized(mean=(0, 0, 0), std=torch.ones(3, 2, 1))
    _check(e, "std", "(3, 2, 1)")


def test_mean_std_non_numeric():
    with pytest.raises(TypeError) as e:
        _normalized(mean=("a", "b", "c"), std=(1, 1, 1))
    _check(e, "mean", "'a'")
    with pytest.raises(TypeError) as e:
        _normalized(mean=(0, 0, 0), std=np.array(["a", "b", "c"]))
    _check(e, "std", "<U1")


def test_mean_float64_tensor_names_the_dtype():
    with pytest.raises(TypeError) as e:
        _normalized(mean=torch.zeros(3, dtype=torch.float64), std=(1, 1, 1))
    _check(e, "mean", "torch.float64")


def test_mean_std_valid_inputs_still_work():
    for mean in [(0, 0, 0), [0, 0, 0], np.zeros(3), torch.zeros(3), torch.zeros(3, 1, 1)]:
        res = _normalized(mean=mean, std=(1, 1, 1))
        assert torch.allclose(res["image"], torch.full((3, 20, 24), 100 / 255))


# ------------------------------------------------------------------------------------ 9. Single transform and torch


def test_single_transform_with_return_torch_filters_boxes_like_a_stream():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20], [0, 30, 8, 38]], 40, 40, labels=[1, 2])
    data = {"image": img(40, 40), "bboxes": boxes}
    shift = slt.Translate(range_x=(35, 35), range_y=(0, 0), p=1)
    res = shift(data, return_torch=True)
    # The first box is shifted by 35 pixels, so that 75% of it are outside of the image
    assert res["bboxes"]["labels"].tolist() == [2]
    stream_res = slc.Stream([shift])(data)
    assert res["bboxes"]["boxes"].tolist() == stream_res["bboxes"]["boxes"].tolist()
    assert res["bboxes"]["labels"].tolist() == stream_res["bboxes"]["labels"].tolist()


def test_single_transform_with_return_torch_drops_zero_area_boxes():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20]], 40, 40, labels=[1])
    res = slt.Translate(range_x=(39, 39), range_y=(0, 0), p=1)({"image": img(40, 40), "bboxes": boxes}, return_torch=True)
    assert len(res["bboxes"]["boxes"]) == 0


def test_single_transform_without_torch_keeps_clipped_boxes():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20]], 40, 40, labels=[1])
    res = slt.Translate(range_x=(39, 39), range_y=(0, 0), p=1)({"image": img(40, 40), "bboxes": boxes})
    assert len(res.data[1]) == 1


def test_unused_single_transform_keeps_boxes_with_return_torch():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20]], 40, 40, labels=[1])
    res = slt.Flip(p=0)({"image": img(40, 40), "bboxes": boxes}, return_torch=True)
    assert res["bboxes"]["labels"].tolist() == [1]


def test_data_container_filter_bboxes_method():
    boxes = slc.BoundingBoxes([[0, 0, 20, 20]], 40, 40, labels=[1])
    dc = slc.DataContainer((img(40, 40), boxes), "IB")
    assert len(dc.filter_bboxes([boxes]).data[1]) == 1


# ------------------------------------------------------------------------------------------------ 10. Documentation


def test_documented_behaviour_is_in_the_docstrings():
    assert "must belong to one" in slc.Stream.__doc__
    assert "torch.manual_seed" in slc.Stream.__doc__
    assert "torch.manual_seed" in slc.DataContainer.__doc__
    assert "spawn" in slc.Stream.__doc__
    assert "float32" in slc.DataContainer.to_torch.__doc__
    assert "data_indices" in slc.DataContainer.to_torch.__doc__ or "data_indices" in slc.BaseTransform.__doc__
    assert "parent" in slu.Serializable.__doc__
    assert "MatrixTransform" in slc.Stream.__doc__


def test_constants_docs():
    import solt.constants as sc

    for name in sc.__all__:
        assert f".. data:: {name}" in sc.__doc__, name
    assert "area" in sc.__doc__ and "lanczos" in sc.__doc__ and "'mo'" in sc.__doc__
    assert "DataCantainer" not in sc.__doc__


def test_docstring_references_exist():
    import importlib
    import inspect
    import re

    import solt.constants
    import solt.utils

    pattern = re.compile(r"``?(solt(?:\.\w+)+)``?")
    modules = [slc._core, slc._data, slc._base_transforms, slc._annotations, slu._utils, solt.constants]
    problems = []
    for module in modules:
        objects = [module] + [o for _, o in inspect.getmembers(module) if getattr(o, "__module__", None) == module.__name__]
        for obj in list(objects):
            if inspect.isclass(obj):
                objects.extend(o for _, o in inspect.getmembers(obj) if inspect.isfunction(o))
        for obj in objects:
            for ref in pattern.findall(inspect.getdoc(obj) or ""):
                parts = ref.split(".")
                target = None
                for i in range(len(parts), 0, -1):
                    try:
                        target = importlib.import_module(".".join(parts[:i]))
                    except ImportError:
                        continue
                    for attr in parts[i:]:
                        target = getattr(target, attr, None)
                        if target is None:
                            break
                    break
                if target is None:
                    problems.append((getattr(obj, "__qualname__", obj), ref))
    assert not problems, problems


def _define_named_class():
    class Reloadable(slt.Flip):
        serializable_name = "audit_reloadable"

    return Reloadable


def test_same_class_defined_again_replaces_the_registered_one():
    first = _define_named_class()
    second = _define_named_class()
    assert first is not second
    assert slu.Serializable.registry["audit_reloadable"] is second
    del slu.Serializable.registry["audit_reloadable"]


def test_selective_stream_probs_other_checks():
    with pytest.raises(TypeError):
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], probs=np.zeros((2, 2)))
    with pytest.raises(TypeError):
        slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], probs=[True, 1])
    with pytest.raises(TypeError):
        slc.Stream(transforms=[1])
    stream = slc.SelectiveStream([slt.Flip(p=1), slt.Flip(p=1)], n=1, probs=(1, 3))
    stream({"image": img()}, return_torch=False)
    with pytest.raises(TypeError):
        slc.Stream([slt.Flip(p=1)]).reset_ignore_fast_mode("x")
    with pytest.raises(TypeError):
        slc.DataContainer.from_dict({"image": img(), "labels": np.array(1)})
    with pytest.raises(ValueError):
        slu.from_json("a\0b")
    with pytest.raises(ValueError):
        _normalized(mean=(0, 0), std=(1, 1, 1))
    with pytest.raises(ValueError):
        _normalized(mean=np.zeros(2), std=(1, 1, 1))
    with pytest.raises(TypeError):
        _normalized(mean=5, std=(1, 1, 1))

"""Messages of the errors of the matrix and spatial transforms: the class, the argument and the received value."""

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt


def _kpts():
    return slc.Keypoints(np.array([[1.0, 1.0]]), 8, 8)


def _apply(trf, data):
    return trf(data, return_torch=False)


INVALID_ARGUMENTS = [
    (lambda: slt.Rotate90(k="a"), TypeError, ["Rotate90", "k", "'a'", "int"]),
    (lambda: slt.Rotate90(k=1.5), TypeError, ["Rotate90", "k", "1.5", "float"]),
    (lambda: slt.Projection(affine_transforms=1), TypeError, ["Projection", "affine_transforms", "Stream", "int"]),
    (
        lambda: slt.Projection(affine_transforms=slc.Stream([slt.Flip()])),
        TypeError,
        ["Projection", "affine_transforms", "MatrixTransform", "Flip"],
    ),
    (lambda: slt.Flip(axis=2), ValueError, ["Flip", "axis", "-1, 0, 1", "2"]),
    (lambda: slt.Pad(pad_to="a"), TypeError, ["Pad", "pad_to", "'a'", "str"]),
    (lambda: slt.Resize(resize_to="a"), TypeError, ["Resize", "resize_to", "'a'", "str"]),
    (lambda: slt.Crop(crop_to="a"), TypeError, ["Crop", "crop_to", "'a'", "str"]),
    (lambda: slt.Crop(crop_to=(1.5, 2)), TypeError, ["Crop", "crop_to", "(1.5, 2)", "int"]),
    (lambda: slt.Crop(crop_to=4, crop_mode="x"), ValueError, ["Crop", "crop_mode", "'x'"]),
    (lambda: slt.RandomResizedCrop(resize_to="a"), TypeError, ["RandomResizedCrop", "resize_to", "'a'", "str"]),
    (lambda: slt.RandomResizedCrop(resize_to=(1.5, 2)), TypeError, ["RandomResizedCrop", "resize_to", "(1.5, 2)"]),
    (lambda: slt.RandomResizedCrop(resize_to=4, ratio=(0, 1)), ValueError, ["RandomResizedCrop", "ratio", "(0, 1)"]),
]


@pytest.mark.parametrize("factory, exception, parts", INVALID_ARGUMENTS)
def test_invalid_arguments_name_the_class_the_argument_and_the_value(factory, exception, parts):
    with pytest.raises(exception) as info:
        factory()
    for part in parts:
        assert part in str(info.value)


def test_crop_which_is_larger_than_the_image_names_the_sizes():
    with pytest.raises(ValueError) as info:
        _apply(slt.Crop(crop_to=(20, 30)), {"image": np.zeros((8, 10, 1), np.uint8)})
    for part in ("Crop", "crop_to", "(20, 30)", "(10, 8)"):
        assert part in str(info.value)


@pytest.mark.parametrize(
    "trf, name",
    [(slt.Rotate(angle_range=(30, 30), p=1, padding="r"), "Rotate"), (slt.Pad(12, padding="r"), "Pad")],
)
def test_reflective_padding_of_keypoints_names_the_transform_and_the_padding(trf, name):
    with pytest.raises(ValueError) as info:
        _apply(trf, {"keypoints": _kpts()})
    for part in (name, "padding", "'r'"):
        assert part in str(info.value)


@pytest.mark.parametrize(
    "trf_factory, dtype, name",
    [
        (lambda: slt.Rotate(angle_range=(30, 30), p=1, interpolation="bilinear"), np.int8, "Rotate"),
        (lambda: slt.Rotate(angle_range=(30, 30), p=1, interpolation="nearest"), np.uint32, "Rotate"),
        (lambda: slt.Rotate(angle_range=(30, 30), p=1, interpolation="bicubic"), np.uint64, "Rotate"),
        (lambda: slt.Resize((6, 6)), np.int64, "Resize"),
        (lambda: slt.Pad(12), np.uint32, "Pad"),
    ],
)
def test_unsupported_dtypes_name_the_transform_dtype_interpolation_and_padding(trf_factory, dtype, name):
    trf = trf_factory()
    with pytest.raises(TypeError) as info:
        _apply(trf, {"image": np.ones((8, 8, 1), dtype)})
    msg = str(info.value)
    for part in (name, np.dtype(dtype).name, "uint8", "float32"):
        assert part in msg
    if name == "Rotate":
        assert trf.interpolation[0] in msg and "padding" in msg and "z" in msg

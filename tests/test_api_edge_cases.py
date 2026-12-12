"""Values and types, which come naturally from NumPy, PyTorch or a file system, must be handled by the public API."""

import inspect
import pathlib
import random

import numpy as np
import pytest
import torch

import solt.core as slc
import solt.transforms as slt
import solt.utils as slu

from .utils import ConditionalFlip


def _rgb(height=16, width=20, dtype=np.uint8):
    return (np.arange(height * width * 3) * 7 % 256).reshape((height, width, 3)).astype(dtype)


def _data(channels=3):
    img = _rgb()[:, :, :channels].copy()
    mask = (img[:, :, 0] > 128).astype(np.uint8)
    kpts = slc.Keypoints(np.array([[1.0, 2.0], [10.0, 7.0], [18.0, 14.0]]), 16, 20)
    return slc.DataContainer((img, mask, kpts), "IMP")


def _assert_same_data(actual, expected):
    assert actual.data_format == expected.data_format
    for item, expected_item in zip(actual.data, expected.data):
        if isinstance(expected_item, slc.Keypoints):
            assert (item.height, item.width) == (expected_item.height, expected_item.width)
            np.testing.assert_array_equal(item.data, expected_item.data)
        else:
            assert item.dtype == expected_item.dtype
            assert item.shape == expected_item.shape
            np.testing.assert_array_equal(item, expected_item)


# --- NumPy numbers as arguments -----------------------------------------------------------------------------------


def _two_flips():
    return [slt.Flip(p=1, axis=0), slt.Flip(p=1, axis=1)]


# Class, the argument under test, its value with Python numbers and the other arguments
NUMERIC_ARGUMENTS = [
    (slt.Flip, "p", 0.5, {}),
    (slt.Flip, "p", 1, {}),
    (slt.Flip, "axis", 0, dict(p=1)),
    (slt.Flip, "data_indices", (0, 1), dict(p=1)),
    (slt.Pad, "pad_to", 24, {}),
    (slt.Pad, "pad_to", (24, 22), {}),
    (slt.Resize, "resize_to", 12, {}),
    (slt.Resize, "resize_to", 12, dict(keep_ar=True)),
    (slt.Resize, "resize_to", 12, dict(keep_ar=True, height_first=False)),
    (slt.Resize, "resize_to", (12, 10), {}),
    (slt.Crop, "crop_to", 8, dict(crop_mode="r")),
    (slt.Crop, "crop_to", (8, 6), dict(crop_mode="r")),
    (slt.RandomResizedCrop, "resize_to", 8, {}),
    (slt.RandomResizedCrop, "resize_to", (8, 6), {}),
    (slt.RandomResizedCrop, "scale", (0.25, 0.75), dict(resize_to=8)),
    (slt.RandomResizedCrop, "ratio", (0.5, 1.5), dict(resize_to=8)),
    (slt.RandomResizedCrop, "ratio", (1, 2), dict(resize_to=8)),
    (slt.Rotate, "angle_range", 30, dict(p=1)),
    (slt.Rotate, "angle_range", 30.5, dict(p=1)),
    (slt.Rotate, "angle_range", (-10, 30), dict(p=1)),
    (slt.Rotate, "angle_range", (-10.5, 30.5), dict(p=1)),
    (slt.Rotate, "p", 0.5, dict(angle_range=30)),
    (slt.Rotate90, "k", 1, dict(p=1)),
    (slt.Rotate90, "k", -1, dict(p=1)),
    (slt.Rotate90, "p", 0.5, dict(k=1)),
    (slt.Shear, "range_x", 1, dict(p=1)),
    (slt.Shear, "range_x", 0.25, dict(p=1)),
    (slt.Shear, "range_y", 1, dict(p=1)),
    (slt.Shear, "range_y", 0.25, dict(p=1)),
    (slt.Shear, "range_x", (-0.5, 0.25), dict(p=1)),
    (slt.Scale, "range_x", 2, dict(p=1)),
    (slt.Scale, "range_x", 1.5, dict(p=1)),
    (slt.Scale, "range_y", 2, dict(p=1, same=False)),
    (slt.Scale, "range_y", 0.5, dict(p=1, same=False)),
    (slt.Scale, "range_x", (1, 2), dict(p=1)),
    (slt.Translate, "range_x", 3, dict(p=1)),
    (slt.Translate, "range_x", 2.5, dict(p=1)),
    (slt.Translate, "range_y", 3, dict(p=1)),
    (slt.Translate, "range_y", 2.5, dict(p=1)),
    (slt.Translate, "range_y", (-1, 3), dict(p=1)),
    (slt.Projection, "v_range", (0.0, 0.0009765625), dict(p=1)),
    (slt.Noise, "gain_range", 0.5, dict(p=1)),
    (slt.Noise, "gain_range", (0.25, 0.5), dict(p=1)),
    (slt.GammaCorrection, "gamma_range", 0.5, dict(p=1)),
    (slt.ConditionalFlip, "axis", 1, dict(p=1, when_any=[[{"mask": 1, "labels": [1]}]])),
    (slt.ThinPlateSpline, "magnitude", 0.25, dict(p=1)),
    (slt.ThinPlateSpline, "grid_sizes", (3, 4), dict(p=1)),
    (slt.GaussianNoise, "sigma_range", 3, dict(p=1)),
    (slt.GaussianNoise, "sigma_range", (1.5, 4.5), dict(p=1)),
    (slt.GammaCorrection, "gamma_range", (1, 2), dict(p=1)),
    (slt.Contrast, "contrast_range", 0.5, dict(p=1)),
    (slt.Contrast, "contrast_range", (1, 2), dict(p=1)),
    (slt.Brightness, "brightness_range", (-20, 40), dict(p=1)),
    (slt.Brightness, "brightness_range", (-0.25, 0.5), dict(p=1, relative=True)),
    (slt.BrightnessContrast, "brightness_range", (-20, 40), dict(p=1)),
    (slt.BrightnessContrast, "contrast_range", 0.5, dict(p=1)),
    (slt.BrightnessContrast, "contrast_range", (1, 2), dict(p=1)),
    (slt.HSV, "h_range", (10, 40), dict(p=1)),
    (slt.HSV, "s_range", (10, 40), dict(p=1)),
    (slt.HSV, "v_range", (10, 40), dict(p=1)),
    (slt.IntensityRemap, "kernel_size", 7, dict(p=1)),
    (slt.CvtColor, "p", 0.5, dict(mode="rgb2gs")),
    (slt.SaltAndPepper, "gain_range", 0.5, dict(p=1)),
    (slt.SaltAndPepper, "gain_range", (0.25, 0.5), dict(p=1)),
    (slt.SaltAndPepper, "salt_p", 0.25, dict(p=1)),
    (slt.SaltAndPepper, "salt_p", (0.25, 0.75), dict(p=1)),
    (slt.Blur, "k_size", 5, dict(p=1)),
    (slt.Blur, "k_size", (3, 5), dict(p=1, blur_type="m")),
    (slt.Blur, "k_size", 5, dict(p=1, blur_type="mo")),
    (slt.Blur, "gaussian_sigma", 2, dict(p=1)),
    (slt.Blur, "gaussian_sigma", 1.5, dict(p=1)),
    (slt.Blur, "gaussian_sigma", (0.5, 1.5), dict(p=1)),
    (slt.KeypointsJitter, "dx_range", 0.25, dict(p=1)),
    (slt.KeypointsJitter, "dy_range", 0.25, dict(p=1)),
    (slt.KeypointsJitter, "dx_range", (-0.25, 0.5), dict(p=1)),
    (slt.JPEGCompression, "quality_range", 50, dict(p=1)),
    (slt.JPEGCompression, "quality_range", 0.5, dict(p=1)),
    (slt.JPEGCompression, "quality_range", (40, 60), dict(p=1)),
    (slt.JPEGCompression, "quality_range", (0.25, 0.75), dict(p=1)),
    (slt.CutOut, "cutout_size", 4, dict(p=1)),
    (slt.CutOut, "cutout_size", 0.25, dict(p=1)),
    (slt.CutOut, "cutout_size", (4, 6), dict(p=1)),
    (slt.CutOut, "cutout_size", (0.25, 0.5), dict(p=1)),
    (slt.CutOut, "cutout_size", ((2, 6), (3, 5)), dict(p=1)),
    (slt.CutOut, "cutout_size", ((0.25, 0.5), (0.125, 0.5)), dict(p=1)),
    (slt.CutOut, "n_cuts", 3, dict(p=1)),
    (slt.CutOut, "n_cuts", (1, 3), dict(p=1)),
    (slt.GridMask, "d_range", (4, 8), dict(p=1)),
    (slt.GridMask, "ratio", 0.5, dict(p=1)),
    (slt.GridMask, "rotate", 30, dict(p=1)),
    (slt.GridMask, "rotate", (-10, 30), dict(p=1)),
    (slc.Stream, "max_bbox_area_loss", 0.5, {}),
    (slc.Stream, "max_bbox_outside", 0.5, {}),
    (slc.SelectiveStream, "n", 1, dict(transforms=_two_flips)),
    (slc.SelectiveStream, "n", (1, 2), dict(transforms=_two_flips)),
    (slc.SelectiveStream, "probs", (0.25, 0.75), dict(transforms=_two_flips)),
    (slc.SelectiveStream, "max_bbox_area_loss", 0.5, dict(transforms=_two_flips)),
    (slc.SelectiveStream, "max_bbox_outside", 0.5, dict(transforms=_two_flips)),
]

# Arguments, which are not numbers: flags, modes and other objects
NON_NUMERIC_ARGUMENTS = {
    "affine_transforms",
    "blur_type",
    "crop_mode",
    "height_first",
    "fix_border",
    "ignore_fast_mode",
    "in_place",
    "interpolation",
    "keep_ar",
    "keep_dim",
    "mode",
    "optimize_stack",
    "padding",
    "relative",
    "same",
    "shuffle",
    "transforms",
    "when_any",
}

# The values are exact in float32, so that float32 and float arguments are equal
INTEGER_TYPES = (np.int32, np.int64)
FLOAT_TYPES = (np.float32,)


def _leaves(value):
    if isinstance(value, tuple):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _cast(value, dtype):
    if isinstance(value, tuple):
        return tuple(_cast(item, dtype) for item in value)
    return dtype(value)


def _case_id(cls, name, value, kwargs, dtype):
    extra = "".join(f"-{k}={v}" for k, v in kwargs.items() if k in ("keep_ar", "height_first", "blur_type"))
    return f"{cls.__name__}-{name}={value}{extra}-{dtype.__name__}".replace(" ", "")


def _numpy_cases(cases, integer_types=INTEGER_TYPES, float_types=FLOAT_TYPES):
    params = []
    for cls, name, value, kwargs in cases:
        types = integer_types if all(isinstance(x, int) for x in _leaves(value)) else float_types
        for dtype in types:
            params.append(pytest.param(cls, name, value, kwargs, dtype, id=_case_id(cls, name, value, kwargs, dtype)))
    return params


def _build(cls, name, value, kwargs):
    kwargs = {k: v() if callable(v) else v for k, v in kwargs.items()}
    kwargs[name] = value
    return cls(**kwargs)


def _augment(obj, seed):
    random.seed(seed)
    data = _data(channels=1 if isinstance(obj, slt.IntensityRemap) else 3)
    if isinstance(obj, slt.ThinPlateSpline):
        # It does not support keypoints
        data = slc.DataContainer(data.data[:2], "IM")
    if isinstance(obj, slc.Stream):
        return obj(data, return_torch=False)
    return obj(data)


def _assert_behaves_like(actual, expected):
    assert actual.to_json() == expected.to_json()
    assert actual.to_yaml() == expected.to_yaml()
    for seed in range(5):
        _assert_same_data(_augment(actual, seed), _augment(expected, seed))


def test_numpy_cases_cover_every_numeric_argument():
    classes = [getattr(slt, name) for name in slt.__all__] + [slc.Stream, slc.SelectiveStream]
    covered = {(cls, name) for cls, name, _, _ in NUMERIC_ARGUMENTS}
    for cls in classes:
        for name in inspect.signature(cls).parameters:
            # p and data_indices are handled by the base class, they are tested for several transforms below
            if name not in NON_NUMERIC_ARGUMENTS | {"p", "data_indices"}:
                assert (cls, name) in covered, f"{cls.__name__}.{name}"


@pytest.mark.parametrize("cls, name, value, kwargs, dtype", _numpy_cases(NUMERIC_ARGUMENTS))
def test_numpy_number_behaves_like_the_python_number(cls, name, value, kwargs, dtype):
    expected = _build(cls, name, value, kwargs)
    actual = _build(cls, name, _cast(value, dtype), kwargs)
    _assert_behaves_like(actual, expected)


# The ranges of these arguments are built by negating the value or by multiplying it, which overflows unsigned types
UNSIGNED_ARGUMENTS = [
    (slt.Rotate, "angle_range", 30, dict(p=1)),
    (slt.Rotate90, "k", 3, dict(p=1)),
    (slt.Shear, "range_x", 1, dict(p=1)),
    (slt.Translate, "range_x", 3, dict(p=1)),
]


@pytest.mark.parametrize("cls, name, value, kwargs, dtype", _numpy_cases(UNSIGNED_ARGUMENTS, (np.uint8,)))
def test_unsigned_numpy_integer_behaves_like_the_python_number(cls, name, value, kwargs, dtype):
    expected = _build(cls, name, value, kwargs)
    actual = _build(cls, name, _cast(value, dtype), kwargs)
    _assert_behaves_like(actual, expected)


TRANSFORMS_WITH_DATA_INDICES = [
    # ConditionalFlip needs rules: the variant with a default rule is used
    ConditionalFlip if getattr(slt, name) is slt.ConditionalFlip else getattr(slt, name)
    for name in slt.__all__
    if "data_indices" in inspect.signature(getattr(slt, name)).parameters
]


@pytest.mark.parametrize("dtype", INTEGER_TYPES)
@pytest.mark.parametrize("cls", TRANSFORMS_WITH_DATA_INDICES, ids=lambda cls: cls.__name__)
def test_numpy_data_indices_are_accepted_by_every_transform(cls, dtype):
    trf = cls(data_indices=(dtype(0), dtype(2)))
    assert trf.to_json() == cls(data_indices=(0, 2)).to_json()
    assert trf.to_yaml() == cls(data_indices=(0, 2)).to_yaml()


@pytest.mark.parametrize(
    "make",
    [
        lambda: slt.Flip(data_indices=(np.int64(-1),)),
        lambda: slt.Blur(k_size=np.int64(4)),
        lambda: slt.Blur(k_size=(np.int64(3), np.int64(4))),
        lambda: slt.CutOut(n_cuts=np.int64(-1)),
        lambda: slt.CutOut(cutout_size=((np.int64(4), np.int64(2)), (np.int64(2), np.int64(4)))),
        lambda: slt.GridMask(rotate=np.int64(-5)),
        lambda: slt.GridMask(rotate=(np.int64(5), np.int64(-5))),
        lambda: slc.SelectiveStream(_two_flips(), n=(np.int64(1), np.int64(3))),
    ],
    ids=["data_indices", "even_k", "even_k_in_tuple", "n_cuts", "cutout_size", "rotate", "rotate_range", "n_tuple"],
)
def test_wrong_numpy_integer_is_rejected_like_the_python_one(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize(
    "make",
    [
        lambda: slt.Flip(data_indices=(np.float32(0),)),
        lambda: slt.Flip(data_indices=(np.float64(0),)),
        lambda: slt.Flip(data_indices=(np.bool_(True),)),
        lambda: slt.Pad(pad_to=np.float32(24)),
        lambda: slt.Pad(pad_to=np.bool_(True)),
        lambda: slt.Resize(resize_to=np.float32(12)),
        lambda: slt.Resize(resize_to=np.bool_(True)),
        lambda: slt.Crop(crop_to=np.float32(8)),
        lambda: slt.Crop(crop_to=(np.float32(8), np.float32(8))),
        lambda: slt.Crop(crop_to=(np.bool_(True), np.bool_(True))),
        lambda: slt.RandomResizedCrop(resize_to=np.float32(8)),
        lambda: slt.Rotate90(k=1.0),
        lambda: slt.Rotate90(k=np.float32(1)),
        lambda: slt.Rotate90(k=np.bool_(True)),
        lambda: slt.Rotate(angle_range=np.bool_(True)),
        lambda: slt.Rotate(angle_range=(np.bool_(False), np.bool_(True))),
        lambda: slt.Rotate(angle_range="5"),
        lambda: slt.GammaCorrection(gamma_range=True),
        lambda: slt.Contrast(contrast_range=True),
        lambda: slt.Noise(gain_range=True),
        lambda: slt.SaltAndPepper(salt_p=np.bool_(True)),
        lambda: slt.Blur(k_size=np.float32(3)),
        lambda: slt.Blur(k_size=np.bool_(True)),
        lambda: slt.JPEGCompression(quality_range=(np.int64(50), np.float32(0.75))),
        lambda: slt.JPEGCompression(quality_range=np.bool_(True)),
        lambda: slt.CutOut(cutout_size=np.bool_(True)),
        lambda: slt.CutOut(cutout_size=(np.int64(4), np.float32(0.5))),
        lambda: slt.CutOut(n_cuts=np.float32(2)),
        lambda: slt.CutOut(n_cuts=np.bool_(True)),
        lambda: slt.GridMask(d_range=(np.float32(4), np.float32(8))),
        lambda: slt.GridMask(rotate=np.float32(5)),
        lambda: slt.GridMask(rotate=np.bool_(True)),
        lambda: slc.Stream(max_bbox_area_loss=True),
        lambda: slc.Stream(max_bbox_outside=np.bool_(True)),
        lambda: slc.SelectiveStream(_two_flips(), n=(np.float32(1),)),
        lambda: slc.SelectiveStream(_two_flips(), n=(True,)),
    ],
)
def test_value_of_a_wrong_type_is_still_rejected(make):
    with pytest.raises(TypeError):
        make()


# --- Mean and std as tensors --------------------------------------------------------------------------------------

MEAN = (0.5, 0.25, 0.125)
STD = (0.5, 2.0, 4.0)


def _convert(how, data, **kwargs):
    if how == "data_container":
        return slc.DataContainer.from_dict(data).to_torch(as_dict=True, normalize=True, **kwargs)
    if how == "stream":
        return slc.Stream([])(data, **kwargs)
    return slt.Flip(p=0)(data, return_torch=True, **kwargs)


@pytest.mark.parametrize("which", ["both", "mean", "std"])
# With 3 columns, a 1-D mean broadcasts over the columns instead of raising an error
@pytest.mark.parametrize("width", [3, 5])
@pytest.mark.parametrize("how", ["data_container", "stream", "transform"])
def test_1d_tensor_mean_and_std_behave_like_tuples(how, width, which):
    data = {"image": _rgb(4, width)}
    expected_kwargs, kwargs = {}, {}
    for name, value in (("mean", MEAN), ("std", STD)):
        if which in ("both", name):
            expected_kwargs[name] = value
            kwargs[name] = torch.tensor(value, dtype=torch.float32)

    expected = _convert(how, data, **expected_kwargs)["image"]
    res = _convert(how, data, **kwargs)["image"]

    assert res.shape == (3, 4, width)
    torch.testing.assert_close(res, expected)


def test_1d_tensor_mean_and_std_work_with_several_images_and_stay_unchanged():
    data = {"images": [_rgb(4, 3), _rgb(4, 3)]}
    mean, std = torch.tensor(MEAN), torch.tensor(STD)

    res = slc.Stream([])(data, mean=mean, std=std)["images"]
    expected = slc.Stream([])(data, mean=MEAN, std=STD)["images"]

    for img, expected_img in zip(res, expected):
        torch.testing.assert_close(img, expected_img)
    assert torch.equal(mean, torch.tensor(MEAN))
    assert torch.equal(std, torch.tensor(STD))
    assert mean.shape == std.shape == (3,)


@pytest.mark.parametrize("channels, shape", [(1, (1,)), (1, (1, 1, 1)), (3, (3, 1, 1))])
def test_tensor_mean_and_std_of_a_broadcastable_shape_are_accepted(channels, shape):
    data = {"image": _rgb(4, 5)[:, :, :channels]}
    mean, std = torch.tensor(MEAN[:channels]), torch.tensor(STD[:channels])

    res = slc.Stream([])(data, mean=mean.view(shape), std=std.view(shape))["image"]
    expected = slc.Stream([])(data, mean=MEAN[:channels], std=STD[:channels])["image"]

    torch.testing.assert_close(res, expected)


# --- data_indices past the end of the data container --------------------------------------------------------------


@pytest.mark.parametrize("data_indices", [(3,), (100,), (0, 3)], ids=["one_past_end", "far", "with_a_valid_one"])
@pytest.mark.parametrize("cls", TRANSFORMS_WITH_DATA_INDICES, ids=lambda cls: cls.__name__)
def test_data_indices_past_the_end_are_rejected_when_applied(cls, data_indices):
    trf = cls(p=1, data_indices=data_indices)
    data = _data(channels=1 if cls is slt.IntensityRemap else 3)

    with pytest.raises(ValueError):
        trf(data)


@pytest.mark.parametrize(
    "make",
    [lambda trf: slc.Stream([trf]), lambda trf: slc.SelectiveStream([trf], n=1)],
    ids=["stream", "selective_stream"],
)
def test_data_indices_past_the_end_are_rejected_in_a_stream(make):
    ppl = make(slt.Flip(p=1, data_indices=(3,)))
    with pytest.raises(ValueError):
        ppl(_data())


def test_data_indices_are_checked_against_every_data_container():
    flip = slt.Flip(p=1, data_indices=(1,))
    img = _rgb()
    flip(slc.DataContainer((img, img), "II"))

    with pytest.raises(ValueError):
        flip(slc.DataContainer((img,), "I"))


@pytest.mark.parametrize("data_indices", [(), (2,), (0, 1, 2)], ids=["empty", "last", "all"])
def test_data_indices_within_the_data_container_are_accepted(data_indices):
    img = _rgb()
    data = slc.DataContainer((img, img, img), "III")

    res = slt.Flip(p=1, axis=1, data_indices=data_indices)(data)

    for i, item in enumerate(res.data):
        np.testing.assert_array_equal(item, img[:, ::-1] if i in data_indices else img)


def test_data_indices_of_a_transform_which_is_not_used_are_not_checked():
    data = _data()
    assert slt.Flip(p=0, data_indices=(3,))(data) is data


# --- Loading from files -------------------------------------------------------------------------------------------


def _pipeline():
    return slc.Stream([slt.Rotate(angle_range=(-7, 11), p=0.3), slt.Flip(axis=0, data_indices=(0,))])


@pytest.mark.parametrize("as_path", [str, pathlib.Path], ids=["str", "path"])
@pytest.mark.parametrize(
    "extension, dump, load",
    [
        (".yaml", "to_yaml", slu.from_yaml),
        (".yml", "to_yaml", slu.from_yaml),
        (".json", "to_json", slu.from_json),
    ],
    ids=["yaml", "yml", "json"],
)
def test_pipeline_is_loaded_from_a_file(tmp_path, extension, dump, load, as_path):
    ppl = _pipeline()
    filename = as_path(tmp_path / f"pipeline{extension}")
    getattr(ppl, dump)(filename)

    assert load(filename).to_dict() == ppl.to_dict()


@pytest.mark.parametrize("as_path", [str, pathlib.Path], ids=["str", "path"])
@pytest.mark.parametrize(
    "extension, load", [(".yaml", slu.from_yaml), (".yml", slu.from_yaml), (".json", slu.from_json)]
)
def test_loading_a_missing_file_raises_file_not_found(tmp_path, extension, load, as_path):
    with pytest.raises(FileNotFoundError):
        load(as_path(tmp_path / f"missing{extension}"))


@pytest.mark.parametrize("strip", [False, True], ids=["as_dumped", "stripped"])
@pytest.mark.parametrize("dump, load", [("to_yaml", slu.from_yaml), ("to_json", slu.from_json)], ids=["yaml", "json"])
def test_pipeline_is_loaded_from_a_string_with_its_content(dump, load, strip):
    ppl = _pipeline()
    content = getattr(ppl, dump)()
    if strip:
        content = content.strip()

    assert load(content).to_dict() == ppl.to_dict()


# --- Comparison of data containers --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "other",
    [None, 1, "I", (np.zeros((4, 4, 1)),), [], {"image": np.zeros((4, 4, 1))}, np.zeros((4, 4, 1)), object()],
    ids=["none", "int", "str", "tuple", "list", "dict", "array", "object"],
)
def test_data_container_is_not_equal_to_other_objects(other):
    dc = slc.DataContainer((np.zeros((4, 4, 1), np.uint8),), "I")

    assert (dc == other) is False
    assert (dc != other) is True


def _kpts():
    return slc.Keypoints(np.array([[0.0, 1.0]]), 4, 4)


def _img():
    return np.zeros((4, 4, 1), np.uint8)


def _assert_comparison(first, second, equal):
    """The comparison must give a bool, and it must not depend on the order of the containers."""
    dc, other = slc.DataContainer(*first), slc.DataContainer(*second)
    for a, b in ((dc, other), (other, dc)):
        assert (a == b) is equal
        assert (a != b) is not equal


@pytest.mark.parametrize(
    "first, second",
    [
        (((_img(),), "I"), ((_img(), _img()), "II")),
        (((_img(), 1), "IL"), ((_img(),), "I")),
        (((_img(),), "I"), ((_img(),), "M")),
        (((_img(), 1), "IL"), ((1, _img()), "LI")),
        (((1,), "L"), ((_kpts(),), "P")),
        (((_img(), _kpts()), "IP"), ((_img(), 1), "IL")),
    ],
    ids=["more_images", "extra_label", "image_and_mask", "reordered", "label_and_keypoints", "keypoints_replaced"],
)
def test_data_containers_with_different_formats_are_not_equal(first, second):
    _assert_comparison(first, second, False)


@pytest.mark.parametrize(
    "label, other_label, equal",
    [
        (np.array([1, 2]), np.array([1, 2]), True),
        (np.array([1, 2]), np.array([1, 3]), False),
        (np.array([1]), np.array([1, 1]), False),
        (1, np.array([1, 1]), False),
        (1, np.array([1]), False),
        (torch.tensor([1, 2]), torch.tensor([1, 2]), True),
        (torch.tensor([1, 2]), torch.tensor([1, 3]), False),
        (torch.tensor([1]), torch.tensor([1, 1]), False),
    ],
    ids=[
        "equal_arrays",
        "different_arrays",
        "different_lengths",
        "scalar_and_array",
        "scalar_and_array_of_one",
        "equal_tensors",
        "different_tensors",
        "tensors_of_different_lengths",
    ],
)
def test_data_containers_with_array_labels_are_compared(label, other_label, equal):
    # The second label comes after the compared one, so that the result of the first comparison is used again
    first = ((_img(), label, 5), "ILL")
    second = ((_img(), other_label, 5), "ILL")
    _assert_comparison(first, second, equal)

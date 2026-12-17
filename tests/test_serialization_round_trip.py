"""Saving a pipeline and loading it back must give the same pipeline.

Every transform is created with a non-default value for every constructor argument, so that a lost argument cannot
hide behind its default.
"""

import inspect

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt
from solt.conditions import LabelIn
import solt.utils as slu

# Class and a non-default value for every argument of its constructor
NON_DEFAULT_ARGUMENTS = [
    (
        slt.Rotate,
        dict(
            angle_range=(-7, 11),
            interpolation=("nearest", "strict"),
            padding=("r", "strict"),
            p=0.3,
            ignore_fast_mode=True,
        ),
    ),
    (slt.Rotate90, dict(k=3, p=0.3, ignore_fast_mode=True)),
    (
        slt.Shear,
        dict(
            range_x=(-0.1, 0.2),
            range_y=(-0.3, 0.4),
            interpolation=("nearest", "strict"),
            padding=("r", "strict"),
            p=0.3,
            ignore_fast_mode=True,
        ),
    ),
    (
        slt.Scale,
        dict(
            range_x=(0.8, 1.2),
            range_y=(0.7, 1.3),
            same=False,
            interpolation=("nearest", "strict"),
            padding=("r", "strict"),
            p=0.3,
            ignore_fast_mode=True,
        ),
    ),
    (
        slt.Translate,
        dict(
            range_x=(-2, 3),
            range_y=(-4, 5),
            interpolation=("nearest", "strict"),
            padding=("r", "strict"),
            p=0.3,
            ignore_fast_mode=True,
        ),
    ),
    (
        slt.Projection,
        dict(
            affine_transforms=lambda: slc.Stream([slt.Rotate(angle_range=(5, 6), p=1)], ignore_fast_mode=True),
            v_range=(0.001, 0.002),
            interpolation=("nearest", "strict"),
            padding=("r", "strict"),
            p=0.3,
            ignore_fast_mode=True,
        ),
    ),
    (slt.Flip, dict(p=0.3, axis=0, data_indices=(0, 1))),
    (slt.Pad, dict(pad_to=(40, 50), padding=("r", "strict"))),
    (slt.Resize, dict(resize_to=(40, 50), interpolation=("nearest", "strict"), keep_ar=True, height_first=False)),
    (slt.Crop, dict(crop_to=(4, 5), crop_mode="rb")),
    (
        slt.RandomResizedCrop,
        dict(resize_to=(40, 50), scale=(0.2, 0.9), ratio=(0.8, 1.2), interpolation=("nearest", "strict")),
    ),
    (slt.Noise, dict(p=0.3, gain_range=(0.1, 0.4), data_indices=(0,))),
    (slt.GammaCorrection, dict(p=0.3, gamma_range=(0.7, 1.4), data_indices=(0,))),
    (slt.IntensityInversion, dict(p=0.3, data_indices=(0,))),
    (slt.ThinPlateSpline, dict(grid_sizes=(4, 6), magnitude=0.2, fix_border=False, p=0.3, data_indices=(0,))),
    (slt.GaussianNoise, dict(sigma_range=(1, 6), p=0.3, data_indices=(0,))),
    (slt.Contrast, dict(p=0.3, contrast_range=(0.7, 1.4), data_indices=(0,))),
    (slt.Brightness, dict(brightness_range=(-5, 9), data_indices=(0,), p=0.3, relative=True)),
    (
        slt.BrightnessContrast,
        dict(brightness_range=(-5, 9), contrast_range=(0.7, 1.4), relative=True, data_indices=(0,), p=0.3),
    ),
    (slt.HSV, dict(h_range=(-1, 2), s_range=(-3, 4), v_range=(-5, 6), data_indices=(0,), p=0.3)),
    (slt.IntensityRemap, dict(kernel_size=7, data_indices=(0,), p=0.3)),
    (slt.CvtColor, dict(mode="rgb2gs", keep_dim=False, data_indices=(0,), p=0.3)),
    (slt.SaltAndPepper, dict(p=0.3, gain_range=(0.1, 0.4), salt_p=(0.2, 0.7), data_indices=(0,))),
    (slt.Blur, dict(p=0.3, blur_type="m", k_size=(5, 7), gaussian_sigma=(0.5, 1.5), data_indices=(0,))),
    (slt.KeypointsJitter, dict(p=0.3, dx_range=(-0.1, 0.2), dy_range=(-0.3, 0.4))),
    (slt.JPEGCompression, dict(p=0.3, quality_range=(50, 80), data_indices=(0,))),
    (slt.CutOut, dict(cutout_size=((2, 4), (3, 5)), n_cuts=(1, 3), data_indices=(0,), p=0.3)),
    (slt.GridMask, dict(d_range=(4, 8), ratio=0.3, rotate=(-10, 20), mode="reverse", data_indices=(0,), p=0.3)),
]

CASE_IDS = [cls.__name__ for cls, _ in NON_DEFAULT_ARGUMENTS]


def _build(cls, kwargs):
    return cls(**{name: value() if callable(value) else value for name, value in kwargs.items()})


def _normalize(value):
    """The settings of a transform or a stream in a form, which can be compared. Lists and tuples are equal."""
    if isinstance(value, slu.Serializable):
        settings = {k: _normalize(v) for k, v in vars(value).items() if k != "state_dict"}
        return type(value).__name__, settings
    if isinstance(value, (list, tuple)):
        return tuple(_normalize(v) for v in value)
    return value


def _dump_and_load(obj, fmt):
    if fmt == "json":
        return slu.from_json(obj.to_json())
    return slu.from_yaml(obj.to_yaml())


@pytest.fixture(params=["json", "yaml"])
def fmt(request):
    return request.param


def test_round_trip_cases_cover_every_transform():
    assert sorted(CASE_IDS) == sorted(slt.__all__)


@pytest.mark.parametrize("cls, kwargs", NON_DEFAULT_ARGUMENTS, ids=CASE_IDS)
def test_round_trip_cases_set_every_argument(cls, kwargs):
    assert set(kwargs) == set(inspect.signature(cls).parameters)


@pytest.mark.parametrize("cls, kwargs", NON_DEFAULT_ARGUMENTS, ids=CASE_IDS)
def test_every_constructor_argument_is_serialized(cls, kwargs):
    serialized = _build(cls, kwargs).to_dict()
    assert set(inspect.signature(cls).parameters) - set(serialized) == set()


@pytest.mark.parametrize("cls, kwargs", NON_DEFAULT_ARGUMENTS, ids=CASE_IDS)
def test_transform_in_a_stream_survives_round_trip(cls, kwargs, fmt):
    # The stream overrides ignore_fast_mode of its transforms, so it is set on the stream too
    stream = slc.Stream([_build(cls, kwargs)], ignore_fast_mode=True)
    restored = _dump_and_load(stream, fmt)
    assert _normalize(restored) == _normalize(stream)


@pytest.mark.parametrize(
    "make",
    [
        lambda: slt.Flip(axis=0, p=0.3),
        lambda: slt.Pad(pad_to=(40, 50)),
        lambda: slt.Rotate(angle_range=(-7, 11), p=0.3),
        lambda: slc.Stream(
            [slt.Flip()],
            interpolation="nearest",
            padding="r",
            optimize_stack=False,
            shuffle=True,
            in_place=False,
            max_bbox_area_loss=0.2,
            max_bbox_outside=None,
        ),
        lambda: slc.Stream(
            [slt.Flip(axis=0), slt.Flip(axis=1)],
            n=2,
            probs=[0.3, 0.7],
            in_place=False,
            max_bbox_area_loss=None,
            max_bbox_outside=0.2,
        ),
        lambda: slc.Stream(
            [slt.Flip(axis=0), slt.Rotate90(k=1)],
            padding="r",
            in_place=False,
            n=1,
            probs=[0.3, 0.7],
            condition={
                "any_of": [
                    {"label_in": {"name": "view", "values": ["lateral", "skyline"]}},
                    {
                        "all_of": [
                            {"label_in": {"name": "kl", "values": [2, 3, 4]}},
                            {"none_of": [{"mask_has": {"item": 1, "classes": [1, 2], "min_pixels": 5}}]},
                        ]
                    },
                ]
            },
        ),
        lambda: slc.Stream([slt.Flip()], condition=LabelIn("view", ["pa"])),
    ],
    ids=["flip", "pad", "rotate", "stream", "chosen_stream", "conditional_any", "conditional_one"],
)
def test_top_level_object_is_restored_with_its_type(make, fmt):
    original = make()
    restored = _dump_and_load(original, fmt)
    assert _normalize(restored) == _normalize(original)


@pytest.mark.parametrize(
    "make",
    [
        lambda: slt.Rotate(angle_range=(np.float64(-5), np.float64(5))),
        lambda: slt.Brightness(brightness_range=(np.float64(-1), np.float64(1))),
        lambda: slt.Noise(gain_range=(np.float64(0.1), np.float64(0.2))),
        lambda: slc.Stream([slt.Flip(), slt.Flip()], probs=np.array([0.5, 0.5]), n=1),
    ],
    ids=["rotate_float64", "brightness_float64", "noise_float64", "selective_stream_probs_array"],
)
def test_numpy_parameters_can_be_serialized(make, fmt):
    stream = slc.Stream([make()])
    restored = _dump_and_load(stream, fmt)
    assert len(restored.transforms) == 1
    assert type(restored.transforms[0]) is type(stream.transforms[0])

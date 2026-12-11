"""Behaviour of the data container and of the base transform, which is kept as it is."""

import numpy as np
import pytest

import solt.core as slc
import solt.transforms as slt


def test_comparing_keypoints_with_other_objects_raises_attribute_error():
    kpts = slc.Keypoints(np.array([[0.0, 1.0]]), 4, 4)

    with pytest.raises(AttributeError):
        kpts == None  # noqa: E711


def test_data_containers_with_keypoints_are_compared_without_errors():
    img = np.zeros((4, 4, 1), np.uint8)

    def make():
        return slc.DataContainer((img, slc.Keypoints(np.array([[0.0, 1.0]]), 4, 4)), "IP")

    assert make() == make()


def test_data_containers_with_labels_which_are_lists_of_arrays_cannot_be_compared():
    img = np.zeros((4, 4, 1), np.uint8)
    first = slc.DataContainer((img, [np.array([1, 2]), np.array([3, 4])]), "IL")
    second = slc.DataContainer((img, [np.array([1, 2]), np.array([3, 4])]), "IL")

    with pytest.raises(ValueError):
        first == second


def test_numpy_probability_is_stored_as_a_python_number():
    trf = slt.Flip(p=np.float32(0.5))

    assert type(trf.p) is float
    assert trf.p == 0.5


def test_numpy_probability_is_validated():
    with pytest.raises(ValueError):
        slt.Flip(p=np.float64(1.5))


def test_data_indices_which_are_numpy_integers_are_stored_as_python_integers():
    trf = slt.Flip(data_indices=(np.int64(0), np.uint8(2)))

    assert trf.data_indices == (0, 2)
    assert all(type(i) is int for i in trf.data_indices)


def test_boolean_data_indices_are_still_accepted_as_integers():
    assert slt.Flip(data_indices=(True,)).data_indices == (True,)


def test_selective_stream_rejects_a_non_integer_number_of_transforms():
    with pytest.raises(TypeError):
        slc.SelectiveStream([slt.Flip(p=1)], n=2.5)


def test_cutout_accepts_a_range_of_sizes_as_a_list():
    assert slt.CutOut(cutout_size=[2, 4]).cutout_size == (2, 4)
    assert slt.GridMask(d_range=[4, 6]).d_range == (4, 6)


def test_cutout_accepts_lists_as_ranges_of_the_sides():
    assert slt.CutOut(cutout_size=([2, 4], 3)).cutout_size == ((2, 4), 3)

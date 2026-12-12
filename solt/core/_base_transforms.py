"""Base classes of the transforms."""

import copy
import numbers
import random
from abc import ABCMeta, abstractmethod

import numpy as np

from solt.constants import ALLOWED_INTERPOLATIONS, ALLOWED_PADDINGS
from solt.utils import Serializable, validate_parameter
from solt.utils._utils import _to_builtin

from ._annotations import BoundingBoxes, Keypoints
from ._data import DataContainer


class BaseTransform(Serializable, metaclass=ABCMeta):
    """
    Transformation abstract class.

    Parameters
    ----------
    p : float or None
        Probability of executing this transform, between 0 and 1. If None, then ``p=0.5``. NumPy numbers are
        converted to the built-in ones.
    data_indices : tuple or None
        Indices where the transforms need to be applied. The indices can be built-in or NumPy integers. When the
        transform is applied, they must be smaller than the number of items in the data container.

    Notes
    -----
    A transform keeps the random parameters, which it samples for a call, on itself until the call ends. Do not call
    the same transform object (or a ``Stream`` containing it) from several threads at the same time; use one
    pipeline per thread (e.g. a ``copy.deepcopy``). Separate processes, such as the workers of the PyTorch
    ``DataLoader``, are not affected. See ``Stream`` for details.
    """

    def __init__(self, p=None, data_indices=None):
        super(BaseTransform, self).__init__()

        if p is None:
            p = 0.5
        if not isinstance(p, numbers.Real) or isinstance(p, (bool, np.bool_)):
            raise TypeError(f"{type(self).__name__}: p must be a number between 0 and 1 or None, got {p!r}")
        if not 0 <= p <= 1:
            raise ValueError(f"{type(self).__name__}: p must be between 0 and 1, got {p!r}")

        self.p = _to_builtin(p)
        if data_indices is not None and not isinstance(data_indices, tuple):
            raise TypeError(f"{type(self).__name__}: data_indices must be a tuple or None, got {data_indices!r}")
        if isinstance(data_indices, tuple):
            for el in data_indices:
                if not isinstance(el, (int, np.integer)):
                    raise TypeError(f"{type(self).__name__}: data_indices must contain integers, got {el!r}")
                if el < 0:
                    raise ValueError(f"{type(self).__name__}: data_indices must be >= 0, got {el!r}")
            data_indices = tuple(int(el) for el in data_indices)

        self.data_indices = data_indices

        self.state_dict = None
        self.reset_state()

    def reset_state(self):
        self.state_dict = {"use": False}

    def use_transform(self):
        """
        Method to randomly determine whether to use this transform.

        Returns
        -------
        out : bool
            Boolean flag. True if the transform is used.
        """
        if random.random() <= self.p:
            self.state_dict["use"] = True
            return True

        self.state_dict["use"] = False
        return False

    def sample_transform(self, data: DataContainer):
        """
        Samples transform parameters based on data.

        Parameters
        ----------
        data : DataContainer
            Data container to be used for sampling.

        Returns
        -------
        out : tuple
            Coordinate frame (h, w).
        """

        self.state_dict["h"], self.state_dict["w"] = data.validate()
        return self.state_dict["h"], self.state_dict["w"]

    def apply(self, data: DataContainer):
        """
        Applies transformation to a DataContainer items depending on the type.

        Parameters
        ----------
        data : DataContainer
            Data to be augmented

        Returns
        -------
        out : DataContainer
            Result


        Raises
        ------
        ValueError
            If ``data_indices`` of the transform are not smaller than the number of items in the data container.

        """
        if self.data_indices is not None and any(i >= len(data) for i in self.data_indices):
            raise ValueError(
                f"{type(self).__name__}: data_indices must be smaller than the number of items in the data container "
                f"({len(data)}), got {self.data_indices}"
            )
        if self._creates_padding():
            BaseTransform._check_reflective_padding(data)

        result = []
        types = []
        settings = {}
        # Not stored in the transform: it can be applied to data containers of different lengths
        data_indices = self.data_indices if self.data_indices is not None else range(len(data))
        tmp_item = None
        for i, (item, t, item_settings) in enumerate(data):
            if i in data_indices:
                if t == "I":  # Image
                    tmp_item = self._apply_img(item, item_settings)
                elif t == "M":  # Mask
                    tmp_item = self._apply_mask(item, item_settings)
                elif t == "D":  # Distance map
                    tmp_item = self._apply_distance_map(item, item_settings)
                elif t == "P":  # Points
                    tmp_item = self._apply_pts(item, item_settings)
                elif t == "B":  # Bounding boxes
                    tmp_item = self._apply_bboxes(item, item_settings)
                else:  # Labels, the only type left: the types are validated by the data container
                    tmp_item = self._apply_labels(item, item_settings)
            else:
                if t == "I" or t == "M" or t == "D":
                    tmp_item = item.copy()
                else:  # Labels, keypoints and bounding boxes
                    tmp_item = copy.copy(item)

            types.append(t)
            result.append(tmp_item)
            settings[i] = item_settings

        return DataContainer(data=tuple(result), fmt="".join(types), transform_settings=settings)

    def _creates_padding(self):
        """Whether the transform fills the area outside of the image according to the padding mode."""
        return False

    @staticmethod
    def _check_reflective_padding(data):
        """
        Reflective padding mirrors the objects of an image, and the mirrored ones would have no keypoints and no
        bounding boxes. The padding of the transform itself is checked, when it is applied to the annotations. This
        checks the padding of the items, which is set in the transform settings of ``DataContainer``.
        """
        if "P" not in data.data_format and "B" not in data.data_format:
            return
        for _, t, settings in data:
            if t in ("I", "M", "D") and settings["padding"] == ("r", "strict"):
                raise ValueError(
                    "Cannot apply transform to keypoints or bounding boxes with reflective padding! "
                    f"The padding of the item must be 'z', got {settings['padding'][0]!r}"
                )

    @staticmethod
    def wrap_data(data):
        if isinstance(data, np.ndarray):
            data = DataContainer((data,), "I")
        elif isinstance(data, dict):
            data = DataContainer.from_dict(data)
        elif not isinstance(data, DataContainer):
            raise TypeError(f"data must be a DataContainer, dict or numpy.ndarray, got {type(data).__name__}")
        return data

    def __call__(
        self,
        data,
        return_torch=False,
        as_dict=True,
        scale_keypoints=True,
        normalize=True,
        mean=None,
        std=None,
    ):
        """
        Applies the transform to a DataContainer

        Parameters
        ----------
        data : DataContainer or dict or np.ndarray.
            Data to be augmented. See ``solt.core.DataContainer.from_dict`` for details.
            If np.ndarray, then the data will be wrapped as a data container with format
            ``I``.
        return_torch : bool
            Whether to convert the result into a torch tensors.
            By default, it is `False` for transforms and ``True`` for the streams. With ``True``, the bounding boxes
            are filtered like at the end of a ``Stream`` with its default limits (``max_bbox_area_loss=0.9`` and
            ``max_bbox_outside=0.5``): the ones, which became too small or are mostly outside of the image, are
            dropped together with their labels. With ``False``, the boxes are only clipped to the image, as they are
            inside of a stream, where only the end of the call drops them. See ``Stream`` and
            ``DataContainer.to_torch`` for the conversion (e.g. masks and distance maps become ``float32``).
        as_dict : bool
            Whether to pool the results into a dict.
            See ``solt.core.DataContainer.to_torch`` for details
        scale_keypoints : bool
            Whether to scale the keypoints into 0-1 range
        normalize : bool
            Whether to normalize the resulting tensor. If mean or std args are None,
            ImageNet statistics will be used
        mean : None or tuple of float or np.ndarray or torch.FloatTensor
            Mean to subtract for the converted tensor. A 1-D tensor is treated like a tuple.
        std : None or tuple of float or np.ndarray or torch.FloatTensor
            Std to divide by for the converted tensor. A 1-D tensor is treated like a tuple.

        Returns
        -------
        out : DataContainer or dict or list
            Result

        """

        data = BaseTransform.wrap_data(data)
        bboxes = [item for item, t, _ in data if t == "B"]

        self.reset_state()
        if self.use_transform():
            self.sample_transform(data)
            res = self.apply(data)
        else:
            res = data

        if return_torch:
            if bboxes:
                # The same as at the end of a stream, with its default limits
                res = res.filter_bboxes(bboxes)
            return res.to_torch(
                as_dict=as_dict,
                scale_keypoints=scale_keypoints,
                normalize=normalize,
                mean=mean,
                std=std,
            )
        return res

    @abstractmethod
    def _apply_img(self, img: np.ndarray, settings: dict):
        """
        Abstract method, which determines the transform's behaviour when it is applied to images HxWxC.

        Parameters
        ----------
        img : numpy.ndarray
            Image to be augmented

        Returns
        -------
        out : numpy.ndarray

        """

    @abstractmethod
    def _apply_mask(self, mask: np.ndarray, settings: dict):
        """
        Abstract method, which determines the transform's behaviour when it is applied to masks HxW.

        Parameters
        ----------
        mask : numpy.ndarray
            Mask to be augmented

        Returns
        -------
        out : numpy.ndarray
            Result

        """

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        """
        Method, which determines the transform's behaviour when it is applied to distance maps HxW or HxWx1,
        e.g. signed distance fields.

        Unlike masks, the values of distance maps have a geometric meaning, so every transform has to define
        explicitly how it changes them. By default, the transforms do not support distance maps.

        Parameters
        ----------
        dmap : numpy.ndarray
            Distance map to be augmented
        settings : dict
            Item-wise settings

        Returns
        -------
        out : numpy.ndarray
            Result

        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support distance maps!")

    def _box_outline(self, boxes: np.ndarray):
        """
        Points of the outline of the boxes ``(m, 4)`` (x_min, y_min, x_max, y_max), which are transformed as keypoints
        to get the new boxes. For the transforms, which map lines to lines, the four corners are enough. A transform,
        which bends the lines, overrides this to return more points.

        Returns
        -------
        out : numpy.ndarray
            Points ``(m, k, 2)``: ``k`` points of the outline of every box.
        """
        return np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], axis=1)

    def _apply_bboxes(self, bboxes: BoundingBoxes, settings: dict):
        """
        Method, which determines the transform's behaviour when it is applied to bounding boxes.

        The corners of the boxes are transformed as keypoints, and the result is the box enclosing the transformed
        corners. ``DataContainer`` clips them to the image, and ``Stream`` drops the ones, which became too small,
        at the end.

        Parameters
        ----------
        bboxes : BoundingBoxes
            Bounding boxes to be augmented
        settings : dict
            Item-wise settings

        Returns
        -------
        out : BoundingBoxes
            Result

        """
        n = len(bboxes)
        tracks_unclipped = bboxes.unclipped is not bboxes.data
        # The unclipped boxes are transformed together with the boxes, to measure the fraction outside of the image
        boxes = np.concatenate([bboxes.data, bboxes.unclipped]) if tracks_unclipped else bboxes.data
        corners = self._box_outline(boxes)
        # Keypoints are the centres of pixels, while the coordinates of the boxes are continuous
        pts = self._apply_pts(Keypoints(corners.reshape(-1, 2) - 0.5, bboxes.height, bboxes.width), settings)
        corners = pts.data.reshape(-1, corners.shape[1], 2) + 0.5
        boxes = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
        unclipped = boxes[n:] if tracks_unclipped else None
        # DataContainer clips the boxes to the new image
        return BoundingBoxes(boxes[:n], pts.height, pts.width, labels=bboxes.labels, unclipped=unclipped)

    @abstractmethod
    def _apply_labels(self, labels, settings: np.ndarray):
        """
        Abstract method, which determines the transform's behaviour when it is applied to labels (e.g. label smoothing)

        Parameters
        ----------
        labels : numpy.ndarray
            Array of labels.

        Returns
        -------
        out : numpy.ndarray
            Result

        """

    @abstractmethod
    def _apply_pts(self, pts: Keypoints, settings: dict):
        """
        Abstract method, which determines the transform's behaviour when it is applied to keypoints.

        Parameters
        ----------
        pts : Keypoints
            Keypoints object

        Returns
        -------
        out : Keypoints
            Result

        """


class ImageTransform(BaseTransform):
    """
    Abstract class, allowing the application of a transform only to an image

    """

    def __init__(self, p=None, data_indices=None):
        super(ImageTransform, self).__init__(p=p, data_indices=data_indices)

    def _apply_mask(self, mask, settings: dict):
        return mask

    def _apply_distance_map(self, dmap, settings: dict):
        return dmap

    def _apply_pts(self, pts: Keypoints, settings: dict):
        return pts

    def _apply_bboxes(self, bboxes: BoundingBoxes, settings: dict):
        return bboxes

    def _apply_labels(self, labels, settings: dict):
        return labels

    @abstractmethod
    def _apply_img(self, img: np.ndarray, settings: dict):
        """
        Abstract method, which determines the transform's behaviour when it is applied to images HxWxC.

        Parameters
        ----------
        img : numpy.ndarray
            Image to be augmented

        Returns
        -------
        out : numpy.ndarray

        """


class PaddingPropertyHolder(object):
    """
    PaddingPropertyHolder

    Adds padding property to a class and validates it using the allowed paddings from constants.

    Parameters
    ----------
    padding : None or str or tuple
        Padding mode. Inheritance can be specified as the second argument of the `padding` tuple.

    """

    def __init__(self, padding=None):
        super(PaddingPropertyHolder, self).__init__()
        self.padding = validate_parameter(padding, ALLOWED_PADDINGS, "z", name="padding")


class InterpolationPropertyHolder(object):
    """
    InterpolationPropertyHolder

    Adds interpolation property to a class and validates it using the allowed interpolations from constants.

    Parameters
    ----------
    interpolation : None or str or tuple
        Interpolation mode. Inheritance can be specified as the second argument of the `interpolation` tuple.

    """

    def __init__(self, interpolation=None):
        super(InterpolationPropertyHolder, self).__init__()
        self.interpolation = validate_parameter(interpolation, ALLOWED_INTERPOLATIONS, "bilinear", name="interpolation")

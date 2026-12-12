"""Transforms, which change the size or the layout of the data: flipping, padding, cropping and resizing."""

import numbers
import random
import math

import cv2
import numpy as np

from ..core import (
    BaseTransform,
    DataContainer,
    InterpolationPropertyHolder,
    Keypoints,
    PaddingPropertyHolder,
)
from ..constants import (
    ALLOWED_CROPS,
    ALLOWED_INTERPOLATIONS,
    ALLOWED_PADDINGS,
)
from ..utils import (
    distance_map_border,
    distance_map_handler,
    img_shape_checker,
    mask_handler,
    tps_backward_map,
    tps_forward_points,
    validate_numeric_range_parameter,
)


def _to_int(value):
    """Converts an integer number of NumPy (e.g. ``numpy.int64``) into a built-in ``int``. Other values stay as is."""
    return int(value) if isinstance(value, numbers.Integral) else value


def _signed(pts_data):
    """Returns the coordinates in a type, which is wide enough for the arithmetic of the transforms, so that the
    integer types (8 and 16 bit ones, unsigned ones) do not overflow or wrap around.

    Integers become ``int64``, and ``uint64`` becomes ``float64``. The result is always a copy, so the coordinates of
    the caller stay unchanged.
    """
    if pts_data.dtype == np.uint64:
        return pts_data.astype(np.float64)
    if pts_data.dtype.kind in "iu":
        return pts_data.astype(np.int64)
    return pts_data.copy()


def _to_ints(value):
    """Converts the integer numbers of NumPy in an integer or in a tuple / list of them into built-in ``int``."""
    if isinstance(value, (tuple, list)):
        return type(value)(_to_int(v) for v in value)
    return _to_int(value)


_MIN_SIDE = 2
"""The smallest size of a side of the data, which SOLT supports."""


def _validate_size(owner, name, value, keep_int=False):
    """Validates a target size: ``None``, an int or a pair of ints ``(width, height)``, each at least 2.

    NumPy integers are accepted and converted to ``int``, ``bool`` is rejected. A list becomes a tuple. An int
    becomes a pair, unless ``keep_int`` is ``True``.
    """
    if value is None:
        return None
    expected = f"{owner}: {name} must be an int or a pair of int (width, height), each >= {_MIN_SIDE}"
    if isinstance(value, list):
        value = tuple(value)
    items = value if isinstance(value, tuple) else (value,)
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Integral):
            raise TypeError(f"{expected}, got {value!r} of type {type(value).__name__}")
    value = _to_ints(value)
    items = value if isinstance(value, tuple) else (value,)
    if isinstance(value, tuple) and len(value) != 2:
        raise ValueError(f"{expected}, got {value!r}")
    if any(item < _MIN_SIDE for item in items):
        raise ValueError(f"{expected}, got {value!r}")
    if isinstance(value, int) and not keep_int:
        return (value, value)
    return value


class Flip(BaseTransform):
    """
    Random Flipping transform.

    Parameters
    ----------
    p : float
        Probability of flip
    axis : int
        Axis of flip. Here, 1 stands for horizontal flipping, 0 stands for the vertical one. -1 stands for
        both axes.
    data_indices : tuple of int or None
        Indices of the items of the data, to which the transform is applied. If None, it is applied to all of them.
    """

    serializable_name = "flip"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, axis=1, data_indices=None):
        super(Flip, self).__init__(p=p, data_indices=data_indices)
        if axis not in [-1, 0, 1]:
            raise ValueError(f"Flip: axis must be one of -1, 0, 1, got {axis!r}")

        self.axis = axis

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if self.axis == 1 and img.ndim == 3 and img.shape[2] in (2, 3, 4):
            return cv2.flip(img, 1)
        return self._flip(img)

    def _flip(self, arr: np.ndarray):
        # NumPy keeps the shape and the type of any array (bool, int64, float16), unlike OpenCV
        if self.axis == 0:
            return np.ascontiguousarray(arr[::-1, ...])
        elif self.axis == 1:
            return np.ascontiguousarray(arr[:, ::-1, ...])
        return np.ascontiguousarray(arr[::-1, ::-1, ...])

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        return self._flip(mask)

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return self._flip(dmap)

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        # We should guarantee that we do not change the original data.
        pts_data = _signed(pts.data)
        if self.axis == 0:
            pts_data[:, 1] = pts.height - 1 - pts_data[:, 1]
        elif self.axis == 1:
            pts_data[:, 0] = pts.width - 1 - pts_data[:, 0]
        else:
            pts_data[:, 1] = pts.height - 1 - pts_data[:, 1]
            pts_data[:, 0] = pts.width - 1 - pts_data[:, 0]

        return Keypoints(pts=pts_data, height=pts.height, width=pts.width)


class ConditionalFlip(Flip):
    """
    Flips like :class:`Flip`, but only when the data, as this transform gets it, passes ``when_any``.

    ``when_any`` is a list of rules, and any one of them is enough. A rule is a list of conditions, and all of them are
    needed. A condition is a dict ``{"mask": i, "labels": [...], "min_pixels": n}``, which holds when the item
    number ``i`` of the data container, which must be a mask, has at least ``n`` pixels (1 by default) with any of
    the ``labels``. The position counts all the items, like ``data_indices``: for ``'IMM'`` the masks are 1 and 2.
    The transform flips with the probability ``p`` times that of the rule holding, i.e. ``p`` if some rule holds and
    0 otherwise. The condition is checked on the data at the point of the pipeline, where this transform is applied.

    The labels are kept as they are, so this is for the flips which have nothing to relabel, e.g. upside down
    (``axis=0``), unlike a left-right flip of the left and right organs.

    Parameters
    ----------
    p : float
        Probability of a flip, if a rule holds.
    axis : int
        Axis of flip. Here, 1 stands for horizontal flipping, 0 stands for the vertical one. -1 stands for
        both axes.
    when_any : list
        The list of rules, each of which is a list of conditions, e.g.
        ``[[{"mask": 1, "labels": [2, 3], "min_pixels": 50}], [{"mask": 2, "labels": [1]}]]``. It must not be empty.
    data_indices : tuple of int or None
        Indices of the items of the data, to which the flip is applied. If None, it is applied to all of them.
        This does not change the items which are checked by the conditions.
    """

    serializable_name = "conditional_flip"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, axis=0, when_any=None, data_indices=None):
        super(ConditionalFlip, self).__init__(p=p, axis=axis, data_indices=data_indices)
        self.when_any = self._parse_rules(when_any)

    @staticmethod
    def _parse_rules(when_any):
        name = "ConditionalFlip: when_any"
        if not isinstance(when_any, (list, tuple)):
            raise TypeError(f"{name} must be a list of rules, got {when_any!r}")
        if len(when_any) == 0:
            raise ValueError(f"{name} must have at least one rule, got {when_any!r}")
        rules = []
        for rule in when_any:
            if not isinstance(rule, (list, tuple)):
                raise TypeError(f"{name} must be a list of rules, each a list of conditions, got the rule {rule!r}")
            if len(rule) == 0:
                raise ValueError(f"{name}: every rule must have at least one condition, got {rule!r}")
            rules.append([ConditionalFlip._parse_condition(c) for c in rule])
        return rules

    @staticmethod
    def _parse_condition(condition):
        name = "ConditionalFlip: when_any"
        if not isinstance(condition, dict):
            raise TypeError(
                f"{name}: a condition must be a dict with the keys mask, labels, min_pixels, got {condition!r}"
            )
        unknown = set(condition) - {"mask", "labels", "min_pixels"}
        if unknown or not {"mask", "labels"} <= set(condition):
            raise ValueError(
                f"{name}: a condition needs the keys mask and labels, and may have min_pixels, got {condition!r}"
            )

        def integer(key, value, minimum):
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name}: {key} must be an integer, got {value!r}")
            if value < minimum:
                raise ValueError(f"{name}: {key} must be at least {minimum}, got {value!r}")
            return int(value)

        labels = condition["labels"]
        if not isinstance(labels, (list, tuple, np.ndarray)):
            raise TypeError(f"{name}: labels must be a list of integers, got {labels!r}")
        if len(labels) == 0:
            raise ValueError(f"{name}: labels must not be empty, got {labels!r}")
        return {
            "mask": integer("mask", condition["mask"], 0),
            "labels": [integer("labels", v, np.iinfo(np.int64).min) for v in labels],
            "min_pixels": integer("min_pixels", condition.get("min_pixels", 1), 1),
        }

    def holds(self, data: DataContainer) -> bool:
        """Whether any of the rules holds for the data."""
        items = [(item, t) for item, t, _ in data]

        def present(condition):
            index = condition["mask"]
            if index >= len(items):
                raise ValueError(
                    f"ConditionalFlip: a condition refers to the item {index}, but the data container has "
                    f"{len(items)} items"
                )
            item, t = items[index]
            if t != "M":
                raise ValueError(
                    f"ConditionalFlip: a condition needs the item {index} to be a mask, got the item type {t!r}"
                )
            return int(np.isin(item, condition["labels"]).sum()) >= condition["min_pixels"]

        return any(all(present(c) for c in rule) for rule in self.when_any)

    def sample_transform(self, data: DataContainer):
        super(ConditionalFlip, self).sample_transform(data)
        self.state_dict["flip"] = self.holds(data)

    def apply(self, data: DataContainer):
        return super(ConditionalFlip, self).apply(data) if self.state_dict["flip"] else data


class Pad(BaseTransform, PaddingPropertyHolder):
    """
    Transformation, which pads the input to a given size

    Parameters
    ----------
    pad_to : tuple or int or None
        Target size ``(width_new, height_new)``, each side at least 2 pixels. If ``int``, the target is square.
        The padding is computed using the following equations, where ``w`` and ``h`` are the width and the height
        of the data. A side, which is already larger than the target, stays as is.

        * ``left_pad = (pad_to[0] - w) // 2``
        * ``right_pad = (pad_to[0] - w) // 2 + (pad_to[0] - w) % 2``
        * ``top_pad = (pad_to[1] - h) // 2``
        * ``bottom_pad = (pad_to[1] - h) // 2 + (pad_to[1] - h) % 2``

        The odd extra pixel goes to the right and to the bottom. The centre ``Crop`` uses the same offsets
        (``(w - crop_to[0]) // 2``), so ``Crop`` of the original size undoes ``Pad`` exactly.

    padding : str
        Padding type. Reflective padding cannot be used with keypoints or bounding boxes.

    See also
    --------
    solt.constants.ALLOWED_PADDINGS

    Notes
    -----
    Images, masks and distance maps need at least 2 pixels per side.

    """

    serializable_name = "pad"
    """How the class should be stored in the registry"""

    def __init__(self, pad_to=None, padding=None):
        BaseTransform.__init__(self, p=1)
        PaddingPropertyHolder.__init__(self, padding)

        pad_to = _validate_size("Pad", "pad_to", pad_to)

        self.pad_to = pad_to

    def _creates_padding(self):
        return self.pad_to is not None

    def sample_transform(self, data: DataContainer):
        if self.pad_to is not None:
            h, w = super(Pad, self).sample_transform(data)

            pad_w = (self.pad_to[0] - w) // 2
            pad_h = (self.pad_to[1] - h) // 2

            pad_h_top = pad_h
            pad_h_bottom = pad_h + (self.pad_to[1] - h) % 2

            pad_w_left = pad_w
            pad_w_right = pad_w + (self.pad_to[0] - w) % 2

            if pad_h < 0:
                pad_h_top = 0
                pad_h_bottom = 0

            if pad_w < 0:
                pad_w_left = 0
                pad_w_right = 0

            self.state_dict = {
                "pad_h": (pad_h_top, pad_h_bottom),
                "pad_w": (pad_w_left, pad_w_right),
            }

    def _apply_img_or_mask(self, img: np.ndarray, settings: dict, is_distance_map=False):
        if self.pad_to is None:
            return img
        pad_h_top, pad_h_bottom = self.state_dict["pad_h"]
        pad_w_left, pad_w_right = self.state_dict["pad_w"]
        padding = ALLOWED_PADDINGS[self.padding[0]]

        if settings["padding"][1] == "strict":
            padding = ALLOWED_PADDINGS[settings["padding"][0]]

        value = 0
        if is_distance_map:
            padding, value = distance_map_border(padding, settings)

        return cv2.copyMakeBorder(img, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right, padding, value=value)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return self._apply_img_or_mask(img, settings)

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        if self.pad_to is None:
            return self._apply_img_or_mask(mask, settings)
        return self._process_mask(mask, settings)

    @mask_handler
    def _process_mask(self, mask: np.ndarray, settings: dict):
        return self._apply_img_or_mask(mask, settings)

    @distance_map_handler
    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return self._apply_img_or_mask(dmap, settings, is_distance_map=True)

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        if self.pad_to is None:
            return pts
        if self.padding[0] != "z":
            raise ValueError(f"Pad: padding must be 'z' for keypoints, got {self.padding[0]!r}")
        pts_data = _signed(pts.data)

        pad_h_top, pad_h_bottom = self.state_dict["pad_h"]
        pad_w_left, pad_w_right = self.state_dict["pad_w"]

        pts_data[:, 0] += pad_w_left
        pts_data[:, 1] += pad_h_top

        return Keypoints(
            pts_data,
            pad_h_top + pts.height + pad_h_bottom,
            pad_w_left + pts.width + pad_w_right,
        )


class Resize(BaseTransform, InterpolationPropertyHolder):
    """
    Transformation, which resizes the input to a given size

    Parameters
    ----------
    resize_to : list or tuple or int or None
        Target size ``(width_new, height_new)``, each side at least 2 pixels. If ``int``, the output is square, unless
        ``keep_ar`` is ``True``.
    interpolation : str
        Interpolation type.
    keep_ar : bool
        Whether or not to keep the aspect ratio for non-squared images. Only used when ``resize_to`` is an ``int``.
    height_first : bool
        Used only if ``keep_ar`` is ``True`` and ``resize_to`` is an ``int``. If ``True``, the height is resized to
        ``resize_to`` and the width is computed from the original aspect ratio. If ``False``, the width is resized
        to ``resize_to`` and the height is computed from the original aspect ratio.

    See also
    --------
    solt.constants.ALLOWED_INTERPOLATIONS

    """

    serializable_name = "resize"
    """How the class should be stored in the registry"""

    def __init__(self, resize_to=None, interpolation="bilinear", keep_ar=False, height_first=True):
        BaseTransform.__init__(self, p=1)
        InterpolationPropertyHolder.__init__(self, interpolation=interpolation)
        resize_to = _validate_size("Resize", "resize_to", resize_to, keep_int=True)

        self.resize_to = resize_to
        self.keep_ar = keep_ar
        self.height_first = height_first

    def _handle_resize(self, h, w):
        resize_to = self.resize_to
        # Handling the non-square case
        if isinstance(resize_to, int):
            if h != w and self.keep_ar:
                # resize_to is (width, height)
                # Every side has at least two pixels, even if the image is very elongated
                if self.height_first:
                    resize_to = (max(2, int(self.resize_to * w / h)), self.resize_to)
                else:
                    resize_to = (self.resize_to, max(2, int(self.resize_to * h / w)))
            else:
                resize_to = (resize_to, resize_to)

        return resize_to

    def _apply_img_or_mask(self, img: np.ndarray, settings: dict):
        if self.resize_to is None:
            return img
        interp = ALLOWED_INTERPOLATIONS[self.interpolation[0]]
        if settings["interpolation"][1] == "strict":
            interp = ALLOWED_INTERPOLATIONS[settings["interpolation"][0]]

        resize_to = self._handle_resize(img.shape[0], img.shape[1])

        return cv2.resize(img, resize_to, interpolation=interp)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return self._apply_img_or_mask(img, settings)

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        if self.resize_to is None:
            return self._apply_img_or_mask(mask, settings)
        return self._process_mask(mask, settings)

    @mask_handler
    def _process_mask(self, mask: np.ndarray, settings: dict):
        return self._apply_img_or_mask(mask, settings)

    @distance_map_handler
    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        if self.resize_to is None:
            return dmap
        h, w = dmap.shape[:2]
        resize_to = self._handle_resize(h, w)
        # Distances change by the square root of the area change
        scale = math.sqrt(resize_to[0] / w * resize_to[1] / h)
        return self._apply_img_or_mask(dmap * scale, settings)

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        if self.resize_to is None:
            return pts
        resize_x, resize_y = self._handle_resize(pts.height, pts.width)
        # resize_points returns new coordinates, the input ones stay unchanged
        pts_data = Resize.resize_points(pts.data, resize_x / pts.width, resize_y / pts.height)
        return Keypoints(pts_data, resize_y, resize_x)

    @staticmethod
    def resize_points(pts_data, scale_x, scale_y):
        """
        Resizes the coordinates of points (``Nx2``, x and y). The points are the centres of pixels, so the same
        mapping as in ``cv2.resize`` keeps them aligned with the image.
        """
        # astype makes a copy, so the input coordinates stay unchanged
        pts_data = pts_data.astype(float)
        pts_data[:, 0] = (pts_data[:, 0] + 0.5) * scale_x - 0.5
        pts_data[:, 1] = (pts_data[:, 1] + 0.5) * scale_y - 0.5
        return pts_data


class Crop(BaseTransform):
    """
    Center / Random / Corner crop transform.

    Object performs center, random or corner cropping depending on the parameters. The center and the four corner
    crops make the five crops, which are often used for test-time augmentation.

    Parameters
    ----------
    crop_to : tuple or int or None
        Size of the crop ``(width_new, height_new)``, each side at least 2 pixels. If ``int``, then a square crop will
        be made. A crop larger than the data raises ``ValueError`` when it is applied.
    crop_mode : str
        Crop mode. Can be ``'c'`` - center, ``'r'`` - random, or a corner: ``'lt'`` - left top, ``'rt'`` - right top,
        ``'lb'`` - left bottom and ``'rb'`` - right bottom. The centre crop starts at ``(w - crop_to[0]) // 2`` and
        ``(h - crop_to[1]) // 2``, i.e. at the left and top padding of ``Pad``, so it undoes ``Pad``.

    See also
    --------
    solt.constants.ALLOWED_CROPS

    Notes
    -----
    To avoid copying, the cropped images, masks and distance maps are views of the input arrays.

    """

    serializable_name = "crop"
    """How the class should be stored in the registry"""

    def __init__(self, crop_to=None, crop_mode="c"):
        super(Crop, self).__init__(p=1, data_indices=None)

        crop_to = _validate_size("Crop", "crop_to", crop_to)
        if crop_to is not None and crop_mode not in ALLOWED_CROPS:
            raise ValueError(f"Crop: crop_mode must be one of {sorted(ALLOWED_CROPS)}, got {crop_mode!r}")

        self.crop_to = crop_to
        self.crop_mode = crop_mode

    def sample_transform(self, data: DataContainer):
        h, w = super(Crop, self).sample_transform(data)
        if self.crop_to is not None:
            if self.crop_to[0] > w or self.crop_to[1] > h:
                raise ValueError(
                    f"Crop: crop_to must not exceed the image size (width, height) = {(w, h)}, got {self.crop_to}"
                )

            if self.crop_mode == "r":
                self.state_dict["x"] = int(random.random() * (w - self.crop_to[0] + 1))
                self.state_dict["y"] = int(random.random() * (h - self.crop_to[1] + 1))
            elif self.crop_mode == "c":
                # The same offset, which Pad uses for its left and top padding, so that Crop undoes Pad
                self.state_dict["x"] = (w - self.crop_to[0]) // 2
                self.state_dict["y"] = (h - self.crop_to[1]) // 2
            else:
                # Corner crops: the first letter is the horizontal position, the second one is the vertical one
                self.state_dict["x"] = 0 if self.crop_mode[0] == "l" else w - self.crop_to[0]
                self.state_dict["y"] = 0 if self.crop_mode[1] == "t" else h - self.crop_to[1]

    def __crop_img_or_mask(self, img_mask):
        if self.crop_to is not None:
            return img_mask[
                self.state_dict["y"] : self.state_dict["y"] + self.crop_to[1],
                self.state_dict["x"] : self.state_dict["x"] + self.crop_to[0],
            ]
        return img_mask

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return self.__crop_img_or_mask(img)

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        return self.__crop_img_or_mask(mask)

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return self.__crop_img_or_mask(dmap)

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        if self.crop_to is None:
            return pts
        pts_data = _signed(pts.data)
        x, y = self.state_dict["x"], self.state_dict["y"]

        pts_data[:, 0] -= x
        pts_data[:, 1] -= y

        return Keypoints(pts_data, self.crop_to[1], self.crop_to[0])


class RandomResizedCrop(BaseTransform, InterpolationPropertyHolder):
    """Random resized crop transform.

    Random cropping of a random size with a random aspect ratio, and then resizes the crop to a
    target size.

    Parameters
    ----------
    resize_to : tuple or int or None
        Size of the crop ``(width_new, height_new)``, each side at least 2 pixels. If ``int``, then a square crop will
        be made.
    scale : tuple of float or None
        Range of size of the origin size cropped. If None, then default Imagenet values are used -- ``(0.08, 1.0)``.
    ratio : tuple of float or None
        Range of the aspect ratio. If None, then default Imagenet values are used -- ``(3 / 4., 4 / 3.)``.
    interpolation : str or tuple or None
        Interpolation type of the resize. See ``solt.constants.ALLOWED_INTERPOLATIONS``.

    """

    serializable_name = "random_resized_crop"
    """How the class should be stored in the registry"""

    def __init__(self, resize_to, scale=None, ratio=None, interpolation="bilinear"):
        BaseTransform.__init__(self, p=1)
        InterpolationPropertyHolder.__init__(self, interpolation=interpolation)
        self.scale = validate_numeric_range_parameter(scale, (0.08, 1.0), min_val=0, max_val=1, name="scale")
        self.ratio = validate_numeric_range_parameter(ratio, (0.75, 1.3333333333333333), min_val=0, name="ratio")
        if self.ratio[0] == 0:
            raise ValueError(f"RandomResizedCrop: ratio must be positive, got {ratio!r}")
        resize_to = _validate_size("RandomResizedCrop", "resize_to", resize_to)

        self.resize_to = resize_to

    def sample_transform(self, data: DataContainer):
        h, w = super(RandomResizedCrop, self).sample_transform(data)
        area = h * w

        for _attempt in range(10):
            target_area = random.uniform(*self.scale) * area
            log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
            aspect_ratio = math.exp(random.uniform(*log_ratio))

            new_w = int(round(math.sqrt(target_area * aspect_ratio)))
            new_h = int(round(math.sqrt(target_area / aspect_ratio)))

            if 0 < new_w <= w and 0 < new_h <= h:
                i = random.randint(0, h - new_h)
                j = random.randint(0, w - new_w)
                self.state_dict.update(
                    {
                        "crop_to": (new_w, new_h),
                        "y": i,
                        "x": j,
                    }
                )
                return

        # Fallback to central crop
        new_h, new_w = h, w
        in_ratio = w / h
        if in_ratio < min(self.ratio):
            new_w = w
            new_h = max(2, int(round(new_w / min(self.ratio))))
        elif in_ratio > max(self.ratio):
            new_h = h
            new_w = max(2, int(round(new_h * max(self.ratio))))

        i = (h - new_h) // 2
        j = (w - new_w) // 2

        self.state_dict.update(
            {
                "crop_to": (new_w, new_h),
                "y": i,
                "x": j,
            }
        )

    def _apply_img_or_mask(self, img: np.ndarray, settings: dict):
        img = img[
            self.state_dict["y"] : self.state_dict["y"] + self.state_dict["crop_to"][1],
            self.state_dict["x"] : self.state_dict["x"] + self.state_dict["crop_to"][0],
        ]
        if self.resize_to is None:
            return img
        interp = ALLOWED_INTERPOLATIONS[self.interpolation[0]]
        if settings["interpolation"][1] == "strict":
            interp = ALLOWED_INTERPOLATIONS[settings["interpolation"][0]]

        return cv2.resize(img, self.resize_to, interpolation=interp)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return self._apply_img_or_mask(img, settings)

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        if self.resize_to is None:
            return self._apply_img_or_mask(mask, settings)
        return self._process_mask(mask, settings)

    @mask_handler
    def _process_mask(self, mask: np.ndarray, settings: dict):
        return self._apply_img_or_mask(mask, settings)

    @distance_map_handler
    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        if self.resize_to is not None:
            w_crop, h_crop = self.state_dict["crop_to"]
            # Distances change by the square root of the area change
            dmap = dmap * math.sqrt(self.resize_to[0] / w_crop * self.resize_to[1] / h_crop)
        return self._apply_img_or_mask(dmap, settings)

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        crop_w, crop_h = self.state_dict["crop_to"]
        pts_data = pts.data.astype(float)
        pts_data[:, 0] -= self.state_dict["x"]
        pts_data[:, 1] -= self.state_dict["y"]
        if self.resize_to is None:
            return Keypoints(pts_data, crop_h, crop_w)

        new_w, new_h = self.resize_to
        return Keypoints(Resize.resize_points(pts_data, new_w / crop_w, new_h / crop_h), new_h, new_w)


class ThinPlateSpline(BaseTransform):
    """
    Distorts an image and its masks alike with a thin-plate spline, which is smooth.

    The spline goes through a ``k x k`` grid of control points, where ``k`` is drawn from ``grid_sizes``. Each control
    point is moved by up to ``magnitude`` of the spacing between the control points along each axis, so a coarse grid
    bends broadly and a fine one wobbles locally and less. The image is resampled bilinearly, the masks by the nearest
    neighbour (the labels stay labels), and the area outside of the
    frame is black. The size of the data does not change.

    Keypoints move to where the content of the image under them goes: the point ``p`` goes to such ``q``, that the
    spline of the image takes ``q`` back to ``p`` (found by the Newton iterations, so there is no systematic error
    between the keypoints and the image). The edges of a bounding box bend, so every edge of a box is moved at
    ``16`` points, and the new box is the one enclosing them; the boxes are clipped to the image and dropped as usual
    (see ``Stream``). Distance maps are not supported (``NotImplementedError``): the distances change under the warp.

    The transform keeps the maps of the warp (two ``float32`` arrays of the size of the image) until the next call.

    Parameters
    ----------
    grid_sizes : int or tuple of int
        Numbers of control points on a side, from which one is drawn at random for every call, each at least 2 (at
        least 3 with ``fix_border``).
    magnitude : float
        How far a control point moves, as a fraction of the spacing of the grid, from 0 (no change) to
        less than 0.5.
    fix_border : bool
        Whether to keep the outer ring of the control points still, and to pin the edges between them as well, so the
        frame stays put and nothing from outside is pulled in.
    p : float
        Probability of applying this transform.
    data_indices : tuple of int or None
        Indices of the items of the data, to which the transform is applied. If None, it is applied to all of them.

    """

    serializable_name = "tps"
    """How the class should be stored in the registry"""

    _OUTLINE_POINTS_PER_EDGE = 16

    def __init__(self, grid_sizes=(3, 5), magnitude=0.1, fix_border=True, p=0.5, data_indices=None):
        super(ThinPlateSpline, self).__init__(p=p, data_indices=data_indices)
        if isinstance(grid_sizes, (int, np.integer)) and not isinstance(grid_sizes, (bool, np.bool_)):
            grid_sizes = (grid_sizes,)
        if not isinstance(grid_sizes, (tuple, list)) or len(grid_sizes) == 0:
            raise TypeError(
                f"ThinPlateSpline: grid_sizes must be an int or a non-empty tuple of int, got {grid_sizes!r}"
            )
        for k in grid_sizes:
            if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
                raise TypeError(f"ThinPlateSpline: grid_sizes must contain integers, got {grid_sizes!r}")
        if not isinstance(fix_border, (bool, np.bool_)):
            raise TypeError(f"ThinPlateSpline: fix_border must be a bool, got {fix_border!r}")
        if isinstance(magnitude, (bool, np.bool_)) or not isinstance(magnitude, numbers.Real):
            raise TypeError(f"ThinPlateSpline: magnitude must be a number, got {magnitude!r}")
        self.grid_sizes = tuple(int(k) for k in grid_sizes)
        self.fix_border = bool(fix_border)
        self.magnitude = float(magnitude)
        if min(self.grid_sizes) < 2:
            raise ValueError(f"ThinPlateSpline: grid_sizes must be at least 2, got {self.grid_sizes}")
        if self.fix_border and min(self.grid_sizes) < 3:
            raise ValueError(
                f"ThinPlateSpline: grid_sizes must be at least 3 with fix_border, as no point could move otherwise, "
                f"got {self.grid_sizes}"
            )
        if not 0 <= self.magnitude < 0.5:
            raise ValueError(
                f"ThinPlateSpline: magnitude must be from 0 to 0.5 (of the spacing of the points), got {magnitude!r}"
            )

    def sample_transform(self, data: DataContainer):
        h, w = super(ThinPlateSpline, self).sample_transform(data)
        k = random.choice(self.grid_sizes)
        xs, ys = np.linspace(0, w - 1, k), np.linspace(0, h - 1, k)
        sx, sy = (w - 1) / (k - 1), (h - 1) / (k - 1)
        src, dst = [], []
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                border = i in (0, k - 1) or j in (0, k - 1)
                if self.fix_border and border:
                    continue
                src.append((x, y))
                dst.append(
                    (
                        x + random.uniform(-self.magnitude, self.magnitude) * sx,
                        y + random.uniform(-self.magnitude, self.magnitude) * sy,
                    )
                )
        if self.fix_border:
            # The spline is global: pinning only the control points of the border lets the edges bend between them, so
            # the edges are pinned four times as densely
            bx, by = np.linspace(0, w - 1, 4 * (k - 1) + 1), np.linspace(0, h - 1, 4 * (k - 1) + 1)
            still = {(x, 0.0) for x in bx} | {(x, float(h - 1)) for x in bx}
            still |= {(0.0, y) for y in by} | {(float(w - 1), y) for y in by}
            src += sorted(still)
            dst += sorted(still)
        src, dst = np.array(src), np.array(dst)
        # The image and the masks share the maps, so they agree exactly. The maps are evaluated about every eighth of
        # the spacing of the points, which is within ~0.6 pixels of the exact spline
        map_x, map_y = tps_backward_map(src, dst, h, w, step=int(np.clip(min(sx, sy) / 8, 4, 16)))
        if self.fix_border:
            # The pinned edges map to themselves, but the spline overshoots them by a hundredth of a pixel just inside,
            # which would blend a little black into the edge pixels of the image
            map_x, map_y = np.clip(map_x, 0, w - 1), np.clip(map_y, 0, h - 1)
        self.state_dict.update({"k": k, "src": src, "dst": dst, "map_x": map_x, "map_y": map_y})

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return cv2.remap(
            img,
            self.state_dict["map_x"],
            self.state_dict["map_y"],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    @mask_handler
    def _apply_mask(self, mask: np.ndarray, settings: dict):
        return cv2.remap(
            mask,
            self.state_dict["map_x"],
            self.state_dict["map_y"],
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        raise NotImplementedError("ThinPlateSpline does not support distance maps!")

    def _apply_pts(self, pts: Keypoints, settings: dict):
        moved = tps_forward_points(self.state_dict["src"], self.state_dict["dst"], pts.data)
        return Keypoints(moved, pts.height, pts.width)

    def _box_outline(self, boxes: np.ndarray):
        # The edges of a box bend, so the four corners do not enclose the warped box: the whole outline is moved
        t = np.arange(self._OUTLINE_POINTS_PER_EDGE) / self._OUTLINE_POINTS_PER_EDGE
        x0, y0, x1, y1 = (boxes[:, i, None] for i in range(4))
        top = np.stack([x0 + (x1 - x0) * t, y0 + 0 * t], axis=-1)
        right = np.stack([x1 + 0 * t, y0 + (y1 - y0) * t], axis=-1)
        bottom = np.stack([x1 - (x1 - x0) * t, y1 + 0 * t], axis=-1)
        left = np.stack([x0 + 0 * t, y1 - (y1 - y0) * t], axis=-1)
        return np.concatenate([top, right, bottom, left], axis=1)

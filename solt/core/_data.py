"""Container of the data, which is augmented together."""

import copy
import numbers

import numpy as np
import torch

from solt.constants import (
    ALLOWED_IMAGE_DTYPES,
    ALLOWED_MASK_DTYPES,
    ALLOWED_INTERPOLATIONS,
    ALLOWED_PADDINGS,
    ALLOWED_TYPES,
)
from solt.utils import validate_parameter

from ._annotations import BoundingBoxes, Keypoints

_ARRAY_ITEMS = {"I": "image", "M": "mask", "D": "distance_map"}
_IMAGE_DTYPE_NAMES = sorted(dtype.name for dtype in ALLOWED_IMAGE_DTYPES)
_DICT_KEYS = (
    "image",
    "images",
    "mask",
    "masks",
    "distance_map",
    "distance_maps",
    "keypoints",
    "keypoints_array",
    "bboxes",
    "bboxes_array",
    "label",
    "labels",
)


_DICT_ITEMS = (
    ("I", "image", "images"),
    ("M", "mask", "masks"),
    ("D", "distance_map", "distance_maps"),
    ("P", "keypoints", "keypoints_array"),
    ("B", "bboxes", "bboxes_array"),
    ("L", "label", "labels"),
)
_PLURAL_KEYS = ("images", "masks", "distance_maps", "keypoints_array", "bboxes_array")


class DataContainer(object):
    """
    Data container to encapsulate different types of data, such as images, bounding boxes, etc.

    With a PyTorch ``DataLoader`` and ``num_workers > 0``, seed ``random`` and also ``torch.manual_seed`` for
    reproducible augmentations. On macOS, OpenCV 5 crashes in forked workers, if the parent already used OpenCV: use
    the ``spawn`` start method. See ``solt.core.Stream``.

    The container itself is iterable according to the format.
    Data container assumes the same coordinate system for all the items it is storing.
    For instance, the behavior shown below is not supported:

    .. highlight:: python
    .. code-block:: python

        from solt.core import DataContainer
        import numpy as np

        img1 = np.ones((100, 100, 3), dtype=np.uint8)
        img2 = np.ones((110, 110, 3), dtype=np.uint8)
        trf_img = DataContainer.from_dict({'images': (img1, img2)})

    Parameters
    ----------
    data : tuple
        Data items stored in a tuple. Images, masks and distance maps must be ``numpy.ndarray`` objects. Images are
        ``HxW``, ``HxWx1`` or ``HxWx3`` arrays (1 or 3 channels, other numbers raise ``ValueError``) of the dtype
        ``uint8`` or ``uint16`` (``solt.constants.ALLOWED_IMAGE_DTYPES``), other dtypes (e.g. ``bool``, ``int16``,
        ``float32``) raise ``TypeError``. Masks are ``HxW`` or ``HxWx1`` arrays of the dtype ``uint8`` or ``uint16``
        (``solt.constants.ALLOWED_MASK_DTYPES``), i.e. they have one channel with up to 255 or 65535 classes: other
        dtypes raise ``TypeError`` and other numbers of channels ``ValueError`` (pass every channel as a separate
        mask). Distance maps are floating point ``HxW`` or
        ``HxWx1`` arrays, i.e. they have exactly one channel: pass every label as a separate distance map (``'D'``
        item).
        The height and the width of every item (and of the frame of keypoints and boxes) must be at least 2 pixels.
    fmt : str
        Data format. Example: 'IMMM' - image and three masks. See ``solt.constants.ALLOWED_TYPES``.
    transform_settings : dict or None
        Settings for each data item. At this stage, the settings include padding and interpolation, and for
        distance maps also the fill value.
        The key in this dict corresponds to the index of the element in the given data tuple.
        The value is another dict, which has all the settings. Segmentation masks have nearest neighbor interpolation
        by default, this can be changed manually if needed.
        Example: ``transform_settings={0:{'interpolation':'bilinear'}, 1: {'interpolation':'bicubic'}}``

        Bounding boxes (``'B'``) are clipped to the image, when a container is created, i.e. after every transform.

        Distance maps (``'D'``), e.g. signed distance fields, are floating point arrays ``HxW`` or ``HxWxC``.
        They have bilinear interpolation by default, and their values are rescaled when a transform changes the
        scale of the image (the rescaling is exact for similarity transforms and approximate otherwise).
        The zero padding would create a false object boundary, so a distance map is padded with its ``fill``
        value instead, if it is set, and with its edge values otherwise.
        Example: ``transform_settings={1: {'fill': 100.0}}``

        Labels (``'L'``) may have a name, ``{'name': 'view'}``, by which ``ConditionalStream`` reads them, every name
        once. ``from_dict`` names them from a dict under ``labels``, and ``to_torch`` returns them the same way.
        Example: ``transform_settings={1: {'name': 'view'}}``

    """

    def __init__(self, data, fmt, transform_settings=None):
        if not isinstance(fmt, str):
            raise TypeError(f"DataContainer: fmt must be a str, got {type(fmt).__name__}")

        if len(fmt) == 1 and not isinstance(data, tuple):
            if not isinstance(data, list):
                data = (data,)
            else:
                raise TypeError("DataContainer: data must be a tuple of items, got list")

        if not isinstance(data, tuple):
            raise TypeError(f"DataContainer: data must be a tuple of items, got {type(data).__name__}")

        for t in fmt:
            if t not in ALLOWED_TYPES:
                raise TypeError(f"DataContainer: fmt must consist of the characters {sorted(ALLOWED_TYPES)}, got {t!r}")

        if len(data) != len(fmt):
            raise ValueError(
                f"DataContainer: data must have as many items as fmt has characters, "
                f"got {len(data)} items and fmt={fmt!r} ({len(fmt)} characters)"
            )

        if transform_settings is not None:
            if not isinstance(transform_settings, dict):
                raise TypeError(
                    f"DataContainer: transform_settings must be a dict or None, got {type(transform_settings).__name__}"
                )
            if not set(transform_settings).issubset(range(len(data))):
                raise ValueError(
                    f"DataContainer: the keys of transform_settings must be item indices in [0, {len(data) - 1}], "
                    f"got {sorted(transform_settings, key=repr)}"
                )
        else:
            transform_settings = {}

        # Element-wise settings. They are parsed into a new dict, so that the caller's dict stays untouched
        # and can be re-used. If no settings provided for certain items, they will be created
        parsed_settings = {}
        for idx in range(len(data)):
            item_settings = transform_settings.get(idx, {})
            if not isinstance(item_settings, dict):
                raise TypeError(
                    f"DataContainer: transform_settings[{idx}] must be a dict, got {type(item_settings).__name__}"
                )
            item_settings = dict(item_settings)

            if "name" in item_settings:
                if fmt[idx] != "L":
                    raise TypeError(
                        f"DataContainer: transform_settings[{idx}] must have a name for labels ('L') only, "
                        f"got it for the type {fmt[idx]!r}"
                    )
                if not isinstance(item_settings["name"], str) or not item_settings["name"]:
                    raise TypeError(
                        f"DataContainer: the name of the label {idx} must be a non-empty str, "
                        f"got {item_settings['name']!r}"
                    )

            if fmt[idx] in ("I", "M", "D"):
                val = {"I": None, "M": ("nearest", "strict"), "D": ("bilinear", "strict")}[fmt[idx]]
                item_settings["interpolation"] = self._parse_item_setting(
                    item_settings, "interpolation", ALLOWED_INTERPOLATIONS, "bilinear", val
                )
                item_settings["padding"] = self._parse_item_setting(item_settings, "padding", ALLOWED_PADDINGS, "z")
            else:
                if "interpolation" in item_settings or "padding" in item_settings:
                    raise TypeError(
                        f"DataContainer: transform_settings[{idx}] must not have interpolation and padding "
                        f"for items of the type {fmt[idx]!r}, which are set for the types 'I', 'M' and 'D' only"
                    )

            if fmt[idx] == "D":
                item_settings["fill"] = self._parse_fill(item_settings)
            elif "fill" in item_settings:
                raise TypeError(
                    f"DataContainer: transform_settings[{idx}] must have a fill value for distance maps ('D') only, "
                    f"got it for the type {fmt[idx]!r}"
                )

            parsed_settings[idx] = item_settings
        transform_settings = parsed_settings
        names = [s["name"] for s in transform_settings.values() if "name" in s]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"DataContainer: every label must have its own name, got {duplicates} more than once")

        # The content outside of the image is lost, so the bounding boxes are clipped to it after every transform
        data = tuple(
            item.clipped() if t == "B" and isinstance(item, BoundingBoxes) else item for item, t in zip(data, fmt)
        )

        self.__data = data
        self.__fmt = fmt
        self.__transform_settings = transform_settings

        self.__imagenet_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        self.__imagenet_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

        self.validate()

    @staticmethod
    def _parse_item_setting(item_settings, name, allowed_modes, default_value, value_if_missing=None):
        """
        Parses a single item-wise setting, e.g. interpolation.

        A plain value (e.g. ``'bilinear'``) is set by the user for this very item, so it becomes strict.
        An already parsed value (e.g. ``('bilinear', 'inherit')``), which comes from another ``DataContainer``,
        is kept as is.
        """
        if name not in item_settings:
            return validate_parameter(value_if_missing, allowed_modes, default_value, str, True, name=name)

        value = item_settings[name]
        if not isinstance(value, (tuple, list)):
            value = (value, "strict")
        return validate_parameter(value, allowed_modes, default_value, str, True, name=name)

    @staticmethod
    def _parse_fill(item_settings):
        """
        Parses the fill value of a distance map. ``None`` (default) means that the edge values are used for padding.
        """
        fill = item_settings.get("fill")
        if fill is None:
            return None
        if not isinstance(fill, numbers.Real) or isinstance(fill, (bool, np.bool_)):
            raise TypeError(f"DataContainer: fill must be a number or None, got {fill!r}")
        if not np.isfinite(fill):
            raise ValueError(f"DataContainer: fill must be finite, got {fill!r}")
        return fill

    def validate(self):
        prev_h = None
        prev_w = None
        # Let's make sure that all the objects have the same coordinate frame
        data = self
        for obj, t, settings in data:
            if t in _ARRAY_ITEMS:
                name = _ARRAY_ITEMS[t]
                if not isinstance(obj, np.ndarray):
                    raise TypeError(f"DataContainer: {name} must be a numpy.ndarray, got {type(obj).__name__}")
                if t == "I" and obj.dtype not in ALLOWED_IMAGE_DTYPES:
                    raise TypeError(
                        f"DataContainer: {name} must have one of the dtypes {_IMAGE_DTYPE_NAMES}, got {obj.dtype.name}"
                    )
                if t == "M" and obj.dtype not in ALLOWED_MASK_DTYPES:
                    raise TypeError(
                        f"DataContainer: {name} must have one of the dtypes {_IMAGE_DTYPE_NAMES}, got {obj.dtype.name}"
                    )
                if t == "D" and not np.issubdtype(obj.dtype, np.floating):
                    raise TypeError(
                        f"DataContainer: {name} must be a floating point numpy.ndarray, got {obj.dtype.name}"
                    )
                if obj.ndim not in (2, 3):
                    raise ValueError(
                        f"DataContainer: {name} must be an HxW or HxWxC array, got {obj.ndim} dimensions "
                        f"(shape {obj.shape})"
                    )
                channels = 1 if obj.ndim == 2 else obj.shape[2]
                if t == "I" and channels not in (1, 3):
                    raise ValueError(
                        f"DataContainer: {name} must have 1 or 3 channels (HxW, HxWx1 or HxWx3), got {channels} "
                        f"(shape {obj.shape})"
                    )
                if t == "M" and channels != 1:
                    raise ValueError(
                        f"DataContainer: {name} must have 1 channel (HxW or HxWx1), got {channels} "
                        f"(shape {obj.shape}); pass every channel as a separate mask ('M' item)"
                    )
                if t == "D" and channels != 1:
                    raise ValueError(
                        f"DataContainer: {name} must have 1 channel (HxW or HxWx1), got {channels} "
                        f"(shape {obj.shape}); pass every channel as a separate distance map ('D' item)"
                    )

            if t == "B" and not isinstance(obj, BoundingBoxes):
                raise TypeError(f"DataContainer: bboxes must be a BoundingBoxes object, got {type(obj).__name__}")
            if t == "P":
                if not isinstance(obj, Keypoints):
                    raise TypeError(f"DataContainer: keypoints must be a Keypoints object, got {type(obj).__name__}")
                if obj.data is None:
                    raise ValueError("DataContainer: keypoints must have an array of points, got Keypoints(None)")

            if t in ("M", "I", "D"):
                h = obj.shape[0]
                w = obj.shape[1]
            elif t == "P" or t == "B":
                if obj.height is None or obj.width is None:
                    raise ValueError(
                        f"DataContainer: keypoints must have a coordinate frame (height and width), got "
                        f"height={obj.height!r}, width={obj.width!r}; give an image to the container or pass "
                        f"the height and the width to Keypoints"
                    )
                h = obj.height
                w = obj.width
            else:  # Labels: they have no size
                continue

            if h < 2 or w < 2:
                raise ValueError(
                    f"DataContainer: the height and the width of the items must be at least 2 pixels, got {h}x{w} "
                    f"(the item of the type {t!r}); images with a side of 1 pixel are not supported"
                )

            if prev_h is None:
                prev_h = h
            else:
                if prev_h != h:
                    raise ValueError(
                        f"DataContainer: all the items must have the same height, got {prev_h} and {h} "
                        f"(the item of the type {t!r})"
                    )

            if prev_w is None:
                prev_w = w
            else:
                if prev_w != w:
                    raise ValueError(
                        f"DataContainer: all the items must have the same width, got {prev_w} and {w} "
                        f"(the item of the type {t!r})"
                    )

        return prev_h, prev_w

    def copy(self):
        """
        Returns a copy of the container, in which all the arrays are copied as well. Transforms may modify the
        arrays in place, so a copy keeps the original data unchanged.

        Returns
        -------
        out : DataContainer
            Copy of the container

        """
        data = []
        for item, t, _ in self:
            if t in ("I", "M", "D"):
                data.append(item.copy())
            elif t == "P":
                data.append(Keypoints(item.data.copy(), item.height, item.width))
            elif t == "B":
                labels = None if item.labels is None else item.labels.copy()
                unclipped = None if item.unclipped is item.data else item.unclipped.copy()
                data.append(
                    BoundingBoxes(item.data.copy(), item.height, item.width, labels=labels, unclipped=unclipped)
                )
            else:
                data.append(copy.copy(item))
        return DataContainer(tuple(data), self.data_format, self.transform_settings)

    def filter_bboxes(self, bboxes_before, max_area_loss=0.9, max_outside=0.5):
        """
        Drops the bounding boxes, which exceed the limits, together with their labels. See ``BoundingBoxes.filtered``.
        ``Stream`` does this at the end of its call, and a single transform does the same with the default limits,
        if it returns torch tensors.

        Parameters
        ----------
        bboxes_before : list of BoundingBoxes
            Bounding boxes of the container before the transforms, in the same order.
        max_area_loss : float or None
            See ``Stream``.
        max_outside : float or None
            See ``Stream``.

        Returns
        -------
        out : DataContainer
            Data container with the filtered bounding boxes.

        """
        items = []
        bboxes_before = iter(bboxes_before)
        for item, t, _ in self:
            if t == "B":
                item = item.filtered(next(bboxes_before), max_area_loss, max_outside)
            items.append(item)
        return DataContainer(tuple(items), self.data_format, self.transform_settings)

    @property
    def data_format(self):
        return self.__fmt

    @property
    def data(self):
        return self.__data

    @property
    def transform_settings(self):
        return self.__transform_settings

    @property
    def label_names(self):
        """The named labels: a dict from the name of each to its position among the items."""
        return {s["name"]: idx for idx, s in self.__transform_settings.items() if "name" in s}

    def label(self, name):
        """
        Returns the value of a named label.

        Parameters
        ----------
        name : str
            The name of the label, e.g. ``'view'`` of ``{'labels': {'view': 'lateral'}}``.

        Returns
        -------
        out : object
            The label.

        """
        names = self.label_names
        if name not in names:
            raise KeyError(f"DataContainer: no label named {name!r}, the named labels are {sorted(names)}")
        return self.__data[names[name]]

    @staticmethod
    def from_dict(data):
        """
        Creates a data container from a dictionary.

        If data is a dict, then the ``solt.core.DataContainer`` will be created so that the
        ``image`` data will be stored first. Subsequently, multiple images under the key ``images``
        will be stored. The same applies to masks (first ``mask`` and then ``masks``),
        distance maps (``distance_map`` and ``distance_maps``), labels (``label`` and ``labels``),
        the keypoints (``keypoints`` and ``keypoints_array``) and the bounding boxes (``bboxes`` and
        ``bboxes_array``). The bounding boxes must be stored in ``solt.core.BoundingBoxes`` objects.
        You must use ``solt.core.Keypoints`` object here. Labels will always be stored last.

        For example, if the input ``dict`` looks like this: ``d = {'label': l1, 'image': i1, 'mask': m1}`` or
        ``d = {'mask': m1, 'image': i1, 'label': l1}``, the ``DataContainer`` will convert this
        into ``solt.core.DataContainer((i1, m1, l1), 'IML')``. The order of the types is images, masks, distance maps,
        keypoints, bounding boxes and labels.

        More complex case:

        .. highlight:: python
        .. code-block:: python

            d = {'image': i1, 'masks': (m1, m2, m3, m4), 'labels': (l1, l2, l3, l4, l5),
            'keypoints': solt.core.Keypoints(k, h, w)}
            dc_from_dict = solt.core.DataContainer.from_dict(d)

        will be equivalent to

        .. highlight:: python
        .. code-block:: python

            dc = solt.core.DataContainer((i1, m1, m2, m3, m4, solt.core.Keypoints(k, h, w), l1, l2, l3, l4, l5),
            'IMMMMPLLLLL').


        Named labels are a dict under ``labels``: ``{'image': i1, 'labels': {'view': 'pa', 'kl': 2}}`` becomes
        ``DataContainer((i1, 'pa', 2), 'ILL', {1: {'name': 'view'}, 2: {'name': 'kl'}})``, and they cannot be mixed
        with ``label``.

        Please note, that when you create DataContainer using such a simplified interface,
        you cannot setup the transform parameters per item. Use a proper constructor instead.

        Parameters
        ----------
        data : dict
            Data stored in a dictionary

        Returns
        -------
        out : solt.core.DataContainer
            Newly instantiated data container object
        """
        if not isinstance(data, dict):
            raise TypeError(f"DataContainer.from_dict: data must be a dict, got {type(data).__name__}")
        unknown = [key for key in data if key not in _DICT_KEYS]
        if unknown:
            raise ValueError(
                f"DataContainer.from_dict: the keys of data must be among {list(_DICT_KEYS)}, got {unknown}"
            )
        if not data:
            raise ValueError(f"DataContainer.from_dict: data must have at least one of the keys {list(_DICT_KEYS)}")

        for key in _PLURAL_KEYS:
            if key in data and not isinstance(data[key], (list, tuple)):
                raise TypeError(
                    f"DataContainer.from_dict: {key} must be a list or a tuple of items, got "
                    f"{type(data[key]).__name__}; use the singular key for a single item"
                )
        labels = data.get("labels")
        named = isinstance(labels, dict)
        if (
            "labels" in data
            and not named
            and (
                not isinstance(labels, (list, tuple, np.ndarray))
                or (isinstance(labels, np.ndarray) and labels.ndim == 0)
            )
        ):
            raise TypeError(
                f"DataContainer.from_dict: labels must be a dict of named labels, a list, a tuple or a numpy.ndarray, "
                f"got {type(data['labels']).__name__}; use the key 'label' for a single label"
            )
        if named:
            if "label" in data:
                raise ValueError(
                    "DataContainer.from_dict: named labels (a dict under 'labels') cannot be mixed with 'label'"
                )
            if not labels:
                raise ValueError("DataContainer.from_dict: the dict of named labels must not be empty")
            for name in labels:
                if not isinstance(name, str) or not name:
                    raise TypeError(f"DataContainer.from_dict: the names of labels must be non-empty str, got {name!r}")

        dc_content = []
        dc_format = []
        settings = {}
        # The order of the types: images, masks, distance maps, keypoints, bounding boxes and labels
        for fmt, single, plural in _DICT_ITEMS:
            if single in data:
                dc_content.append(data[single])
                dc_format.append(fmt)
            if plural in data:
                if fmt == "L" and named:
                    for name, value in labels.items():
                        settings[len(dc_content)] = {"name": name}
                        dc_content.append(value)
                        dc_format.append(fmt)
                    continue
                dc_content.extend(data[plural])
                dc_format.extend(fmt * len(data[plural]))

        return DataContainer(tuple(dc_content), "".join(dc_format), settings or None)

    def wrap_mean_std(self, img, mean, std):
        channels = img.size(0)
        return (
            self._wrap_statistic(mean, "mean", channels),
            self._wrap_statistic(std, "std", channels),
        )

    @staticmethod
    def _wrap_statistic(value, name, channels):
        """Converts the mean or the std into a float32 tensor ``Cx1x1``, and raises clear errors for wrong ones."""
        if isinstance(value, torch.Tensor):
            if value.dtype != torch.float32:
                raise TypeError(
                    f"DataContainer.wrap_mean_std: {name} must be a float32 tensor, got a tensor of the dtype "
                    f"{value.dtype}"
                )
            if value.shape not in ((channels,), (channels, 1, 1)):
                raise ValueError(
                    f"DataContainer.wrap_mean_std: {name} must be a tensor of the shape ({channels},) or "
                    f"({channels}, 1, 1) (one value per channel), got shape {tuple(value.shape)}"
                )
            return value.view(channels, 1, 1)
        if not isinstance(value, (tuple, list, np.ndarray)):
            raise TypeError(
                f"DataContainer.wrap_mean_std: {name} must be a tuple, list, np.ndarray or float32 torch.Tensor, "
                f"got {type(value).__name__}"
            )
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf":
                raise TypeError(
                    f"DataContainer.wrap_mean_std: {name} must contain numbers, got the dtype {value.dtype}"
                )
            if value.size != channels:
                raise ValueError(
                    f"DataContainer.wrap_mean_std: {name} must have {channels} values (one per channel), "
                    f"got shape {value.shape}"
                )
            return torch.from_numpy(value).reshape(channels, 1, 1).float()
        for x in value:
            if not isinstance(x, numbers.Real):
                raise TypeError(f"DataContainer.wrap_mean_std: {name} must contain numbers, got {x!r}")
        if len(value) != channels:
            raise ValueError(
                f"DataContainer.wrap_mean_std: {name} must have {channels} values (one per channel), got {len(value)}"
            )
        return torch.tensor(value).view(channels, 1, 1).float()

    def to_torch(self, as_dict=False, scale_keypoints=True, normalize=False, mean=None, std=None):
        """
        This method converts the DataContainer Content into a dict or a list PyTorch objects

        Masks and distance maps become ``float32`` tensors (masks ``1xHxW``): label ids above ``2**24`` would be
        rounded, but ``uint8`` and ``uint16`` masks are far below. The ``data_indices`` of the transforms index the
        items of the container (all types, in the order of the format), not only the images: for ``'MII'``,
        ``data_indices=(1,)`` selects the first image.

        Images are converted to ``CxHxW`` tensors in the 0-1 range: ``uint8`` images are divided by 255 and
        ``uint16`` images by 65535.

        Parameters
        ----------
        as_dict : bool
            Whether to return the result as a dictionary. If a single item is present, then the singular naming
            will be used. If plural, then the plural will be used. The items will be stored and
            sorted a similar manner to the method ``from_dict``: images, masks, distance maps, keypoints_array,
            bounding boxes and labels. Bounding boxes become dicts with ``boxes`` (``Nx4`` ``float32`` tensor in the
            VOC format, in pixels) and ``labels`` (``int64`` tensor for integer labels), the target format of the
            detection models of torchvision.
            The same applies to a singular case/
        scale_keypoints : bool
            Whether to scale keypoints to 0-1 range. ``True`` by default.
        normalize : bool
            Whether to subtract the mean and divide by the std
        mean : None or tuple of float or np.ndarray or torch.FloatTensor
            Mean to subtract. A 1-D tensor is treated like a tuple. If None, then the ImageNet mean will be
            subtracted. For 1-channel images, the average of the ImageNet mean over the channels is used.
        std : None or tuple of float or np.ndarray or torch.FloatTensor
            Std to divide by. A 1-D tensor is treated like a tuple. If None, then the ImageNet std will be used.
            For 1-channel images, the average of the ImageNet std over the channels is used.
        """
        # The transforms may produce a frame, which is not supported, e.g. an image with a side of one pixel
        self.validate()
        res_dict = {
            "images": list(),
            "masks": list(),
            "distance_maps": list(),
            "keypoints_array": list(),
            "bboxes_array": list(),
            "labels": list(),
        }
        not_as_dict = []
        named_labels = {}
        for idx, (el, f) in enumerate(zip(self.__data, self.__fmt)):
            if f == "I":
                if el.ndim == 2:
                    # HxW (grayscale) -> HxWx1
                    el = el[:, :, np.newaxis]
                el = el.transpose((2, 0, 1))
                if el.dtype == np.uint16:
                    img = torch.from_numpy(np.ascontiguousarray(el, dtype=np.float32)).div(65535.0)
                else:
                    # Arrays with negative strides, e.g. reversed channels, cannot be converted into tensors
                    img = torch.from_numpy(np.ascontiguousarray(el)).div(255.0)
                if normalize:
                    # The defaults are per image, as they depend on the number of channels
                    img_mean, img_std = self.__imagenet_mean, self.__imagenet_std
                    if img.size(0) == 1:
                        img_mean, img_std = img_mean.mean(0, keepdim=True), img_std.mean(0, keepdim=True)
                    img_mean, img_std = self.wrap_mean_std(
                        img, img_mean if mean is None else mean, img_std if std is None else std
                    )

                    img.sub_(img_mean)
                    img.div_(img_std)
                res_dict["images"].append(img)
                not_as_dict.append(img)

            elif f == "M" or f == "D":
                # HxW -> 1xHxW, HxWxC -> CxHxW
                el = el[np.newaxis] if el.ndim == 2 else el.transpose((2, 0, 1))
                # Always a copy, so that in-place operations with the tensor do not change the (read-only) array
                mask = torch.from_numpy(np.array(el, dtype=np.float32, order="C"))
                res_dict["masks" if f == "M" else "distance_maps"].append(mask)
                not_as_dict.append(mask)
            elif f == "P":
                # astype always copies, so the scaling below does not change the keypoints of the container
                landmarks = torch.from_numpy(el.data.astype(np.float32))
                if scale_keypoints:
                    landmarks[:, 0] /= el.width - 1
                    landmarks[:, 1] /= el.height - 1
                res_dict["keypoints_array"].append(landmarks)
                not_as_dict.append(landmarks)
            elif f == "B":
                # The target format of the detection models of torchvision
                target = {"boxes": torch.from_numpy(el.data.astype(np.float32))}
                if el.labels is not None:
                    if np.issubdtype(el.labels.dtype, np.integer) or np.issubdtype(el.labels.dtype, np.bool_):
                        target["labels"] = torch.from_numpy(el.labels.astype(np.int64))
                    elif np.issubdtype(el.labels.dtype, np.floating):
                        target["labels"] = torch.from_numpy(el.labels)
                    else:
                        target["labels"] = el.labels.tolist()
                res_dict["bboxes_array"].append(target)
                not_as_dict.append(target)
            else:  # Labels, the only type left: the types are validated
                name = self.__transform_settings[idx].get("name")
                if name is None:
                    res_dict["labels"].append(el)
                else:
                    named_labels[name] = el
                not_as_dict.append(el)
        if not as_dict:
            if len(not_as_dict) == 1:
                return not_as_dict[0]
            return not_as_dict

        res = self.remap_results_dict(res_dict)
        if named_labels:
            # The named labels come back as they went in: a dict under 'labels'
            if "labels" in res:
                raise ValueError(
                    "DataContainer.to_torch: the named labels and several unnamed ones cannot both be returned as "
                    "'labels' of a dict"
                )
            res["labels"] = named_labels
        return res

    @staticmethod
    def remap_results_dict(res_dict):
        res = {}
        if len(res_dict["images"]) == 1:
            res["image"] = res_dict["images"][0]
        elif len(res_dict["images"]) > 1:
            res["images"] = res_dict["images"]

        if len(res_dict["masks"]) == 1:
            res["mask"] = res_dict["masks"][0]
        elif len(res_dict["masks"]) > 1:
            res["masks"] = res_dict["masks"]

        if len(res_dict["distance_maps"]) == 1:
            res["distance_map"] = res_dict["distance_maps"][0]
        elif len(res_dict["distance_maps"]) > 1:
            res["distance_maps"] = res_dict["distance_maps"]

        if len(res_dict["keypoints_array"]) == 1:
            res["keypoints"] = res_dict["keypoints_array"][0]
        elif len(res_dict["keypoints_array"]) > 1:
            res["keypoints_array"] = res_dict["keypoints_array"]

        if len(res_dict["bboxes_array"]) == 1:
            res["bboxes"] = res_dict["bboxes_array"][0]
        elif len(res_dict["bboxes_array"]) > 1:
            res["bboxes_array"] = res_dict["bboxes_array"]

        if len(res_dict["labels"]) == 1:
            res["label"] = res_dict["labels"][0]
        elif len(res_dict["labels"]) > 1:
            res["labels"] = res_dict["labels"]
        return res

    def __getitem__(self, idx):
        """
        Returns a data item and its type using index.

        Parameters
        ----------
        idx : int
            Index of an element to return according to the specified format

        Returns
        -------
        out : tuple
            Data item (e.g. numpy.ndarray), its type, e.g. 'I' - image and the transform settings,
            e.g. interpolation

        """
        return self.__data[idx], self.__fmt[idx], self.__transform_settings[idx]

    def __len__(self):
        return len(self.__data)

    @staticmethod
    def _items_equal(first, second):
        """Compares two data items of the same type. The result does not depend on the order of the arguments."""
        if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
            return isinstance(first, np.ndarray) and isinstance(second, np.ndarray) and np.array_equal(first, second)
        if isinstance(first, torch.Tensor) or isinstance(second, torch.Tensor):
            return isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor) and torch.equal(first, second)
        return first == second

    def __eq__(self, other):
        """
        Compares the formats and the items of the containers. The transform settings are not compared.
        A container is not equal to objects of other types.
        """
        if not isinstance(other, DataContainer):
            return False
        if self.data_format != other.data_format:
            return False
        return all(self._items_equal(d1, d2) for d1, d2 in zip(self.data, other.data))

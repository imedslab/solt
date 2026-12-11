from functools import wraps
import json
import math
import numbers
import os
import yaml
import inspect

import cv2
import numpy as np
from scipy import ndimage


class Serializable(object):
    """
    Base class of the objects, which can be serialized and deserialized: transforms and streams.

    A class is added to the registry, when it defines its own ``serializable_name`` in the class body. Two different
    classes must not have the same name (``ValueError``), so that a class cannot silently replace a built-in one.

    A subclass, which does not define its own ``serializable_name``, inherits the one of its parent. It is not added
    to the registry, so it is serialized under the name of the parent, and ``from_dict``, ``from_json`` and
    ``from_yaml`` restore the parent class (``solt.transforms.Flip`` for ``class MyFlip(Flip)``), not the subclass.
    Give the subclass its own ``serializable_name`` to get it back.
    """

    registry = {}
    serializable_name = None
    """How the class should be stored in the registry. If ``None`` (default), the transform is not added."""

    def __init__(self):
        pass

    def to_dict(self):
        """
        Method returns a dict, describing the object sufficiently enough to reconstruct it
        back.

        Returns
        -------
        out : dict
            A dict, ready for json serialization. NumPy numbers and arrays are converted to the built-in types.

        """

        d = {}
        argspec = inspect.getfullargspec(self.__class__)

        for item in self.__dict__.items():
            if item[0] not in argspec.args:
                continue
            if hasattr(item[1], "to_dict") and isinstance(item[1], Serializable):
                # This situation is only possible when we serialize the stream
                d[item[0]] = {item[1].__class__.serializable_name: item[1].to_dict()}
            elif item[0] != "transforms":
                d[item[0]] = _to_builtin(item[1])
            elif isinstance(item[1], (tuple, list)) and item[0] == "transforms":
                d[item[0]] = [{x.__class__.serializable_name: x.to_dict()} for x in item[1]]

        return d

    def to_yaml(self, filename=None):
        """Writes a Serializable object into a file. If the filename is None,
        then this function just returns a string.

        Parameters
        ----------
        filename : str or pathlib.Path or None
            Path to the .yaml file.
        Returns
        -------
        out : str
            Serialized object
        """
        res = yaml.safe_dump({self.__class__.serializable_name: self.to_dict()})
        if filename is not None:
            with open(filename, "w") as f:
                f.write(res)

        return res

    def to_json(self, filename=None):
        """Writes a Serializable object into a json file. If the filename is None,
        then this function returns a string.


        Parameters
        ----------
        filename : str or pathlib.Path or None

        Returns
        -------
        out : str
            Serialized object

        """
        res = json.dumps({self.__class__.serializable_name: self.to_dict()}, indent=4)
        if filename is not None:
            with open(filename, "w") as f:
                f.write(res)

        return res

    def __init_subclass__(cls, **kwargs):
        super(Serializable, cls).__init_subclass__(**kwargs)
        # Only the classes, which define their own name, are registered: a subclass without it would replace its parent
        name = cls.__dict__.get("serializable_name")
        if name is None:
            return
        registered = cls.registry.get(name)
        # The same class defined again, e.g. when a module is reloaded, replaces the old one
        if registered is not None and (registered.__module__, registered.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise ValueError(
                f"{cls.__qualname__}: serializable_name must be unique, got {name!r}, "
                f"which is used by {registered.__module__}.{registered.__qualname__}"
            )
        cls.registry[name] = cls


def _to_builtin(value):
    """Converts NumPy numbers and arrays, also within lists and tuples, to the built-in types."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return type(value)(_to_builtin(x) for x in value)
    return value


def from_dict(transforms):
    """Deserializes a transform or a stream stored in a dict.

    Parameters
    ----------
    transforms : dict
        Transforms

    Returns
    -------
    out : Serializable
        An instance of the class, which is stored under the key of the dict, e.g. solt.core.Stream.

    """

    if not isinstance(transforms, dict):
        raise TypeError(f"from_dict: transforms must be a dict, got {type(transforms).__name__}")
    if len(transforms) != 1:
        raise ValueError(f"from_dict: transforms must be a dict with one key, got {list(transforms)}")
    ((t, kwargs),) = transforms.items()

    if not isinstance(kwargs, dict):
        raise TypeError(f"from_dict: the arguments of {t!r} must be a dict, got {kwargs!r}")
    # The arguments are collected in a new dict, so that the given one stays unchanged and can be loaded again
    kwargs = dict(kwargs)
    if "transforms" in kwargs:
        if not isinstance(kwargs["transforms"], (list, tuple)):
            raise TypeError(f"from_dict: transforms of {t!r} must be a list, got {kwargs['transforms']!r}")
        kwargs["transforms"] = [from_dict(x) for x in kwargs["transforms"]]
    if "affine_transforms" in kwargs:
        kwargs["affine_transforms"] = from_dict(kwargs["affine_transforms"])
    # JSON and YAML have no tuples, and the transforms do not accept a list here
    if isinstance(kwargs.get("data_indices"), list):
        kwargs["data_indices"] = tuple(kwargs["data_indices"])
    if t in Serializable.registry:
        cls = Serializable.registry[t]
    else:
        raise ValueError(f"from_dict: the key of transforms must be a registered transform, got {t!r}")

    return cls(**kwargs)


def from_json(s):
    """Allows to deserialize transforms from a json file.

    Parameters
    ----------
    s : str or pathlib.Path
        Json string or path to a file. The path can be stored as a string or as a pathlib object. A path, which ends
        with ``.json``, is always read as a file (a missing one raises ``FileNotFoundError``). Any other string is
        read as a file if such a file exists, and parsed as JSON otherwise. If it is neither, ``ValueError`` is
        raised.

    Returns
    -------
    s : Serializable
        A serializable object

    """

    s = str(s)

    if s.endswith(".json") or os.path.isfile(s):
        with open(s, "r") as f:
            d = json.load(f)
    else:
        try:
            d = json.loads(s)
        except json.JSONDecodeError as e:
            shown = s if len(s) <= 100 else s[:40] + "..." + s[-40:]
            raise ValueError(
                f"from_json: s must be a valid JSON string or a path to an existing file, got {shown!r} ({e})"
            ) from None

    return from_dict(d)


def from_yaml(s):
    """Allows to deserialize transforms from a yaml file.

    Parameters
    ----------
    s : str or pathlib.Path
        Yaml string or path to a ``.yaml`` or ``.yml`` file. Path can be stored as a string or as a pathlib object.
        A missing file raises ``FileNotFoundError``.

    Returns
    -------
    s : Serializable
        A serializable object

    """
    s = str(s)
    if s.endswith((".yaml", ".yml")):
        with open(s, "r") as f:
            d = yaml.safe_load(f.read())
    else:
        d = yaml.safe_load(s)

    return from_dict(d)


def img_shape_checker(method):
    """Decorator to ensure that the image has always 3 dimensions: WxHC

    Parameters
    ----------
    method : _apply_img method of BaseTransform

    Returns
    -------
    out : method of a class
        Result

    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        res = method(self, *args, **kwargs)
        if len(res.shape) == 2:
            h, w = res.shape
            return res.reshape((h, w, 1))
        elif len(res.shape) != 3:
            raise ValueError(
                f"{method.__name__}: the result must be an HxW or HxWxC array, got {len(res.shape)} dimensions "
                f"(shape {res.shape})"
            )

        return res

    return wrapper


def distance_map_handler(method):
    """Decorator for the ``_apply_distance_map`` methods of transforms.

    It makes sure that the result has the same dtype and the same number of dimensions as the input:

    * ``float16`` distance maps are processed in ``float32``, since most of OpenCV does not support ``float16``.
    * A channel axis of size 1, which OpenCV drops, is restored.

    Parameters
    ----------
    method : _apply_distance_map method of BaseTransform

    Returns
    -------
    out : method of a class
        Result

    """

    @wraps(method)
    def wrapper(self, dmap, settings):
        dtype = dmap.dtype
        if dtype == np.float16:
            dmap = dmap.astype(np.float32)

        res = method(self, dmap, settings)
        if dmap.ndim == 3 and res.ndim == 2:
            res = res[:, :, np.newaxis]
        return res.astype(dtype, copy=False)

    return wrapper


def mask_handler(method):
    """Decorator for the ``_apply_mask`` methods of transforms, which process masks with OpenCV.

    It makes sure that the result has the same dtype and the same number of dimensions as the input:

    * ``bool`` masks are processed as ``uint8``, ``float16`` ones as ``float32``.
    * ``int64`` masks are processed as ``int32``, the widest integers of OpenCV. Values outside of its range raise
      ``ValueError``, so they cannot get silently corrupted.
    * A channel axis of size 1, which OpenCV drops, is restored.

    The interpolation must be the nearest one, so that no new values are created.

    Parameters
    ----------
    method : _apply_mask method of BaseTransform

    Returns
    -------
    out : method of a class
        Result

    """
    processed_as = {np.dtype(bool): np.uint8, np.dtype(np.float16): np.float32, np.dtype(np.int64): np.int32}

    @wraps(method)
    def wrapper(self, mask, settings):
        dtype = mask.dtype
        if dtype == np.int64 and mask.size:
            info = np.iinfo(np.int32)
            if mask.min() < info.min or mask.max() > info.max:
                raise ValueError(
                    f"{method.__name__}: values of int64 masks must be in the int32 range for this transform, "
                    f"got [{mask.min()}, {mask.max()}]"
                )
        if dtype in processed_as:
            mask = mask.astype(processed_as[dtype])

        res = method(self, mask, settings)
        if mask.ndim == 3 and res.ndim == 2:
            res = res[:, :, np.newaxis]
        return res.astype(dtype, copy=False)

    return wrapper


def mask_to_sdf(mask, max_distance=None, dtype=np.float32):
    """Computes the signed distance field (SDF) of a binary mask.

    The distances are in pixels: negative inside of the objects and positive outside. The pixels next to a boundary
    have the distance of 1 (or -1), i.e. the boundary (the zero level) lies half way between the inside and the
    outside pixels. The result can be augmented as a distance map (``'D'``) in a ``DataContainer``.

    A distance map in a ``DataContainer`` has exactly one channel. For a multi-label mask ``HxWxC``, this function
    returns ``HxWxC`` SDFs as a convenience, and it is up to the user to split them into ``C`` distance maps
    (``result[:, :, c]``), each of which is passed as a separate ``'D'`` item.

    Parameters
    ----------
    mask : numpy.ndarray
        Binary mask ``HxW``, or a multi-label mask ``HxWxC``, for which the SDF of every channel is computed.
        Non-zero values belong to the objects.
    max_distance : int or float or None
        If set, the distances are clipped to ``[-max_distance, max_distance]`` (truncated SDF).
    dtype : numpy.dtype
        Floating point type of the result, e.g. ``numpy.float16``.

    Returns
    -------
    out : numpy.ndarray
        SDF of the same shape as the mask. If a mask (channel) has no boundary, i.e. it is empty or full, all of its
        distances are equal to the image diagonal (or to ``max_distance`` if it is set): positive for an empty mask
        and negative for a full one.

    """
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"mask_to_sdf: mask must be a numpy.ndarray, got {type(mask).__name__}")
    if mask.ndim not in (2, 3):
        raise ValueError(
            f"mask_to_sdf: mask must be an HxW or HxWxC array, got {mask.ndim} dimensions (shape {mask.shape})"
        )
    if not np.issubdtype(np.dtype(dtype), np.floating):
        raise TypeError(f"mask_to_sdf: dtype must be a floating point type, got {np.dtype(dtype).name}")
    if max_distance is not None:
        if not isinstance(max_distance, numbers.Real) or isinstance(max_distance, bool):
            raise TypeError(f"mask_to_sdf: max_distance must be a number or None, got {max_distance!r}")
        if max_distance <= 0:
            raise ValueError(f"mask_to_sdf: max_distance must be positive, got {max_distance!r}")

    if mask.ndim == 3:
        return np.stack([mask_to_sdf(mask[:, :, c], max_distance, dtype) for c in range(mask.shape[2])], axis=-1)

    mask = mask.astype(bool)
    if mask.all() or not mask.any():
        # No boundary: every pixel is farther from it than the size of the image
        far = math.hypot(*mask.shape) if max_distance is None else max_distance
        return np.full(mask.shape, -far if mask.any() else far, dtype=dtype)

    sdf = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    if max_distance is not None:
        sdf = np.clip(sdf, -max_distance, max_distance)
    return sdf.astype(dtype)


def distance_map_border(border_mode, settings):
    """Returns the OpenCV border mode and value to pad a distance map with.

    Zero padding would create a false object boundary in a distance map. Therefore, for the zero padding mode,
    a distance map is padded with its ``fill`` value if it is set, and with its edge values otherwise.

    Parameters
    ----------
    border_mode : int
        OpenCV border mode, which the transform uses for this item.
    settings : dict
        Item-wise settings of the distance map.

    Returns
    -------
    out : tuple
        OpenCV border mode and value.

    """
    if border_mode != cv2.BORDER_CONSTANT:
        return border_mode, 0
    if settings["fill"] is None:
        return cv2.BORDER_REPLICATE, 0
    # A distance map has one channel, the other values are ignored by OpenCV
    return cv2.BORDER_CONSTANT, (float(settings["fill"]),) * 4


def validate_parameter(parameter, allowed_modes, default_value, basic_type=str, heritable=True, name="parameter"):
    """
    Validates the parameter and wraps it into a tuple with the
    inheritance option (if parameter is not a tuple already).
    In this case the parameter will become a tuple (parameter, 'inherit'),
    which will indicate that the stream settings will override this parameter.
    In case if the parameter is already a tuple specified as parameter=(value, 'strict'), then the parameter
    will not be overrided.

    Parameters
    ----------
    parameter : object
        The value of the parameter
    allowed_modes : dict or set
        Allowed values for the parameter
    default_value : object
        Default value to substitute if the parameter is None
    basic_type : type
        Type of the parameter.
    heritable : bool
        Whether to check for heretability option.
    name : str
        Name of the parameter for the error messages.

    Returns
    -------
    out : tuple
        New parameter value wrapped into a tuple.

    """

    if parameter is None:
        parameter = default_value

    if isinstance(parameter, basic_type) and heritable:
        parameter = (parameter, "inherit")

    if isinstance(parameter, list):
        parameter = tuple(parameter)

    if isinstance(parameter, tuple) and heritable:
        if len(parameter) != 2:
            raise ValueError(f"validate_parameter: {name} must be a tuple of 2 elements, got {parameter!r}")
        if not isinstance(parameter[0], basic_type):
            raise TypeError(
                f"validate_parameter: the first element of {name} must be of type {basic_type.__name__}, "
                f"got {parameter[0]!r}"
            )
        if parameter[0] not in allowed_modes:
            raise ValueError(
                f"validate_parameter: the first element of {name} must be one of {sorted(allowed_modes)}, "
                f"got {parameter[0]!r}"
            )
        if parameter[1] not in {"inherit", "strict"}:
            raise ValueError(
                f"validate_parameter: the second element of {name} must be 'inherit' or 'strict', got {parameter[1]!r}"
            )
    elif heritable:
        raise TypeError(
            f"validate_parameter: {name} must be of type {basic_type.__name__} or a tuple (value, 'inherit' or "
            f"'strict'), got {parameter!r} ({type(parameter).__name__})"
        )
    else:
        if not isinstance(parameter, basic_type):
            raise TypeError(f"validate_parameter: {name} must be of type {basic_type.__name__}, got {parameter!r}")
        if parameter not in allowed_modes:
            raise ValueError(f"validate_parameter: {name} must be one of {sorted(allowed_modes)}, got {parameter!r}")

    return parameter


def validate_numeric_range_parameter(parameter, default_val, min_val=None, max_val=None, name="parameter"):
    """Validates the range-type parameter, e.g. angle in Random Rotation.

    Parameters
    ----------
    parameter : tuple or None
        The value of the parameter. Its values can be built-in or NumPy numbers.
    default_val : object
        Default value of the parameter if it is None.
    min_val: None or float or int
        Check whether the parameter is greater or equal than this. Optional.
    max_val: None or float or int
        Check whether the parameter is less or equal than this. Optional.
    name : str
        Name of the parameter for the error messages.

    Returns
    -------
    out : tuple
        Parameter value, passed all the checks. NumPy numbers are converted to the built-in ones.

    """

    if not isinstance(default_val, tuple):
        raise TypeError(f"validate_numeric_range_parameter: default_val must be a tuple, got {default_val!r}")

    if parameter is None:
        parameter = default_val

    if isinstance(parameter, list):
        parameter = tuple(parameter)

    if not isinstance(parameter, tuple):
        raise TypeError(
            f"validate_numeric_range_parameter: {name} must be a tuple of 2 numbers or None, "
            f"got {type(parameter).__name__}"
        )

    if len(parameter) != 2:
        raise ValueError(f"validate_numeric_range_parameter: {name} must be a tuple of 2 numbers, got {parameter!r}")

    if not all(isinstance(x, (int, float, np.integer, np.floating)) for x in parameter):
        raise TypeError(f"validate_numeric_range_parameter: {name} must contain only numbers, got {parameter!r}")

    if not all(math.isfinite(x) for x in parameter):
        raise ValueError(
            f"validate_numeric_range_parameter: {name} must contain only finite numbers, got {parameter!r}"
        )

    if parameter[0] > parameter[1]:
        raise ValueError(f"validate_numeric_range_parameter: {name} must be sorted (min <= max), got {parameter!r}")
    parameter = tuple(_to_builtin(x) for x in parameter)

    if min_val is not None:
        if parameter[0] < min_val or parameter[1] < min_val:
            raise ValueError(f"validate_numeric_range_parameter: {name} must be >= {min_val}, got {parameter!r}")

    if max_val is not None:
        if parameter[0] > max_val or parameter[1] > max_val:
            raise ValueError(f"validate_numeric_range_parameter: {name} must be <= {max_val}, got {parameter!r}")

    return parameter

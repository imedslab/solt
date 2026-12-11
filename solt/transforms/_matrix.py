"""Geometric transforms defined by a transform matrix: rotations, shear, scaling, translation and projection."""

import numbers
import random
import inspect
import warnings
from functools import wraps

import numpy as np

from ..core import (
    Keypoints,
    MatrixTransform,
    Stream,
)
from ..utils import img_shape_checker, validate_numeric_range_parameter


def _to_builtin_number(value):
    """Converts NumPy numbers to the built-in ones, so that unsigned values do not overflow when negated."""
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _accepts_deprecated_ignore_state(init):
    """Lets the constructor take the removed argument ``ignore_state``, which has never had any effect, so that the old
    serialized pipelines still load. It is ignored with a ``DeprecationWarning`` and is not a part of the signature."""

    @wraps(init)
    def wrapper(self, *args, ignore_state=None, **kwargs):
        if ignore_state is not None:
            warnings.warn(
                f"{type(self).__name__}: ignore_state is deprecated and has no effect, remove it from the arguments",
                DeprecationWarning,
                stacklevel=2,
            )
        init(self, *args, **kwargs)

    wrapper.__signature__ = inspect.signature(init)
    return wrapper


def _symmetric_range(owner, name, value):
    """A single number ``x`` means the symmetric range ``(-x, x)``, which a negative number cannot define."""
    value = _to_builtin_number(value)
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(
                f"{owner}: {name} must not be negative when it is a single number (the range is (-x, x)), "
                f"got {value!r}; pass a (min, max) tuple for another range, e.g. ({value!r}, 0)"
            )
        return (-value, value)
    return value


def _scale_range(name, value):
    """A single number ``x`` is the range between 1 and ``x``. Scale factors cannot be negative."""
    value = _to_builtin_number(value)
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(
                f"Scale: {name} must not be negative when it is a single number (the range is between 1 and x), "
                f"got {value!r}; scale factors are non-negative, pass a (min, max) tuple for a range"
            )
        return (min(1, value), max(1, value))
    return value


class Rotate(MatrixTransform):
    """
    Random rotation around the center clockwise

    Parameters
    ----------
    angle_range : tuple or float or None
        Range of rotation.
        Angles in degrees. A number ``x`` means the range ``(-x, x)``: it cannot be negative, pass a ``(min, max)``
        tuple for another range, e.g. ``(-30, -10)``. If None, then angle_range=(0, 0).
    interpolation : str or tuple or None
        Interpolation type. See ``solt.constants.ALLOWED_INTERPOLATIONS``.
    padding : str or tuple or None
        Padding mode. See ``solt.constants.ALLOWED_PADDINGS``.
    p : float
        Probability of using this transform
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    """

    _default_range = (0, 0)

    serializable_name = "rotate"
    """How the class should be stored in the registry"""

    @_accepts_deprecated_ignore_state
    def __init__(
        self,
        angle_range=None,
        interpolation="bilinear",
        padding="z",
        p=0.5,
        ignore_fast_mode=False,
    ):
        super(Rotate, self).__init__(
            interpolation=interpolation,
            padding=padding,
            p=p,
            affine=True,
            ignore_fast_mode=ignore_fast_mode,
        )
        angle_range = _symmetric_range("Rotate", "angle_range", angle_range)
        self.angle_range = validate_numeric_range_parameter(angle_range, self._default_range, name="angle_range")

    def sample_angle(self):
        self.state_dict["rot"] = np.deg2rad(random.uniform(self.angle_range[0], self.angle_range[1]))
        return self.state_dict["rot"]

    def sample_transform_matrix(self, data):
        """
        Samples random rotation within specified range and saves it as an object state.

        """
        self.sample_angle()

        self.state_dict["transform_matrix"][0, 0] = np.cos(self.state_dict["rot"])
        self.state_dict["transform_matrix"][0, 1] = -np.sin(self.state_dict["rot"])
        self.state_dict["transform_matrix"][0, 2] = 0

        self.state_dict["transform_matrix"][1, 0] = np.sin(self.state_dict["rot"])
        self.state_dict["transform_matrix"][1, 1] = np.cos(self.state_dict["rot"])
        self.state_dict["transform_matrix"][1, 2] = 0

        self.state_dict["transform_matrix"][2, 0] = 0
        self.state_dict["transform_matrix"][2, 1] = 0
        self.state_dict["transform_matrix"][2, 2] = 1


class Rotate90(Rotate):
    """
    Random rotation around the center by 90 degrees.

    Parameters
    ----------
    k : int
        How many times to rotate the data. If positive, indicates the clockwise direction.
        Zero by default. NumPy integers are accepted.
    p : float
        Probability of using this transform
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    """

    serializable_name = "rotate_90"
    """How the class should be stored in the registry"""

    def __init__(self, k=0, p=0.5, ignore_fast_mode=False):
        if not isinstance(k, numbers.Integral):
            raise TypeError(f"Rotate90: k must be an integer, got {k!r} of type {type(k).__name__}")
        k = int(k)
        super(Rotate90, self).__init__(p=p, angle_range=(k * 90, k * 90), ignore_fast_mode=ignore_fast_mode)
        self.k = k

    def reset_state(self):
        super(Rotate90, self).reset_state()
        self.state_dict["fused"] = False

    def sample_transform_matrix(self, data):
        super(Rotate90, self).sample_transform_matrix(data)
        # The width and the height are swapped also if the rotation is fused with other transforms
        self.state_dict["transposed"] = self.k % 2 == 1

    def _creates_padding(self):
        # The exact rotation by 90 degrees does not create any new pixels
        return self.state_dict.get("fused", False)

    def fuse_with(self, trf):
        super(Rotate90, self).fuse_with(trf)
        self.state_dict["fused"] = True

    @staticmethod
    def _exact_unless_fused(method):
        """
        Decorator for the methods, which rotate the data exactly by 90 degrees. When other transforms are fused into
        this one (Stream with optimize_stack), the rotation is only a part of the transform matrix, so the general
        matrix transform is applied instead.
        """
        matrix_method = getattr(MatrixTransform, method.__name__)

        @wraps(method)
        def wrapper(self, item, settings):
            if self.state_dict.get("fused", False):
                return matrix_method(self, item, settings)
            return method(self, item, settings)

        return wrapper

    @img_shape_checker
    @_exact_unless_fused
    def _apply_img(self, img: np.ndarray, settings: dict):
        return np.ascontiguousarray(np.rot90(img, -self.k))

    @_exact_unless_fused
    def _apply_mask(self, mask: np.ndarray, settings: dict):
        return np.ascontiguousarray(np.rot90(mask, -self.k))

    @_exact_unless_fused
    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return np.ascontiguousarray(np.rot90(dmap, -self.k))

    @_exact_unless_fused
    def _apply_pts(self, pts: Keypoints, settings: dict):
        # The exact mapping of np.rot90, which rotates the images. A positive k rotates clockwise.
        x, y = pts.data[:, 0].astype(float), pts.data[:, 1].astype(float)
        h, w = pts.height, pts.width
        k = self.k % 4
        if k == 0:
            pts_data, h_new, w_new = np.stack([x, y], axis=1), h, w
        elif k == 1:
            pts_data, h_new, w_new = np.stack([h - 1 - y, x], axis=1), w, h
        elif k == 2:
            pts_data, h_new, w_new = np.stack([w - 1 - x, h - 1 - y], axis=1), h, w
        else:
            pts_data, h_new, w_new = np.stack([y, w - 1 - x], axis=1), w, h
        return Keypoints(pts_data, h_new, w_new)


class Shear(MatrixTransform):
    """
    Random shear around the center.

    Parameters
    ----------
    range_x : tuple or float or None
        Shearing range along X-axis.
        A number ``x`` means the range ``(-x, x)``: it cannot be negative, pass a ``(min, max)`` tuple for another
        range. If None, then range_x=(0, 0)
    range_y : tuple or float or None
        Shearing range along Y-axis. A number ``y`` means the range ``(-y, y)``, as for ``range_x``.
        If None, then range_y=(0, 0)
    interpolation : str or tuple or None
        Interpolation type. See ``solt.constants.ALLOWED_INTERPOLATIONS``.
    padding : str or tuple or None
        Padding mode. See ``solt.constants.ALLOWED_PADDINGS``.
    p : float
        Probability of using this transform
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    """

    _default_range = (0, 0)

    serializable_name = "shear"
    """How the class should be stored in the registry"""

    @_accepts_deprecated_ignore_state
    def __init__(
        self,
        range_x=None,
        range_y=None,
        interpolation="bilinear",
        padding="z",
        p=0.5,
        ignore_fast_mode=False,
    ):
        super(Shear, self).__init__(
            p=p,
            padding=padding,
            interpolation=interpolation,
            affine=True,
            ignore_fast_mode=ignore_fast_mode,
        )
        range_x = _symmetric_range("Shear", "range_x", range_x)
        range_y = _symmetric_range("Shear", "range_y", range_y)
        self.range_x = validate_numeric_range_parameter(range_x, self._default_range, name="range_x")
        self.range_y = validate_numeric_range_parameter(range_y, self._default_range, name="range_y")

    def sample_shear(self):
        self.state_dict["shear_x"] = random.uniform(self.range_x[0], self.range_x[1])
        self.state_dict["shear_y"] = random.uniform(self.range_y[0], self.range_y[1])
        return self.state_dict["shear_x"], self.state_dict["shear_y"]

    def sample_transform_matrix(self, data):
        shear_x, shear_y = self.sample_shear()

        self.state_dict["transform_matrix"][0, 0] = 1
        self.state_dict["transform_matrix"][0, 1] = shear_x
        self.state_dict["transform_matrix"][0, 2] = 0

        self.state_dict["transform_matrix"][1, 0] = shear_y
        self.state_dict["transform_matrix"][1, 1] = 1
        self.state_dict["transform_matrix"][1, 2] = 0

        self.state_dict["transform_matrix"][2, 0] = 0
        self.state_dict["transform_matrix"][2, 1] = 0
        self.state_dict["transform_matrix"][2, 2] = 1


class Scale(MatrixTransform):
    """
    Random scale transform.

    Parameters
    ----------
    range_x : tuple or float or None
        Scaling range along X-axis. Scale factors are not negative: a negative number, or a tuple with a negative
        value, raises ``ValueError``.
        If a number ``x``, then ``(min(1, x), max(1, x))`` will be used.
        If None, then range_x=(1, 1) by default.
    range_y : tuple or float or None
        Scaling range along Y-axis, defined as ``range_x``.
        If None, then range_y=(1, 1) by default.
    same : bool
        Indicates whether to use the same scaling factor for width and height.
    interpolation : str or tuple or None
        Interpolation type. See ``solt.constants.ALLOWED_INTERPOLATIONS``. None means the default one, ``bilinear``.
    padding : str or tuple or None
        Padding mode. See ``solt.constants.ALLOWED_PADDINGS``. None means the default one, ``z`` (zero padding).
    p : float
        Probability of using this transform
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    A scale, which makes a side of the recomputed frame shorter than 2 pixels, raises ``ValueError`` when the frame
    is recomputed (with keypoints or with ``ignore_fast_mode=True``).

    """

    _default_range = (1, 1)

    serializable_name = "scale"
    """How the class should be stored in the registry"""

    @_accepts_deprecated_ignore_state
    def __init__(
        self,
        range_x=None,
        range_y=None,
        same=True,
        interpolation="bilinear",
        p=0.5,
        padding=None,
        ignore_fast_mode=False,
    ):
        super(Scale, self).__init__(
            interpolation=interpolation,
            padding=padding,
            p=p,
            affine=True,
            ignore_fast_mode=ignore_fast_mode,
        )

        range_x, range_y = _scale_range("range_x", range_x), _scale_range("range_y", range_y)

        self.same = same
        self.range_x = (
            None
            if range_x is None
            else validate_numeric_range_parameter(range_x, self._default_range, min_val=0, name="range_x")
        )
        self.range_y = (
            None
            if range_y is None
            else validate_numeric_range_parameter(range_y, self._default_range, min_val=0, name="range_y")
        )

    def sample_scale(self):
        if self.range_x is None:
            scale_x = 1
        else:
            scale_x = random.uniform(self.range_x[0], self.range_x[1])

        if self.range_y is None:
            scale_y = 1
        else:
            scale_y = random.uniform(self.range_y[0], self.range_y[1])

        if self.same:
            if self.range_x is None:
                scale_x = scale_y
            else:
                scale_y = scale_x

        self.state_dict["scale_x"] = scale_x
        self.state_dict["scale_y"] = scale_y

        return scale_x, scale_y

    def sample_transform_matrix(self, data):
        scale_x, scale_y = self.sample_scale()

        self.state_dict["transform_matrix"][0, 0] = scale_x
        self.state_dict["transform_matrix"][0, 1] = 0
        self.state_dict["transform_matrix"][0, 2] = 0

        self.state_dict["transform_matrix"][1, 0] = 0
        self.state_dict["transform_matrix"][1, 1] = scale_y
        self.state_dict["transform_matrix"][1, 2] = 0

        self.state_dict["transform_matrix"][2, 0] = 0
        self.state_dict["transform_matrix"][2, 1] = 0
        self.state_dict["transform_matrix"][2, 2] = 1


class Translate(MatrixTransform):
    """
    Random Translate transform..

    Parameters
    ----------
    range_x : tuple or float or None
        Translation range along the horizontal axis in pixels (ints and floats are accepted). A number ``x`` means
        the range ``(-x, x)``: it cannot be negative, pass a ``(min, max)`` tuple for another range.
        If None, then range_x=(0, 0).
    range_y : tuple or float or None
        Translation range along the vertical axis in pixels, defined as ``range_x``.
        If None, then range_y=(0, 0).
    interpolation : str or tuple or None
        Interpolation type. See ``solt.constants.ALLOWED_INTERPOLATIONS``.
    padding : str or tuple or None
        Padding mode. See ``solt.constants.ALLOWED_PADDINGS``.
    p : float
        Probability of applying this transform.
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    """

    _default_range = (0, 0)

    serializable_name = "translate"
    """How the class should be stored in the registry"""

    @_accepts_deprecated_ignore_state
    def __init__(
        self,
        range_x=None,
        range_y=None,
        interpolation="bilinear",
        padding="z",
        p=0.5,
        ignore_fast_mode=False,
    ):
        super(Translate, self).__init__(
            interpolation=interpolation,
            padding=padding,
            p=p,
            affine=True,
            ignore_fast_mode=ignore_fast_mode,
        )
        range_x = _symmetric_range("Translate", "range_x", range_x)
        range_y = _symmetric_range("Translate", "range_y", range_y)
        self.range_x = validate_numeric_range_parameter(range_x, self._default_range, name="range_x")
        self.range_y = validate_numeric_range_parameter(range_y, self._default_range, name="range_y")

    def sample_translate(self):
        self.state_dict["translate_x"] = random.uniform(self.range_x[0], self.range_x[1])
        self.state_dict["translate_y"] = random.uniform(self.range_y[0], self.range_y[1])
        return self.state_dict["translate_x"], self.state_dict["translate_y"]

    def sample_transform_matrix(self, data):
        tx, ty = self.sample_translate()

        self.state_dict["transform_matrix"][0, 0] = 1
        self.state_dict["transform_matrix"][0, 1] = 0
        self.state_dict["transform_matrix"][0, 2] = tx

        self.state_dict["transform_matrix"][1, 0] = 0
        self.state_dict["transform_matrix"][1, 1] = 1
        self.state_dict["transform_matrix"][1, 2] = ty

        self.state_dict["transform_matrix"][2, 0] = 0
        self.state_dict["transform_matrix"][2, 1] = 0
        self.state_dict["transform_matrix"][2, 2] = 1


class Projection(MatrixTransform):
    """
    Random Projective transform.

    Takes a set of affine transforms.

    Parameters
    ----------
    affine_transforms : Stream or None
        Stream object, which has a parameterized Affine Transform.
        If None, then a zero degrees rotation matrix is instantiated.
    v_range : tuple or None
        Projective parameters range. If None, then ``v_range = (0, 0)``
    interpolation : str or tuple or None
        Interpolation type. See ``solt.constants.ALLOWED_INTERPOLATIONS``.
    padding : str or tuple or None
        Padding mode. See ``solt.constants.ALLOWED_PADDINGS``.
    p : float
        Probability of using this transform.
    ignore_fast_mode : bool
        Whether to recompute the coordinate frame also without keypoints, see ``MatrixTransform``. In a ``Stream``,
        the setting of the stream overrides it.

    A projection, which moves a corner of the image beyond the horizon (the homogeneous coordinate is not
    positive), raises ``ValueError``.

    """

    _default_range = (0, 0)

    serializable_name = "projection"
    """How the class should be stored in the registry"""

    @_accepts_deprecated_ignore_state
    def __init__(
        self,
        affine_transforms=None,
        v_range=None,
        interpolation="bilinear",
        padding="z",
        p=0.5,
        ignore_fast_mode=False,
    ):
        super(Projection, self).__init__(
            interpolation=interpolation,
            padding=padding,
            p=p,
            affine=False,
            ignore_fast_mode=ignore_fast_mode,
        )

        if affine_transforms is None:
            affine_transforms = Stream()

        if not isinstance(affine_transforms, Stream):
            raise TypeError(
                f"Projection: affine_transforms must be a Stream or None, got {type(affine_transforms).__name__}"
            )
        for trf in affine_transforms.transforms:
            if not isinstance(trf, MatrixTransform):
                raise TypeError(
                    "Projection: affine_transforms must contain only MatrixTransform, " f"got {type(trf).__name__}"
                )

        self.affine_transforms = affine_transforms
        # Projection components
        self.v_range = validate_numeric_range_parameter(v_range, self._default_range, name="v_range")

    def sample_transform_matrix(self, data):
        # Also a single transform goes through the stack, which takes its probability into account
        trfs = Stream.optimize_transforms_stack(self.affine_transforms.transforms, data)

        if len(trfs) == 0:
            transform_matrix = np.eye(3)
        else:
            transform_matrix = trfs[0].state_dict["transform_matrix"].copy()

        transform_matrix[-1, 0] = random.uniform(self.v_range[0], self.v_range[1])
        transform_matrix[-1, 1] = random.uniform(self.v_range[0], self.v_range[1])
        self.state_dict["transform_matrix"] = transform_matrix

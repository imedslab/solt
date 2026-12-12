"""Transforms of the intensities of images: brightness, contrast, gamma, colour."""

import numbers
import random

import cv2
import numpy as np
import scipy
import scipy.signal

from ..core import ImageTransform
from ..constants import ALLOWED_COLOR_CONVERSIONS
from ..utils import (
    img_shape_checker,
    validate_numeric_range_parameter,
    validate_parameter,
)

# The ratio of the intensity ranges of uint16 and uint8 images: 65535 / 255
_UINT16_SCALE = 257


def _reject_non_finite(owner, name, value):
    """Raises ``ValueError`` if a number, or a number within a tuple or a list, is NaN or infinite."""
    for item in value if isinstance(value, (tuple, list)) else (value,):
        if isinstance(item, numbers.Real) and not np.isfinite(item):
            raise ValueError(f"{owner}: {name} must be finite, got {value!r}")


def _is_real_scalar(value):
    """True for a Python or NumPy integer or float; ``bool`` and ``np.bool_`` are not numbers here."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _linear_lut(shift, contrast=1.0, dtype=np.uint8):
    """Look-up table of ``x * contrast + shift`` for all the intensities of ``dtype``, rounded and then clipped."""
    max_value = np.iinfo(dtype).max
    lut = np.arange(0, max_value + 1) * contrast + shift
    return np.clip(np.rint(lut), 0, max_value).astype(dtype)


def _apply_lut(img, lut):
    """Replaces every intensity of the image by its value in the look-up table."""
    if img.dtype == np.uint16:
        # cv2.LUT supports 8-bit images only
        return lut.take(img)
    return cv2.LUT(img, lut)


class GammaCorrection(ImageTransform):
    """
    Transform applies random gamma correction

    It supports ``uint8`` and ``uint16`` images, and keeps their dtype. The result is clipped to the range of the dtype.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    gamma_range : tuple or float or None
        Range, from which the gamma is sampled. The intensities ``x`` become ``(x / max) ** (1 / gamma) * max``, where
        ``max`` is 255 or 65535. Gamma above 1 brightens the image, and below 1 darkens it.
        If float, then ``gamma_range = (1-gamma_range, 1+gamma_range)``. If None, then ``gamma_range=(1, 1)``.
        The values must be positive.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (1, 1)

    serializable_name = "gamma_correction"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, gamma_range=0.1, data_indices=None):
        super(GammaCorrection, self).__init__(p=p, data_indices=data_indices)
        _reject_non_finite("GammaCorrection", "gamma_range", gamma_range)

        if _is_real_scalar(gamma_range):
            gamma_range = (1 - float(gamma_range), 1 + float(gamma_range))

        self.gamma_range = validate_numeric_range_parameter(gamma_range, self._default_range, 0, name="gamma_range")
        if self.gamma_range[0] == 0:
            raise ValueError(f"GammaCorrection: gamma_range must be positive, got {self.gamma_range!r}")

    def sample_transform(self, data):
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        inv_gamma = 1.0 / gamma
        lut = np.rint((np.arange(0, 256) / 255.0) ** inv_gamma * 255).astype(np.uint8)

        self.state_dict = {"gamma": gamma, "LUT": lut}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if img.dtype == np.uint16:
            lut = (np.arange(0, 65536) / 65535.0) ** (1.0 / self.state_dict["gamma"]) * 65535
            return _apply_lut(img, np.rint(lut).astype(np.uint16))
        return _apply_lut(img, self.state_dict["LUT"])


class Contrast(ImageTransform):
    """
    Transform randomly changes the contrast

    It supports ``uint8`` and ``uint16`` images, and keeps their dtype. The result is clipped to the range of the dtype.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    contrast_range : tuple or float or None
        Range, from which the multiplier of the intensities is sampled: the intensities ``x`` become ``x * contrast``,
        rounded to the nearest integer and clipped to the range of the dtype. The values must be non-negative.
        If float, then ``contrast_range = (1-contrast_range, 1+contrast_range)``. If None, then
        ``contrast_range=(1, 1)``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (1, 1)
    serializable_name = "contrast"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, contrast_range=0.1, data_indices=None):
        super(Contrast, self).__init__(p=p, data_indices=data_indices)
        self.contrast_range = Contrast.parse_contrast_range(contrast_range)

    @staticmethod
    def parse_contrast_range(contrast_range):
        """Validates the contrast range. A float ``c`` becomes ``(1 - c, 1 + c)``."""
        _reject_non_finite("Contrast", "contrast_range", contrast_range)
        if _is_real_scalar(contrast_range):
            contrast_range = (1 - float(contrast_range), 1 + float(contrast_range))
        return validate_numeric_range_parameter(contrast_range, Contrast._default_range, 0, name="contrast_range")

    def sample_transform(self, data):
        contrast_mul = random.uniform(self.contrast_range[0], self.contrast_range[1])
        self.state_dict = {"contrast_mul": contrast_mul, "LUT": _linear_lut(0, contrast_mul)}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if img.dtype == np.uint16:
            return _apply_lut(img, _linear_lut(0, self.state_dict["contrast_mul"], np.uint16))
        return _apply_lut(img, self.state_dict["LUT"])


class IntensityInversion(ImageTransform):
    """
    Randomly inverts the intensities of an image: ``max - x``, where ``max`` is 255 for ``uint8`` and 65535 for
    ``uint16`` images. The dtype is kept. Other types of data than the image are ignored.

    This is useful, for example, for radiographs, which can be stored in a way where the bones are dark on a bright
    background (``MONOCHROME1``) or bright on a dark one (``MONOCHROME2``).

    Put it before anything which fills new pixels: padding and the geometric transforms fill with black, and so
    does the prediction time, where an inverted image still gets the black padding.

    Parameters
    ----------
    p : float
        Probability of applying this transform.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    serializable_name = "intensity_inversion"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, data_indices=None):
        super(IntensityInversion, self).__init__(p=p, data_indices=data_indices)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return img.dtype.type(np.iinfo(img.dtype).max) - img


class HSV(ImageTransform):
    """
    Performs a random HSV color shift.

    Only ``uint8`` images with exactly 3 channels (RGB) are supported: a ``uint16`` image raises ``TypeError``, and
    an image with another number of channels raises ``ValueError``. The shifts are in the units of OpenCV for
    ``uint8`` images.

    Parameters
    ----------
    h_range: tuple or None
        Hue shift range, in the OpenCV units: hue is in ``[0, 179]``, i.e. 1 unit is 2 degrees, and the shifted hue
        wraps around 180 (e.g. red is 0, and cyan is 90). If None, then ``h_range=(0, 0)``.
    s_range: tuple or None
        Saturation shift range, in intensities (saturation is in ``[0, 255]``, and the result is clipped to it).
        If None, then ``s_range=(0, 0)``.
    v_range: tuple or None
        Value shift range, in intensities (value is in ``[0, 255]``, and the result is clipped to it).
        If None, then ``v_range=(0, 0)``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.
    p : float
        Probability of applying this transform,

    """

    _default_range = (0, 0)

    serializable_name = "hsv"
    """How the class should be stored in the registry"""

    def __init__(self, h_range=None, s_range=None, v_range=None, data_indices=None, p=0.5):
        super(HSV, self).__init__(p=p, data_indices=data_indices)
        for name, value in (("h_range", h_range), ("s_range", s_range), ("v_range", v_range)):
            _reject_non_finite("HSV", name, value)
        self.h_range = validate_numeric_range_parameter(h_range, self._default_range, name="h_range")
        self.s_range = validate_numeric_range_parameter(s_range, self._default_range, name="s_range")
        self.v_range = validate_numeric_range_parameter(v_range, self._default_range, name="v_range")

    def sample_transform(self, data):
        h = random.uniform(self.h_range[0], self.h_range[1])
        s = random.uniform(self.s_range[0], self.s_range[1])
        v = random.uniform(self.v_range[0], self.v_range[1])
        self.state_dict = {"h_mod": h, "s_mod": s, "v_mod": v}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        img = img.copy()
        dtype = img.dtype
        if img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError(f"HSV: the image must have 3 channels, got an image of shape {img.shape}")

        if dtype != np.uint8:
            raise TypeError(f"HSV: the image must be of the type uint8, got {dtype.name}")

        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(img_hsv.astype(np.int32))

        h = np.clip(abs((h + self.state_dict["h_mod"]) % 180), 0, 180).astype(dtype)
        s = np.clip(s + self.state_dict["s_mod"], 0, 255).astype(dtype)
        v = np.clip(v + self.state_dict["v_mod"], 0, 255).astype(dtype)

        img_hsv_shifted = cv2.merge((h, s, v))
        img = cv2.cvtColor(img_hsv_shifted, cv2.COLOR_HSV2RGB)

        return img


class Brightness(ImageTransform):
    """
    Performs a random brightness augmentation

    It supports ``uint8`` and ``uint16`` images, and keeps their dtype. The result is clipped to the range of the dtype.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    brightness_range: tuple or None
        brightness_range shift range. If None, then ``brightness_range=(0, 0)``. The shift is given in the
        intensities of uint8 images (0-255). For uint16 images it is multiplied by 257 (65535 / 255), so that the
        same range gives the same change of brightness for both types.
    relative : bool
        Whether the shift is relative to the mean intensity of the image. If ``True``, the values of
        ``brightness_range`` are fractions of the mean, e.g. ``(-0.2, 0.2)`` changes the brightness by up to 20% of
        the mean intensity of every image. The values are not scaled for uint16 images, since the
        mean already has the intensity range of the image. ``False`` by default.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (0, 0)

    serializable_name = "brightness"
    """How the class should be stored in the registry"""

    def __init__(self, brightness_range=None, data_indices=None, p=0.5, relative=False):
        super(Brightness, self).__init__(p=p, data_indices=data_indices)
        self.brightness_range, self.relative = Brightness.parse_brightness(brightness_range, relative)

    @staticmethod
    def parse_brightness(brightness_range, relative):
        """Validates the brightness range and whether it is relative to the mean intensity."""
        if not isinstance(relative, bool):
            raise TypeError(f"Brightness: relative must be bool, got {type(relative).__name__} {relative!r}")
        _reject_non_finite("Brightness", "brightness_range", brightness_range)
        brightness_range = validate_numeric_range_parameter(
            brightness_range, Brightness._default_range, name="brightness_range"
        )
        return brightness_range, relative

    @staticmethod
    def _change_intensity(img, state_dict, relative, contrast=1.0):
        """Applies ``x * contrast + brightness`` to the image, using the sampled parameters."""
        if img.dtype != np.uint16 and not relative:
            return _apply_lut(img, state_dict["LUT"])

        dtype = np.uint16 if img.dtype == np.uint16 else np.uint8
        if relative:
            shift = state_dict["brightness_fact"] * img.mean()
        else:
            shift = state_dict["brightness_fact"] * _UINT16_SCALE
        return _apply_lut(img, _linear_lut(shift, contrast, dtype))

    def sample_transform(self, data):
        brightness_fact = random.uniform(self.brightness_range[0], self.brightness_range[1])
        self.state_dict = {"brightness_fact": brightness_fact}
        if not self.relative:
            # The shift does not depend on the image
            self.state_dict["LUT"] = _linear_lut(brightness_fact)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return Brightness._change_intensity(img, self.state_dict, self.relative)


class BrightnessContrast(ImageTransform):
    """
    Performs a random brightness and contrast augmentation in one step: ``x * contrast + brightness``.

    It is the same as ``Contrast`` followed by ``Brightness``, but the intensities are clipped only once, so no
    information is lost between the two steps.

    Parameters
    ----------
    brightness_range: tuple or None
        Brightness shift range. If None, then ``brightness_range=(0, 0)``. For uint16 images the shift is
        multiplied by 257. See ``Brightness``.
    contrast_range : tuple or float or None
        Contrast multiplier range. If float, then ``contrast_range = (1-contrast_range, 1+contrast_range)``.
        If None, then ``contrast_range=(1, 1)``.
    relative : bool
        Whether the brightness shift is relative to the mean intensity of the image. See ``Brightness``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.
    p : float
        Probability of applying this transform.

    """

    serializable_name = "brightness_contrast"
    """How the class should be stored in the registry"""

    def __init__(self, brightness_range=None, contrast_range=0.1, relative=False, data_indices=None, p=0.5):
        super(BrightnessContrast, self).__init__(p=p, data_indices=data_indices)
        self.brightness_range, self.relative = Brightness.parse_brightness(brightness_range, relative)
        self.contrast_range = Contrast.parse_contrast_range(contrast_range)

    def sample_transform(self, data):
        contrast_mul = random.uniform(self.contrast_range[0], self.contrast_range[1])
        brightness_fact = random.uniform(self.brightness_range[0], self.brightness_range[1])
        self.state_dict = {"contrast_mul": contrast_mul, "brightness_fact": brightness_fact}
        if not self.relative:
            # The look-up table does not depend on the image
            self.state_dict["LUT"] = _linear_lut(brightness_fact, contrast_mul)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        return Brightness._change_intensity(img, self.state_dict, self.relative, self.state_dict["contrast_mul"])


class IntensityRemap(ImageTransform):
    """
    Performs random intensity remapping [1]_.

    It works only on ``uint8`` grayscale images, ``HxW`` or ``HxWx1``. Other dtypes raise ``TypeError``, and images
    with more than one channel raise ``ValueError``.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    kernel_size: int
        Size of the median filter kernel used during the generation of intensity mapping. It must be a positive odd
        int, and an even one is rejected. Higher value yield more monotonic mapping.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    References
    ----------
    .. [1] Hesse, L. S., Kuling, G., Veta, M., & Martel, A. L. (2019).
       Intensity augmentation for domain transfer of whole breast
       segmentation in MRI. https://arxiv.org/abs/1909.02642
    """

    serializable_name = "intensity_remap"
    """How the class should be stored in the registry"""

    def __init__(self, kernel_size=9, data_indices=None, p=0.5):
        super(IntensityRemap, self).__init__(p=p, data_indices=data_indices)
        if isinstance(kernel_size, bool) or not isinstance(kernel_size, numbers.Integral):
            raise TypeError(
                f"IntensityRemap: kernel_size must be an int, got {type(kernel_size).__name__} {kernel_size!r}"
            )
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"IntensityRemap: kernel_size must be a positive odd int, got {kernel_size!r}")
        self.kernel_size = int(kernel_size)

    def sample_transform(self, data):
        m = random.sample(range(256), k=256)
        m = scipy.signal.medfilt(m, kernel_size=self.kernel_size)
        m = m + np.linspace(0, 255, 256)

        m = m - min(m)
        m = m / max(m) * 255
        m = np.floor(m).astype(np.uint8)

        self.state_dict = {"LUT": m}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if img.dtype != np.uint8:
            raise TypeError(f"IntensityRemap: the image must be of the type uint8, got {img.dtype.name}")
        if img.ndim == 3 and img.shape[-1] != 1:
            raise ValueError(f"IntensityRemap: the image must be grayscale 2D, got an image of shape {img.shape}")
        return cv2.LUT(img, self.state_dict["LUT"])


class CvtColor(ImageTransform):
    """
    RGB to grayscale or grayscale to RGB image conversion.

    If converting from grayscale to RGB, then the gs channel is simply clonned.
    If converting from RGB to grayscale, then opencv is used. Images of ``uint8`` and ``uint16`` types are supported,
    and their dtype is kept.

    A grayscale image can have the shape ``HxW`` or ``HxWx1``. ``gs2rgb`` makes it ``HxWx3`` in both cases, and
    ``rgb2gs`` leaves it as it is. As for the other transforms, the data container
    returns ``HxW`` images with the channel axis, i.e. as ``HxWx1``.

    Parameters
    ----------
    mode : str or None
        Color conversion mode. If None, then no conversion happens and mode=none.
        If ``mode == 'rgb2gs'`` and the image is already grayscale,
        then nothing happens. If ``mode == 'gs2rgb'`` and the image is already RGB,
        then also nothing happens.
    keep_dim : bool
        Whether to enforce having three channels when performing rgb to grayscale conversion. It does not change
        grayscale images, which are never converted to three channels by ``rgb2gs``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.
    p : float
        Probability of the transform's use. 1 by default
    See also
    --------
    solt.constants.ALLOWED_COLOR_CONVERSIONS

    """

    serializable_name = "cvt_color"
    """How the class should be stored in the registry"""

    def __init__(self, mode=None, keep_dim=True, data_indices=None, p=1):
        super(CvtColor, self).__init__(p=p, data_indices=data_indices)
        self.mode = validate_parameter(mode, ALLOWED_COLOR_CONVERSIONS, "none", heritable=False, name="mode")
        if not isinstance(keep_dim, bool):
            raise TypeError(f"CvtColor: keep_dim must be bool, got {type(keep_dim).__name__} {keep_dim!r}")
        self.keep_dim = keep_dim

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        # Images have 1 or 3 channels, which the data container ensures
        if self.mode == "none":
            return img
        if self.mode == "gs2rgb":
            return np.dstack((img, img, img)) if img.ndim == 2 or img.shape[-1] == 1 else img
        if img.ndim == 2 or img.shape[-1] == 1:
            return img
        res = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return np.dstack((res, res, res)) if self.keep_dim else res

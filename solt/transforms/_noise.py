"""Transforms, which add noise or degrade the data: noise, blur, compression and jittering of keypoints."""

import numbers
import random

import cv2
import numpy as np
from scipy import ndimage

from ..core import (
    BaseTransform,
    DataContainer,
    ImageTransform,
    Keypoints,
)
from ..constants import ALLOWED_BLURS, DTYPES_MAX
from ._intensity import _is_real_scalar, _reject_non_finite
from ..utils import (
    img_shape_checker,
    validate_numeric_range_parameter,
    validate_parameter,
)


def _max_intensity(dtype: np.dtype):
    """The largest intensity of an image of the given dtype: 255 for ``uint8`` and 65535 for ``uint16``."""
    return DTYPES_MAX[dtype]


def _probability_to_float(value):
    """Converts an ``int`` (not ``bool``) to ``float``, so that 0 and 1 are valid probabilities. Anything else stays."""
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_)):
        return float(value)
    return value


class Noise(BaseTransform):
    """
    Adds noise to an image. Other types of data than the image are ignored.

    The noise covers the intensity range of the image: 0-255 for ``uint8`` and 0-65535 for ``uint16``.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    gain_range : tuple or float or None
        Gain of the noise. Final image is created as ``(1-gain)*img + gain*noise``.
        If float, then ``gain_range = (0, gain_range)``. If None, then ``gain_range=(0, 0)``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (0, 0)

    serializable_name = "noise"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, gain_range=0.1, data_indices=None):
        super(Noise, self).__init__(p=p, data_indices=data_indices)
        _reject_non_finite("Noise", "gain_range", gain_range)
        if _is_real_scalar(gain_range):
            gain_range = (0, float(gain_range))

        self.gain_range = validate_numeric_range_parameter(
            gain_range, self._default_range, min_val=0, max_val=1, name="gain_range"
        )

    def sample_transform(self, data: DataContainer):
        super(Noise, self).sample_transform(data)
        gain = random.uniform(self.gain_range[0], self.gain_range[1])
        images = [(i, obj) for i, (obj, t, _) in enumerate(data) if t == "I"]
        if not images:
            raise ValueError(f"Noise: data container must have an image, got item types {[t for _, t, _ in data]}")

        # The noise itself is not stored, as it is as large as the image: only its seed is, and the noise is generated
        # from it for every image. The images of the same shape get the same noise.
        self.state_dict = {"seed": random.randint(0, 2**32 - 1), "gain": gain}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        noise_img = np.random.RandomState(self.state_dict["seed"]).randn(*img.shape)
        noise_img -= noise_img.min()
        extent = noise_img.max()
        noise_img = noise_img / extent
        noise_img = (noise_img * _max_intensity(img.dtype)).astype(img.dtype)
        return cv2.addWeighted(
            img,
            (1 - self.state_dict["gain"]),
            noise_img,
            self.state_dict["gain"],
            0,
        )

    def _apply_mask(self, mask: np.ndarray, settings: dict):
        return mask

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return dmap

    def _apply_labels(self, labels, settings: dict):
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        return pts


class GaussianNoise(ImageTransform):
    """
    Adds zero-mean Gaussian noise to an image. Other types of data than the image are ignored.

    The noise is the same in every channel of an image, e.g. an X-ray, which is grey and stored as 3 identical
    channels, stays grey. Unlike :class:`Noise`, which blends a min-max scaled noise image into the image, this
    does not lower the contrast, shift the mean or colour the channels apart. The result is rounded and clipped to
    the range of the dtype, which is kept.

    Parameters
    ----------
    sigma_range : tuple or float or None
        Range, from which the standard deviation of the noise is sampled, in the intensities of an 8-bit image: for
        ``uint16`` images it is multiplied by 257 (65535 / 255), so that both types get the same relative noise.
        If float, then ``sigma_range = (0, sigma_range)``. If None, then ``sigma_range=(0, 5)``.
        The values must not be negative.
    p : float
        Probability of applying this transform.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (0, 5)

    serializable_name = "gaussian_noise"
    """How the class should be stored in the registry"""

    def __init__(self, sigma_range=(0, 5), p=0.5, data_indices=None):
        super(GaussianNoise, self).__init__(p=p, data_indices=data_indices)
        _reject_non_finite("GaussianNoise", "sigma_range", sigma_range)
        if _is_real_scalar(sigma_range):
            sigma_range = (0, float(sigma_range))
        self.sigma_range = validate_numeric_range_parameter(
            sigma_range, self._default_range, min_val=0, name="sigma_range"
        )

    def sample_transform(self, data: DataContainer):
        super(GaussianNoise, self).sample_transform(data)
        # Only the seed is stored, as the noise is as large as the image. The images of the same size get the same
        # noise, and the randomness comes only from the ``random`` module, which a DataLoader seeds in its workers.
        self.state_dict = {
            "sigma": random.uniform(self.sigma_range[0], self.sigma_range[1]),
            "seed": random.randint(0, 2**32 - 1),
        }

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        scale = _max_intensity(img.dtype) / 255
        noise = np.random.RandomState(self.state_dict["seed"]).normal(
            0.0, self.state_dict["sigma"] * scale, img.shape[:2]
        )
        if img.ndim == 3:
            noise = noise[..., None]
        res = np.rint(img.astype(np.float64) + noise)
        return np.clip(res, 0, _max_intensity(img.dtype)).astype(img.dtype)


class SaltAndPepper(ImageTransform):
    """
    Adds salt and pepper noise to an image. Other types of data than the image are ignored.

    Salt is the maximal intensity of the image type: 255 for ``uint8`` and 65535 for ``uint16``, and pepper is 0.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    gain_range : tuple or float or int or None
        Gain of the noise. Indicates percentage of indices, which will be changed.
        If float or int (0 or 1), then ``gain_range = (0, gain_range)``. If None, then ``gain_range=(0, 0)``,
        i.e. nothing is changed. Values must be in ``[0, 1]``.
    salt_p : float or int or tuple or None
        Percentage of salt. Percentage of pepper is ``1-salt_p``. If tuple, then ``salt_p`` is chosen
        uniformly from the given range. An int is accepted as well, i.e. 0 (only pepper) or 1 (only salt).
        If None, then ``salt_p=0``, i.e. all the changed pixels are pepper. Values must be in ``[0, 1]``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    _default_range = (0, 0)

    serializable_name = "salt_and_pepper"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, gain_range=0.1, salt_p=0.5, data_indices=None):
        super(SaltAndPepper, self).__init__(p=p, data_indices=data_indices)
        _reject_non_finite("SaltAndPepper", "gain_range", gain_range)
        _reject_non_finite("SaltAndPepper", "salt_p", salt_p)
        gain_range = _probability_to_float(gain_range)
        salt_p = _probability_to_float(salt_p)
        if isinstance(gain_range, (float, np.floating)):
            gain_range = (0, float(gain_range))

        if isinstance(salt_p, (float, np.floating)):
            salt_p = (float(salt_p), float(salt_p))

        self.gain_range = validate_numeric_range_parameter(gain_range, self._default_range, 0, 1, name="gain_range")
        self.salt_p = validate_numeric_range_parameter(salt_p, self._default_range, 0, 1, name="salt_p")

    def sample_transform(self, data: DataContainer):
        h, w = super(SaltAndPepper, self).sample_transform(data)
        gain = random.uniform(self.gain_range[0], self.gain_range[1])
        salt_p = random.uniform(self.salt_p[0], self.salt_p[1])

        random_state = np.random.RandomState(random.randint(0, 2**32 - 1))
        sp = random_state.rand(h, w) <= gain
        salt_mask = random_state.rand(sp.sum()) <= salt_p
        # Boolean masks of the pixels, which become salt and pepper, take 1 byte per pixel
        salt = np.zeros((h, w), dtype=bool)
        pepper = np.zeros((h, w), dtype=bool)
        salt[sp] = salt_mask
        pepper[sp] = ~salt_mask

        self.state_dict = {"salt": salt, "pepper": pepper}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        img = img.copy()
        img[self.state_dict["salt"]] = _max_intensity(img.dtype)
        img[self.state_dict["pepper"]] = 0
        return img


class Blur(ImageTransform):
    """
    Transform blurs an image

    The blurs support ``uint8`` and ``uint16`` images, and keep the dtype.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    blur_type : str
        Blur type. See allowed blurs in `solt.constants`
    k_size: int or tuple
        Kernel sizes of the blur. if int, then sampled from ``(k_size, k_size)``. If tuple,
        then sampled from the whole tuple. All the values here must be odd,
        and at least 3 for the motion blur.
    gaussian_sigma: int or float or tuple
        Gaussian sigma value. Used for both X and Y axes. If None, then gaussian_sigma=1.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    See also
    --------
    solt.constants.ALLOWED_BLURS

    """

    _default_range = (1, 1)

    serializable_name = "blur"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, blur_type="g", k_size=3, gaussian_sigma=None, data_indices=None):
        super(Blur, self).__init__(p=p, data_indices=data_indices)
        if not isinstance(k_size, (numbers.Integral, tuple, list)):
            raise TypeError(
                f"Blur: k_size must be an int, a tuple or a list of ints, got {type(k_size).__name__} {k_size!r}"
            )

        if isinstance(k_size, list):
            k_size = tuple(k_size)

        if isinstance(k_size, numbers.Integral):
            k_size = (k_size, k_size)

        for k in k_size:
            if not isinstance(k, numbers.Integral) or k % 2 == 0 or k < 1:
                raise ValueError(f"Blur: k_size must be a positive odd int or a pair of them, got {k_size!r}")
        k_size = tuple(int(k) for k in k_size)

        if isinstance(gaussian_sigma, numbers.Real):
            gaussian_sigma = (gaussian_sigma, gaussian_sigma)

        self.blur_type = validate_parameter(
            blur_type, ALLOWED_BLURS, "g", basic_type=str, heritable=False, name="blur_type"
        )
        if self.blur_type == "mo" and min(k_size) < 3:
            raise ValueError(f"Blur: k_size must be at least 3 for the motion blur, got {k_size!r}")
        self.k_size = k_size
        self.gaussian_sigma = validate_numeric_range_parameter(
            gaussian_sigma, self._default_range, 0, name="gaussian_sigma"
        )

    def sample_transform(self, data):
        k = random.choice(self.k_size)
        s = random.uniform(self.gaussian_sigma[0], self.gaussian_sigma[1])
        self.state_dict = {"k_size": k, "sigma": s}

        if self.blur_type == "mo":
            kernel = np.zeros((k, k), dtype=np.uint8)
            xs, xe = random.randint(0, k - 1), random.randint(0, k - 1)

            if xs == xe:
                ys, ye = random.sample(range(k), 2)
            else:
                ys, ye = random.randint(0, k - 1), random.randint(0, k - 1)
            cv2.line(kernel, (xs, ys), (xe, ye), 1, thickness=1)
            kernel = kernel / np.sum(kernel)
            self.state_dict.update({"motion_kernel": kernel})

    @staticmethod
    def _median_blur(img, k):
        """Median blur with the replicated border, for any kernel size."""
        # OpenCV supports uint16 images only with small kernels
        try:
            return cv2.medianBlur(img, ksize=k)
        except cv2.error:
            size = (k, k) if img.ndim == 2 else (k, k, 1)
            return ndimage.median_filter(img, size=size, mode="nearest")

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if self.blur_type == "g":
            return cv2.GaussianBlur(
                img,
                ksize=(self.state_dict["k_size"], self.state_dict["k_size"]),
                sigmaX=self.state_dict["sigma"],
            )
        elif self.blur_type == "m":
            return Blur._median_blur(img, self.state_dict["k_size"])
        return cv2.filter2D(img, -1, self.state_dict["motion_kernel"])


class KeypointsJitter(BaseTransform):
    """
    Applies the jittering to the keypoints in X- and Y-durections. Only keypoints are changed, e.g. bounding boxes
    stay as they are.

    The offsets are not rounded, i.e. they can be fractions of a pixel, and the keypoints are clipped to the image,
    i.e. to ``[0, width - 1]`` and ``[0, height - 1]``. Keypoints of an integer type, e.g. unsigned, are converted
    to ``float64``. The input keypoints stay unchanged.

    Parameters
    ----------
    p : float
        Probability of applying the transform
    dx_range: None or float or tuple of float
        Jittering across X-axis, as a fraction of the image width. Valid range is ``(-1, 1)``.
        If float, then ``dx_range = (-dx_range, dx_range)``. If None, then ``dx_range=(0, 0)``.
    dy_range: None or float or tuple of float
        Jittering across Y-axis, as a fraction of the image height. Valid range is ``(-1, 1)``.
        If float, then ``dy_range = (-dy_range, dy_range)``. If None, then ``dy_range=(0, 0)``.

    """

    serializable_name = "keypoints_jitter"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, dx_range=None, dy_range=None):
        super(KeypointsJitter, self).__init__(data_indices=None, p=p)
        _reject_non_finite("KeypointsJitter", "dx_range", dx_range)
        _reject_non_finite("KeypointsJitter", "dy_range", dy_range)
        if _is_real_scalar(dx_range):
            dx_range = (-float(dx_range), float(dx_range))

        if _is_real_scalar(dy_range):
            dy_range = (-float(dy_range), float(dy_range))

        self.dx_range = validate_numeric_range_parameter(dx_range, (0, 0), -1, 1, name="dx_range")
        self.dy_range = validate_numeric_range_parameter(dy_range, (0, 0), -1, 1, name="dy_range")

    def sample_transform(self, data: DataContainer):
        pass

    @img_shape_checker
    def _apply_img(self, img, settings: dict):
        return img

    def _apply_mask(self, mask, settings: dict):
        return mask

    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        return dmap

    def _apply_pts(self, pts: Keypoints, settings: dict):
        pts_data = pts.data.copy()
        if not np.issubdtype(pts_data.dtype, np.floating):
            # Integer coordinates cannot store fractions of a pixel, and unsigned ones cannot get negative
            pts_data = pts_data.astype(np.float64)
        h = pts.height
        w = pts.width

        for j in range(pts.data.shape[0]):
            dx = random.uniform(self.dx_range[0], self.dx_range[1]) * w
            dy = random.uniform(self.dy_range[0], self.dy_range[1]) * h
            pts_data[j, 0] = max(min(pts_data[j, 0] + dx, w - 1), 0)
            pts_data[j, 1] = max(min(pts_data[j, 1] + dy, h - 1), 0)

        return Keypoints(pts_data, h, w)

    def _apply_bboxes(self, bboxes, settings: dict):
        # Jittering the corners independently would distort the boxes
        return bboxes

    def _apply_labels(self, labels, settings: dict):
        return labels


class JPEGCompression(ImageTransform):
    """
    Performs random JPEG-based worsening of images.

    JPEG has 8 bits, so ``uint16`` images are compressed in 8 bits and rescaled back to their dtype.

    The quality is an int from 0 to 100. A quality of 100 leaves the image as it is. Floats are fractions of 100 and
    are rounded to the nearest integer percent, e.g. ``0.29`` is 29. Values outside of ``[0, 100]`` (``[0, 1]`` for
    floats), NaN and infinity are rejected.

    Parameters
    ----------
    p : float
        Probability of applying this transform.
    quality_range : float or tuple of int or int or None
        If float, then the lower bound to sample the quality is
        ``quality_range*100`` rounded to an integer, i.e. the quality is sampled from this bound to 100.

        If tuple of int, then it directly sets the quality range.

        If tuple of float, then the quality is sampled from
        ``[round(quality_range[0]*100), round(quality_range[1]*100)]``.

        If int, then the quality is sampled from ``[quality_range, 100]``.

        If None, then the quality range is ``[100, 100]``.
    data_indices : tuple or None
        Indices of the items of the data container to which this transform needs to be applied. They index all
        the items of the container, not only the images, e.g. for ``'MII'`` the images have the indices 1 and 2,
        and ``data_indices=(1,)`` selects the first image. Every element within the tuple must be an integer.
        If None, then the transform will be applied to all the images within the DataContainer.

    """

    serializable_name = "jpeg_compression"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, quality_range=None, data_indices=None):
        super(JPEGCompression, self).__init__(p=p, data_indices=data_indices)
        if quality_range is None:
            quality_range = (100, 100)

        original = quality_range
        _reject_non_finite("JPEGCompression", "quality_range", quality_range)
        accepted = "an int, a float, or a pair of ints or of floats"
        if isinstance(quality_range, numbers.Integral):
            quality_range = (int(quality_range), 100)

        if isinstance(quality_range, (float, np.floating)):
            quality_range = (round(float(quality_range) * 100), 100)

        # Tuples are loaded back from JSON and YAML as lists
        if isinstance(quality_range, list):
            quality_range = tuple(quality_range)

        if isinstance(quality_range, tuple):
            if all(isinstance(q, (float, np.floating)) for q in quality_range):
                quality_range = tuple(round(float(q) * 100) for q in quality_range)
            elif all(isinstance(q, numbers.Integral) for q in quality_range):
                quality_range = tuple(int(q) for q in quality_range)
            else:
                raise TypeError(f"JPEGCompression: quality_range must be {accepted}, got {original!r}")
        else:
            raise TypeError(
                f"JPEGCompression: quality_range must be {accepted}, got {type(original).__name__} {original!r}"
            )

        self.quality_range = validate_numeric_range_parameter(quality_range, (100, 100), 0, 100, name="quality_range")

    def sample_transform(self, data):
        self.state_dict["quality"] = random.randint(self.quality_range[0], self.quality_range[1])

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if self.state_dict["quality"] == 100:
            return img
        scale = _max_intensity(img.dtype) / 255
        color = img
        if img.dtype != np.uint8:
            color = np.clip(np.round(color / scale), 0, 255).astype(np.uint8)

        _, encoded_img = cv2.imencode(".jpg", color, (cv2.IMWRITE_JPEG_QUALITY, self.state_dict["quality"]))
        res = cv2.imdecode(encoded_img, cv2.IMREAD_UNCHANGED).reshape(color.shape)
        if img.dtype != np.uint8:
            res = (res * scale).astype(img.dtype)

        return res

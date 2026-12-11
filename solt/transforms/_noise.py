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
from ..utils import (
    img_shape_checker,
    validate_numeric_range_parameter,
    validate_parameter,
)


def _max_intensity(dtype: np.dtype):
    """The largest intensity of an image of the given dtype: floating point images are in the 0-1 range."""
    if np.issubdtype(dtype, np.floating):
        return 1.0
    return DTYPES_MAX.get(dtype, 255)


def _check_dtype(img: np.ndarray, allowed, name: str):
    """Raises a TypeError naming the dtype of the image, if the transform does not support it."""
    if img.dtype not in [np.dtype(dtype) for dtype in allowed]:
        supported = ", ".join(np.dtype(dtype).name for dtype in allowed)
        raise TypeError(f"{name} supports images of the types {supported}, got {img.dtype.name}")


_SALT_AND_PEPPER_DTYPES = (np.uint8, np.uint16, np.float16, np.float32, np.float64)
_MEDIAN_DTYPES = tuple(np.dtype(dtype) for dtype in (np.uint8, np.uint16, np.int16, np.float32))
_BLUR_DTYPES = (np.uint8, np.uint16, np.int16, np.float16, np.float32, np.float64)


class Noise(BaseTransform):
    """
    Adds noise to an image. Other types of data than the image are ignored.

    The noise covers the intensity range of the image: 0-255 for ``uint8``, 0-65535 for ``uint16``,
    and 0-1 for floating point images.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    gain_range : tuple or float or None
        Gain of the noise. Final image is created as ``(1-gain)*img + gain*noise``.
        If float, then ``gain_range = (0, gain_range)``. If None, then ``gain_range=(0, 0)``.
    data_indices : tuple or None
        Indices of the images within the data container to which this transform needs to be applied.
        Every element within the tuple must be integer numbers.
        If None, then the transform will be applied to all the images withing the DataContainer.

    """

    _default_range = (0, 0)

    serializable_name = "noise"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, gain_range=0.1, data_indices=None):
        super(Noise, self).__init__(p=p, data_indices=data_indices)
        if isinstance(gain_range, (float, np.floating)):
            gain_range = (0, float(gain_range))

        self.gain_range = validate_numeric_range_parameter(gain_range, self._default_range, min_val=0, max_val=1)

    def sample_transform(self, data: DataContainer):
        super(Noise, self).sample_transform(data)
        gain = random.uniform(self.gain_range[0], self.gain_range[1])
        images = [(i, obj) for i, (obj, t, _) in enumerate(data) if t == "I"]
        if not images:
            raise ValueError(f"Noise: data container must have an image, got item types {[t for _, t, _ in data]}")

        # If none of the images is selected, the noise is not used, and any of them gives its shape
        selected = [obj for i, obj in images if self.data_indices is None or i in self.data_indices]
        obj = selected[0] if selected else images[0][1]
        h, w = obj.shape[:2]
        c = obj.shape[2] if obj.ndim == 3 else 1

        random_state = np.random.RandomState(random.randint(0, 2**32 - 1))
        noise_img = random_state.randn(h, w, c)

        noise_img -= noise_img.min()
        noise_img /= noise_img.max()

        # The noise is in the 0-1 range, it is rescaled to the range of every image, which it is added to
        self.state_dict = {"noise": noise_img, "gain": gain}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        noise_img = (self.state_dict["noise"] * _max_intensity(img.dtype)).astype(img.dtype)
        return cv2.addWeighted(
            img,
            (1 - self.state_dict["gain"]),
            noise_img.reshape(img.shape),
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


class SaltAndPepper(ImageTransform):
    """
    Adds salt and pepper noise to an image. Other types of data than the image are ignored.

    Salt is the maximal intensity of the image type: 255 for ``uint8``, 65535 for ``uint16`` and 1 for floating
    point images, and pepper is 0. Images of other types, e.g. ``int16``, are not supported.

    Parameters
    ----------
    p : float
        Probability of applying this transform,
    gain_range : tuple or float or None
        Gain of the noise. Indicates percentage of indices, which will be changed.
        If float, then ``gain_range = (0, gain_range)``.
    salt_p : float or tuple or None
        Percentage of salt. Percentage of pepper is ``1-salt_p``. If tuple, then ``salt_p`` is chosen
        uniformly from the given range.
    data_indices : tuple or None
        Indices of the images within the data container to which this transform needs to be applied.
        Every element within the tuple must be integer numbers.
        If None, then the transform will be applied to all the images withing the DataContainer.

    """

    _default_range = (0, 0)

    serializable_name = "salt_and_pepper"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, gain_range=0.1, salt_p=0.5, data_indices=None):
        super(SaltAndPepper, self).__init__(p=p, data_indices=data_indices)
        if isinstance(gain_range, (float, np.floating)):
            gain_range = (0, float(gain_range))

        if isinstance(salt_p, (float, np.floating)):
            salt_p = (float(salt_p), float(salt_p))

        self.gain_range = validate_numeric_range_parameter(gain_range, self._default_range, 0, 1)
        self.salt_p = validate_numeric_range_parameter(salt_p, self._default_range, 0, 1)

    def sample_transform(self, data: DataContainer):
        h, w = super(SaltAndPepper, self).sample_transform(data)
        gain = random.uniform(self.gain_range[0], self.gain_range[1])
        salt_p = random.uniform(self.salt_p[0], self.salt_p[1])

        random_state = np.random.RandomState(random.randint(0, 2**32 - 1))
        sp = random_state.rand(h, w) <= gain
        salt = sp.copy() * 1.0
        pepper = sp.copy() * 1.0
        salt_mask = random_state.rand(sp.sum()) <= salt_p
        pepper_mask = 1 - salt_mask
        salt[np.where(salt)] *= salt_mask
        pepper[np.where(pepper)] *= pepper_mask

        self.state_dict = {"salt": salt, "pepper": pepper}

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        _check_dtype(img, _SALT_AND_PEPPER_DTYPES, "SaltAndPepper")
        img = img.copy()
        img[np.where(self.state_dict["salt"])] = _max_intensity(img.dtype)
        img[np.where(self.state_dict["pepper"])] = 0
        return img


class Blur(ImageTransform):
    """
    Transform blurs an image

    The blurs support ``uint8``, ``uint16``, ``int16``, ``float16``, ``float32`` and ``float64`` images with any
    number of channels, and keep the dtype. Images of other types raise a ``TypeError``.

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
        Indices of the images within the data container to which this transform needs to be applied.
        Every element within the tuple must be integer numbers.
        If None, then the transform will be applied to all the images withing the DataContainer.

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

        self.blur_type = validate_parameter(blur_type, ALLOWED_BLURS, "g", basic_type=str, heritable=False)
        if self.blur_type == "mo" and min(k_size) < 3:
            raise ValueError(f"Blur: k_size must be at least 3 for the motion blur, got {k_size!r}")
        self.k_size = k_size
        self.gaussian_sigma = validate_numeric_range_parameter(gaussian_sigma, self._default_range, 0)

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
        """Median blur with the replicated border, for any supported type, kernel size and number of channels."""
        # OpenCV does not support float64, and large kernels or many channels depending on the type
        if img.dtype in _MEDIAN_DTYPES:
            try:
                return cv2.medianBlur(img, ksize=k)
            except cv2.error:
                pass
        size = (k, k) if img.ndim == 2 else (k, k, 1)
        return ndimage.median_filter(img, size=size, mode="nearest")

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        _check_dtype(img, _BLUR_DTYPES, "Blur")
        # OpenCV does not support float16 for any of the filters
        work = img.astype(np.float32) if img.dtype == np.float16 else img
        if self.blur_type == "g":
            res = cv2.GaussianBlur(
                work,
                ksize=(self.state_dict["k_size"], self.state_dict["k_size"]),
                sigmaX=self.state_dict["sigma"],
            )
        elif self.blur_type == "m":
            res = Blur._median_blur(work, self.state_dict["k_size"])
        else:
            res = cv2.filter2D(work, -1, self.state_dict["motion_kernel"])
        return res.astype(img.dtype, copy=False)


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
        if isinstance(dx_range, (float, np.floating)):
            dx_range = (-float(dx_range), float(dx_range))

        if isinstance(dy_range, (float, np.floating)):
            dy_range = (-float(dy_range), float(dy_range))

        self.dx_range = validate_numeric_range_parameter(dx_range, (0, 0), -1, 1)
        self.dy_range = validate_numeric_range_parameter(dy_range, (0, 0), -1, 1)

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

    JPEG has 8 bits, so ``uint16`` and floating point (0-1 range) images are compressed in 8 bits and rescaled
    back to their dtype. The fourth channel of 4-channel images is not compressed and stays unchanged.
    Images must have 1, 3 or 4 channels (or no channel axis), otherwise a ``ValueError`` is raised.

    Parameters
    ----------
    quality_range : float or tuple of int or int or None
        If float, then the lower bound to sample the quality is
        between ``(quality_range*100%, 100%)``.

        If tuple of int, then it directly sets the quality range.

        If tuple of float, then the quality is sampled from
        ``[quality_range[0]*100%, quality_range[1]*100%]``.

        If int, then the quality is sampled from ``[quality_range, 100]``.
        .
        If None, that the quality range is ``[100, 100]``.
    data_indices : tuple or None
        Indices of the images within the data container to which this transform needs to be applied.
        Every element within the tuple must be integer numbers.
        If None, then the transform will be applied to all the images withing the DataContainer.

    """

    serializable_name = "jpeg_compression"
    """How the class should be stored in the registry"""

    def __init__(self, p=0.5, quality_range=None, data_indices=None):
        super(JPEGCompression, self).__init__(p=p, data_indices=data_indices)
        if quality_range is None:
            quality_range = (100, 100)

        original = quality_range
        accepted = "an int, a float, or a pair of ints or of floats"
        if isinstance(quality_range, numbers.Integral):
            quality_range = (int(quality_range), 100)

        if isinstance(quality_range, (float, np.floating)):
            quality_range = (int(float(quality_range) * 100), 100)

        # Tuples are loaded back from JSON and YAML as lists
        if isinstance(quality_range, list):
            quality_range = tuple(quality_range)

        if isinstance(quality_range, tuple):
            if all(isinstance(q, (float, np.floating)) for q in quality_range):
                quality_range = tuple(int(float(q) * 100) for q in quality_range)
            elif all(isinstance(q, numbers.Integral) for q in quality_range):
                quality_range = tuple(int(q) for q in quality_range)
            else:
                raise TypeError(f"JPEGCompression: quality_range must be {accepted}, got {original!r}")
        else:
            raise TypeError(
                f"JPEGCompression: quality_range must be {accepted}, got {type(original).__name__} {original!r}"
            )

        self.quality_range = validate_numeric_range_parameter(quality_range, (100, 100), 0, 100)

    def sample_transform(self, data):
        self.state_dict["quality"] = random.randint(self.quality_range[0], self.quality_range[1])

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
            raise ValueError(f"JPEGCompression supports images with 1, 3 or 4 channels, got {img.shape[2]} channels")
        if self.state_dict["quality"] == 100:
            return img
        has_fourth_channel = img.ndim == 3 and img.shape[2] == 4
        color = img[:, :, :3] if has_fourth_channel else img
        scale = _max_intensity(img.dtype) / 255
        if img.dtype != np.uint8:
            color = np.clip(np.round(color / scale), 0, 255).astype(np.uint8)

        _, encoded_img = cv2.imencode(".jpg", color, (cv2.IMWRITE_JPEG_QUALITY, self.state_dict["quality"]))
        res = cv2.imdecode(encoded_img, cv2.IMREAD_UNCHANGED).reshape(color.shape)
        if img.dtype != np.uint8:
            res = (res * scale).astype(img.dtype)

        if has_fourth_channel:
            res = np.dstack((res, img[:, :, 3]))
        return res

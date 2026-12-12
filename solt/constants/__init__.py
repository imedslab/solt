"""
Constants module

.. data:: ALLOWED_BLURS

    Defines the blur modes. Can be ``'g'`` - gaussian, ``'m'`` - median or ``'mo'`` - motion blur.

.. data:: ALLOWED_TYPES

    Defines the allowed types to be stored in a DataContainer. Can be
    ``'I'`` - image, ``'M'`` - mask, ``'D'`` - distance map (e.g. signed distance field),
    ``'L'`` - labels, ``'P'`` - Keypoints, ``'B'`` - bounding boxes. Images have 1 or 3 channels, and a
    mask and a distance map have exactly one channel (use several ``'M'`` or ``'D'`` items for several channels or
    labels).

.. data:: ALLOWED_IMAGE_DTYPES

    Defines the allowed dtypes of images: ``uint8`` and ``uint16``.
    A ``DataContainer`` raises ``TypeError`` for images of other dtypes.

.. data:: ALLOWED_MASK_DTYPES

    Defines the allowed dtypes of masks: ``uint8`` and ``uint16``, i.e. up to 255 or 65535 classes (or instances) in a
    single-channel mask. A ``DataContainer`` raises ``TypeError`` for masks of other dtypes.

.. data:: ALLOWED_CROPS

    Defines the allowed crops. Can be ``'r'`` - random crop, ``'c'`` - center crop, or a corner crop:
    ``'lt'`` - left top, ``'rt'`` - right top, ``'lb'`` - left bottom and ``'rb'`` - right bottom.

.. data:: ALLOWED_PADDINGS

    Defines the allowed paddings. Can be ``'z'`` - zero padding or ``'r'`` - reflective padding.

.. data:: ALLOWED_INTERPOLATIONS

    Defines the allowed interpolation modes. Can be ``'bilinear'``, ``'nearest'``, ``'bicubic'``,
    ``'area'`` or ``'lanczos'``.

.. data:: DTYPES_MAX

    Defines the maximums for different data types. Can be ``numpy.uint8`` or ``numpy.uint16``.

.. data:: ALLOWED_COLOR_CONVERSIONS

    Defines the allowed color conversion modes. Can be ``'gs2rgb'``, ``'rgb2gs'`` or ``'none'``.

.. data:: ALLOWED_GRIDMASK_MODES

    Defines the modes of ``GridMask``: ``'crop'``, ``'reverse'``, ``'reserve'`` or ``'none'``.


"""

from ._constants import (
    ALLOWED_BLURS,
    ALLOWED_TYPES,
    ALLOWED_IMAGE_DTYPES,
    ALLOWED_MASK_DTYPES,
    ALLOWED_CROPS,
    ALLOWED_PADDINGS,
    ALLOWED_INTERPOLATIONS,
    DTYPES_MAX,
    ALLOWED_COLOR_CONVERSIONS,
    ALLOWED_GRIDMASK_MODES,
)

__all__ = [
    "ALLOWED_BLURS",
    "ALLOWED_TYPES",
    "ALLOWED_IMAGE_DTYPES",
    "ALLOWED_MASK_DTYPES",
    "ALLOWED_CROPS",
    "ALLOWED_PADDINGS",
    "ALLOWED_INTERPOLATIONS",
    "DTYPES_MAX",
    "ALLOWED_COLOR_CONVERSIONS",
    "ALLOWED_GRIDMASK_MODES",
]

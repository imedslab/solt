"""Annotations in the coordinates of an image: keypoints and bounding boxes."""

import math
import numbers

import numpy as np

_TOLERANCE = 1e-9


class Keypoints(object):
    """
    Keypoints class

    Parameters
    ----------
    pts : numpy.ndarray or None
        Key points as an ``Nx2`` numpy.ndarray of finite numbers in (x, y) format. An empty ``(0, 2)`` array is valid.
        Other shapes (e.g. 1-D or ``Nx3``) and NaN or infinite values raise ``ValueError``, other types of the
        array raise ``TypeError``. ``None`` creates an empty object, which a ``DataContainer`` does not accept.
    height : int
        Height of the coordinate frame.
    width : int
        Width of the coordinate frame.
    """

    def __init__(self, pts=None, height=None, width=None):
        if pts is not None:
            Keypoints._validate(pts)
        self.__data = pts
        self.__height = height
        self.__width = width

    @staticmethod
    def _validate(pts):
        if not isinstance(pts, np.ndarray):
            raise TypeError(f"Keypoints: pts must be a numpy.ndarray, got {type(pts).__name__}")
        if pts.dtype.kind not in "iuf":
            raise TypeError(f"Keypoints: pts must be an array of numbers, got the dtype {pts.dtype}")
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"Keypoints: pts must be an Nx2 array, got shape {pts.shape}")
        if not np.isfinite(pts).all():
            bad = pts[~np.isfinite(pts)][0]
            raise ValueError(f"Keypoints: pts must be finite, got {bad}")

    @property
    def data(self):
        return self.__data

    def __getitem__(self, idx):
        return self.__data[idx, :]

    def __setitem__(self, idx, value):
        if not isinstance(value, np.ndarray):
            raise TypeError(f"Keypoints: value must be a numpy.ndarray, got {type(value).__name__}")
        self.__data[idx, :] = value

    @property
    def height(self):
        return self.__height

    @property
    def width(self):
        return self.__width

    @height.setter
    def height(self, value):
        self.__height = value

    @width.setter
    def width(self, value):
        self.__width = value

    def __eq__(self, other):
        if not isinstance(other, Keypoints):
            return False
        dim_equal = (self.height == other.height) and (self.width == other.width)
        data_equal = np.array_equal(self.data, other.data)

        return dim_equal and data_equal


class BoundingBoxes(object):
    """
    Bounding boxes, optionally with a label for every box.

    The boxes are stored in the VOC format: ``x_min, y_min, x_max, y_max``, in continuous pixel coordinates,
    i.e. the image spans ``[0, width] x [0, height]``, and the pixel ``i`` covers ``[i, i + 1)``.
    The transforms move the corners of the boxes, and the result is the box enclosing the transformed corners.
    ``DataContainer`` clips the boxes to the image after every transform, since the content outside of the image is
    lost. At the end, ``Stream`` drops the boxes, which became too small or are mostly outside of the image (see
    ``Stream``), together with their labels.

    Parameters
    ----------
    boxes : numpy.ndarray or list
        Boxes ``Nx4`` in the format ``fmt``.
    height : int
        Height of the coordinate frame.
    width : int
        Width of the coordinate frame.
    fmt : str
        Format of ``boxes``: ``'voc'`` (``x_min, y_min, x_max, y_max``), ``'coco'`` (``x_min, y_min, width,
        height``), ``'cxcywh'`` (``x_center, y_center, width, height``) or ``'yolo'`` (``x_center, y_center, width,
        height``, as fractions of the image size).
    labels : numpy.ndarray or list or None
        Labels of the boxes, one per box.
    unclipped : numpy.ndarray or None
        The boxes ``Nx4`` in the VOC format before clipping to the image, if they differ from ``boxes``. SOLT tracks
        them to measure, which fraction of the boxes is outside of the image.

    """

    FORMATS = ("voc", "coco", "cxcywh", "yolo")

    def __init__(self, boxes=None, height=None, width=None, fmt="voc", labels=None, unclipped=None):
        if fmt not in self.FORMATS:
            raise ValueError(f"BoundingBoxes: fmt must be one of {self.FORMATS}, got {fmt!r}")
        for size in (height, width):
            if not isinstance(size, numbers.Real) or not size > 0 or not math.isfinite(size):
                raise ValueError(
                    f"BoundingBoxes: height and width must be positive finite numbers, got height={height!r}, "
                    f"width={width!r}"
                )

        boxes = np.zeros((0, 4)) if boxes is None else np.array(boxes, dtype=float)
        if boxes.size == 0:
            boxes = boxes.reshape((0, 4))
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"BoundingBoxes: boxes must be an Nx4 array, got shape {boxes.shape}")
        if not np.isfinite(boxes).all():
            raise ValueError(f"BoundingBoxes: boxes must be finite, got {boxes[~np.isfinite(boxes)][0]}")

        boxes = BoundingBoxes._to_voc(boxes, fmt, height, width)
        if np.any(boxes[:, 2] < boxes[:, 0]) or np.any(boxes[:, 3] < boxes[:, 1]):
            raise ValueError("BoundingBoxes: boxes must have x_max >= x_min and y_max >= y_min, got boxes that do not")

        if labels is not None:
            labels = np.asarray(labels)
            if labels.size == 0 and labels.dtype == np.float64:
                # An empty list has no type, the labels of objects are integers
                labels = labels.astype(np.int64)
            if labels.shape != (boxes.shape[0],):
                raise ValueError(
                    f"BoundingBoxes: labels must have one label per box, got shape {labels.shape} "
                    f"for {len(boxes)} boxes"
                )

        if unclipped is not None:
            unclipped = np.asarray(unclipped, dtype=float)
            if not np.isfinite(unclipped).all():
                raise ValueError(
                    f"BoundingBoxes: unclipped must be finite, got {unclipped[~np.isfinite(unclipped)][0]}"
                )
            if unclipped.shape != boxes.shape:
                raise ValueError(
                    f"BoundingBoxes: unclipped must have the shape of the boxes {boxes.shape}, got {unclipped.shape}"
                )

        self.__data = boxes
        self.__height = height
        self.__width = width
        self.__labels = labels
        self.__unclipped = unclipped

    @staticmethod
    def _to_voc(boxes, fmt, height, width):
        boxes = boxes.copy()
        if fmt == "yolo":
            boxes[:, [0, 2]] *= width
            boxes[:, [1, 3]] *= height
        if fmt == "coco":
            boxes[:, 2:] += boxes[:, :2]
        elif fmt in ("cxcywh", "yolo"):
            centers, sizes = boxes[:, :2].copy(), boxes[:, 2:].copy()
            boxes[:, :2] = centers - sizes / 2
            boxes[:, 2:] = centers + sizes / 2
        return boxes

    def to(self, fmt):
        """
        Returns the boxes in a given format.

        Parameters
        ----------
        fmt : str
            ``'voc'``, ``'coco'``, ``'cxcywh'`` or ``'yolo'``.

        Returns
        -------
        out : numpy.ndarray
            Boxes ``Nx4``

        """
        if fmt not in self.FORMATS:
            raise ValueError(f"BoundingBoxes.to: fmt must be one of {self.FORMATS}, got {fmt!r}")
        boxes = self.__data.copy()
        if fmt == "voc":
            return boxes
        sizes = boxes[:, 2:] - boxes[:, :2]
        if fmt == "coco":
            return np.hstack([boxes[:, :2], sizes])
        res = np.hstack([boxes[:, :2] + sizes / 2, sizes])
        if fmt == "yolo":
            res[:, [0, 2]] /= self.__width
            res[:, [1, 3]] /= self.__height
        return res

    @staticmethod
    def _areas(boxes):
        return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    def areas(self):
        """Areas of the boxes in pixels."""
        return BoundingBoxes._areas(self.__data)

    def unclipped_areas(self):
        """Areas of the boxes before clipping to the image, in pixels."""
        return BoundingBoxes._areas(self.unclipped)

    def clipped(self):
        """
        Returns the boxes clipped to the image. The unclipped boxes are kept to measure the fraction outside of
        the image. If all the boxes are inside of the image, the object itself is returned.

        Returns
        -------
        out : BoundingBoxes
            Clipped boxes

        """
        boxes = self.__data
        inside = (boxes >= 0).all() and (boxes[:, [0, 2]] <= self.__width).all()
        if inside and (boxes[:, [1, 3]] <= self.__height).all():
            return self
        clipped = boxes.copy()
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, self.__width)
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, self.__height)
        return BoundingBoxes(clipped, self.__height, self.__width, labels=self.__labels, unclipped=self.unclipped)

    def filtered(self, before, max_area_loss=0.9, max_outside=0.5):
        """
        Returns the boxes without the ones, which exceed the limits, together with their labels. The boxes are
        expected to be clipped to the image (see ``clipped``).

        Parameters
        ----------
        before : BoundingBoxes
            The same boxes before the transforms (in the same order), to measure the loss of the area.
        max_area_loss : float or None
            Boxes are dropped, if their share of the image area is smaller than before by more than this fraction.
            ``None`` disables this check.
        max_outside : float or None
            Boxes are dropped, if more than this fraction of their area is outside of the image.
            ``None`` disables this check.

        Returns
        -------
        out : BoundingBoxes
            The boxes, which are kept. The boxes fully outside of the image are always dropped.

        Notes
        -----
        The limits are compared with a tolerance of ``1e-9``, so that the boxes, which lost nothing, are not dropped
        with ``0.0`` because of floating point errors of the transforms.

        """
        clipped, unclipped = self.__data, self.unclipped
        areas, clipped_areas = self.unclipped_areas(), self.areas()

        # Boxes, whose content has left the image, are always dropped. A box without area is outside, if it was moved
        lost = (clipped_areas == 0) & ((areas > 0) | np.any(clipped != unclipped, axis=1))
        keep = ~lost
        if max_area_loss is not None:
            # Shares of the image area, so that resizing the whole image does not change them
            share_before = before.areas() / (before.height * before.width)
            share_after = clipped_areas / (self.__height * self.__width)
            keep &= share_after >= (1 - max_area_loss) * share_before * (1 - _TOLERANCE)
        if max_outside is not None:
            # Boxes without an area are outside if clipping moves them
            outside = np.where(
                areas > 0,
                1 - clipped_areas / np.where(areas > 0, areas, 1),
                np.any(clipped != unclipped, axis=1).astype(float),
            )
            keep &= outside <= max_outside + _TOLERANCE

        labels = None if self.__labels is None else self.__labels[keep]
        return BoundingBoxes(clipped[keep], self.__height, self.__width, labels=labels)

    @property
    def data(self):
        """Boxes ``Nx4`` in the VOC format."""
        return self.__data

    @property
    def labels(self):
        return self.__labels

    @property
    def unclipped(self):
        """Boxes ``Nx4`` in the VOC format before clipping to the image."""
        return self.__data if self.__unclipped is None else self.__unclipped

    @property
    def height(self):
        return self.__height

    @property
    def width(self):
        return self.__width

    def __len__(self):
        return self.__data.shape[0]

    def __eq__(self, other):
        if not isinstance(other, BoundingBoxes):
            return False
        if (self.height, self.width) != (other.height, other.width) or not np.array_equal(self.data, other.data):
            return False
        if self.labels is None or other.labels is None:
            return self.labels is None and other.labels is None
        return np.array_equal(self.labels, other.labels)

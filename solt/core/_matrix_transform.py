"""Base class of the transforms defined by a transform matrix."""

from abc import abstractmethod

import cv2
import numpy as np

from solt.constants import ALLOWED_INTERPOLATIONS, ALLOWED_PADDINGS
from solt.utils import distance_map_border, distance_map_handler, img_shape_checker, mask_handler

from ._annotations import Keypoints
from ._base_transforms import BaseTransform, InterpolationPropertyHolder, PaddingPropertyHolder

_SUPPORTED_WARP = (
    "supported are uint8, uint16, int16, float32 and float64 data, and int8 and int32 data with the "
    "nearest interpolation"
)


class MatrixTransform(BaseTransform, InterpolationPropertyHolder, PaddingPropertyHolder):
    """
    Matrix Transform abstract class. (Affine and Homography).
    Does all the transforms around the image /  center.

    The size of the output depends on the data:

    * Without keypoints (fast mode), the output has the size of the input, and the content, which leaves the frame, is
      cut off. Bounding boxes are clipped to it.
    * With keypoints, or with ``ignore_fast_mode=True``, the frame is recomputed from the transformed corners of the
      image, e.g. a rotated image gets a larger frame, so that its keypoints stay inside.

    ``Translate`` keeps the size of the input in both cases: it moves the content and the keypoints together, and
    what leaves the frame is cut off.

    A ``Stream`` with ``optimize_stack=True`` follows the same rule for the fused transform. ``Rotate90`` by an odd
    number of quarter turns swaps the width and the height of the output also there.

    Masks with more than 4 channels are warped in groups of at most 4 channels, since OpenCV gives wrong values or
    fails with more channels. A group never has exactly 2 channels: OpenCV 5.0.0 warps them wrongly, so such masks (and
    a remainder of 2 channels) are warped channel by channel. Images have 1 or 3 channels, and distance maps one, so
    they are warped at once. ``float16`` masks are warped in ``float32``, ``bool`` masks in
    ``uint8``, and ``int64`` masks in ``int32``. The data, which OpenCV cannot warp with the interpolation (e.g.
    ``int8`` or ``int32`` ones with the bilinear one, or ``uint32``), raises ``TypeError``.

    The recomputed frame must have at least 2 pixels per side and at most ``max_frame_pixels`` (64 megapixels)
    pixels, and must be finite, otherwise ``ValueError`` is raised. For projections, the corners must not be beyond
    the horizon, i.e. their homogeneous coordinate must be positive.

    It is recommended to follow the geometric transforms with ``Crop`` (and ``Pad``, if the frame can get smaller than
    the crop), so that all the outputs have the same size.

    Reflective padding cannot be used with keypoints or bounding boxes: it mirrors the objects of the image, and the
    mirrored ones would have no annotations.

    Parameters
    ----------
    interpolation : str
        Interpolation mode.
    padding : str or None
        Padding Mode.
    p : float
        Probability of transform's execution.
    affine : bool
        Whether the transform is affine, i.e. not projective.
    ignore_fast_mode : bool
        Whether to ignore the fast mode, i.e. to recompute the coordinate frame. In a ``Stream``, the setting of the
        stream overrides it.

    """

    max_frame_pixels = 64 * 10**6
    """The largest area of the recomputed frame in pixels (64 megapixels), a sanity limit against runaway parameters."""

    def __init__(
        self,
        interpolation="bilinear",
        padding="z",
        p=0.5,
        affine=True,
        ignore_fast_mode=False,
    ):
        BaseTransform.__init__(self, p=p, data_indices=None)
        InterpolationPropertyHolder.__init__(self, interpolation=interpolation)
        PaddingPropertyHolder.__init__(self, padding=padding)

        self.ignore_fast_mode = ignore_fast_mode
        self.affine = affine
        self.reset_state()

    def reset_state(self):
        BaseTransform.reset_state(self)
        self.state_dict["transform_matrix"] = np.eye(3)
        # Whether the transform swaps the width and the height of the data, e.g. Rotate90 by an odd number of turns
        self.state_dict["transposed"] = False
        self.state_dict["fast_mode"] = False

    def fuse_with(self, trf):
        """
        Takes a transform an performs a matrix fusion. This is useful to optimize the computations

        The interpolation and padding of ``trf`` are used, unless only the ones of this transform are ``strict``.

        Parameters
        ----------
        trf : MatrixTransform

        """

        # A strict setting wins over an inherited one
        if trf.padding is not None and (trf.padding[1] == "strict" or self.padding[1] != "strict"):
            self.padding = trf.padding
        if trf.interpolation[1] == "strict" or self.interpolation[1] != "strict":
            self.interpolation = trf.interpolation
        # A projective transform makes the fused one projective, which needs the perspective warp
        self.affine = self.affine and trf.affine

        self.state_dict["transform_matrix"] = trf.state_dict["transform_matrix"] @ self.state_dict["transform_matrix"]
        self.state_dict["transposed"] = self.state_dict["transposed"] != trf.state_dict["transposed"]
        self.state_dict["fast_mode"] = self.state_dict["fast_mode"] and trf.state_dict["fast_mode"]

    def sample_transform(self, data):
        """
        Samples the transform and corrects for frame change.

        Returns
        -------
        None

        """
        super(MatrixTransform, self).sample_transform(data)
        self.sample_transform_matrix(data)  # Only this method needs to be implemented!

        # If we are in fast mode, we do not have to recompute the the new coordinate frame!
        self.state_dict["fast_mode"] = "P" not in data.data_format and not self.ignore_fast_mode
        self.correct_transform()

    def _creates_padding(self):
        return True

    @staticmethod
    def _is_pixel_grid_isometry(transform_matrix):
        # Rotations by multiples of 90 degrees and flips, with an integer translation
        linear = transform_matrix[:2, :2]
        return np.allclose(transform_matrix, np.round(transform_matrix)) and np.allclose(linear @ linear.T, np.eye(2))

    @staticmethod
    def move_transform_to_origin(transform_matrix, origin):
        # First we correct the transformation so that it is performed around the origin
        transform_matrix = transform_matrix.copy()
        t_origin = np.array([1, 0, -origin[0], 0, 1, -origin[1], 0, 0, 1]).reshape((3, 3))

        t_origin_back = np.array([1, 0, origin[0], 0, 1, origin[1], 0, 0, 1]).reshape((3, 3))
        transform_matrix = np.dot(t_origin_back, np.dot(transform_matrix, t_origin))

        return transform_matrix

    @staticmethod
    def recompute_coordinate_frame(transform_matrix, width, height):
        coord_frame = np.array([[0, 0, 1], [0, height, 1], [width, height, 1], [width, 0, 1]])
        new_frame = np.dot(transform_matrix, coord_frame.T).T
        if not np.all(np.isfinite(new_frame)):
            raise ValueError(f"the transformed frame is not finite, got {new_frame.tolist()}")
        if np.any(new_frame[:, -1] <= 0):
            raise ValueError(
                "the corners of the frame are beyond the horizon of the projection (non-positive homogeneous "
                f"coordinate), got {new_frame[:, -1].tolist()}"
            )
        new_frame[:, 0] /= new_frame[:, -1]
        new_frame[:, 1] /= new_frame[:, -1]
        new_frame = new_frame[:, :-1]
        # Computing the new coordinates

        # If during the transform, we obtained negative coordinates, we have to move to the origin
        if np.any(new_frame[:, 0] < 0):
            new_frame[:, 0] += abs(new_frame[:, 0].min())
        if np.any(new_frame[:, 1] < 0):
            new_frame[:, 1] += abs(new_frame[:, 1].min())

        new_frame[:, 0] -= new_frame[:, 0].min()
        new_frame[:, 1] -= new_frame[:, 1].min()
        w_new = int(np.round(new_frame[:, 0].max()))
        h_new = int(np.round(new_frame[:, 1].max()))

        if w_new < 2 or h_new < 2:
            raise ValueError(
                f"the computed frame (width, height) = ({w_new}, {h_new}) must be at least 2 pixels per side"
            )
        if w_new * h_new > MatrixTransform.max_frame_pixels:
            raise ValueError(
                f"the computed frame (width, height) = ({w_new}, {h_new}) must not exceed "
                f"{MatrixTransform.max_frame_pixels // 10**6} megapixels"
            )

        return h_new, w_new

    @staticmethod
    def correct_for_frame_change(transform_matrix: np.ndarray, width: int, height: int):
        """
        Method takes a matrix transform, and modifies its origin.

        Parameters
        ----------
        transform_matrix : numpy.ndarray
            Transform (3x3) matrix
        width : int
            Width of the coordinate frame
        height : int
            Height of the coordinate frame
        Returns
        -------
        out : numpy.ndarray
            Modified Transform matrix

        """
        origin = [(width - 1) / 2, (height - 1) / 2]
        # First, let's make sure that our transformation matrix is applied at the origin
        transform_matrix = MatrixTransform.move_transform_to_origin(transform_matrix, origin)
        # Now, if we think of scaling, rotation and translation, the image size gets increased
        # when we apply any geometric transform. Default behaviour in OpenCV is designed to crop the
        # image edges, which the full geometric transform avoids.

        # If we imagine that the image edges are a rectangle, we can rotate it around the origin
        # to obtain the new coordinate frame
        h_new, w_new = MatrixTransform.recompute_coordinate_frame(transform_matrix, width, height)
        if np.allclose(transform_matrix[2], [0, 0, 1]):
            # An affine transform keeps the origin in the centre of the new frame
            transform_matrix[0, -1] += (w_new - 1) / 2 - origin[0]
            transform_matrix[1, -1] += (h_new - 1) / 2 - origin[1]
        else:
            # A projective transform does not keep the image symmetric around the origin, so the warped image is moved
            # to the top left corner of the new frame. The shift is applied after the transform: adding it to the
            # matrix would be divided by the perspective term, which differs over the image.
            coord_frame = np.array([[0, 0, 1], [0, height, 1], [width, height, 1], [width, 0, 1]], dtype=float)
            warped = transform_matrix @ coord_frame.T
            warped = warped[:2] / warped[2]
            shift = np.array([[1, 0, -warped[0].min()], [0, 1, -warped[1].min()], [0, 0, 1]])
            transform_matrix = shift @ transform_matrix

        return transform_matrix, w_new, h_new

    @abstractmethod
    def sample_transform_matrix(self, data):
        """
        Method that is called to sample the transform matrix

        """

    def _frame_message(self, reason, w, h, tm):
        return (
            f"{type(self).__name__}: {reason}; the input frame (width, height) = ({w}, {h}), "
            f"the transform matrix is {tm.tolist()}"
        )

    def correct_transform(self):
        """
        Computes the transform matrix and the size of the output from the sampled (and fused) transform matrix.

        In the fast mode, the output has the size of the input (swapped, if the transform swaps the width and the
        height), and the transform is applied around the centre of the data. Otherwise, the frame is recomputed from
        the transformed corners of the image.

        """
        h, w = self.state_dict["h"], self.state_dict["w"]
        tm = self.state_dict["transform_matrix"]
        if not self.state_dict["fast_mode"]:
            # With keypoints, the frame is recomputed from the transformed corners of the image
            try:
                tm_corr, w_new, h_new = MatrixTransform.correct_for_frame_change(tm, w, h)
            except ValueError as e:
                raise ValueError(self._frame_message(e, w, h, tm)) from e
        else:
            h_new, w_new = (w, h) if self.state_dict["transposed"] else (h, w)
            # First, let's make sure that our transformation matrix is applied at the origin
            t_origin = np.array([[1, 0, -(w - 1) / 2], [0, 1, -(h - 1) / 2], [0, 0, 1]])
            t_origin_back = np.array([[1, 0, (w_new - 1) / 2], [0, 1, (h_new - 1) / 2], [0, 0, 1]])
            tm_corr = t_origin_back @ tm @ t_origin
            if MatrixTransform._is_pixel_grid_isometry(tm):
                # E.g. for a rotation by 90 degrees, when the width and the height have different parity, the centred
                # transform moves the pixels in between the pixels. Half a pixel shift avoids the interpolation.
                tm_corr[:2, 2] = np.floor(tm_corr[:2, 2] + 1e-6)
            if not np.all(np.isfinite(tm_corr)):
                raise ValueError(self._frame_message("the transform matrix is not finite", w, h, tm))
            corners = np.array([[0, 0, 1], [0, h, 1], [w, h, 1], [w, 0, 1]], dtype=float)
            if np.any(corners @ tm_corr[2] <= 0):
                raise ValueError(
                    self._frame_message("the corners of the image are beyond the horizon of the projection", w, h, tm)
                )
        self.state_dict["h_new"], self.state_dict["w_new"] = h_new, w_new
        self.state_dict["transform_matrix_corrected"] = tm_corr

    def parse_settings(self, settings):
        interp = ALLOWED_INTERPOLATIONS[self.interpolation[0]]
        if settings["interpolation"][1] == "strict":
            interp = ALLOWED_INTERPOLATIONS[settings["interpolation"][0]]

        padding = ALLOWED_PADDINGS[self.padding[0]]
        if settings["padding"][1] == "strict":
            padding = ALLOWED_PADDINGS[settings["padding"][0]]

        return interp, padding

    def _apply_img_or_mask(self, img: np.ndarray, settings: dict):
        """
        Applies a transform to an image or mask without controlling the shapes.

        Parameters
        ----------
        img : numpy.ndarray
            Image or mask
        settings : dict
            Item-wise settings

        Returns
        -------
        out : numpy.ndarray
            Warped image

        """

        if self.affine:
            return self._apply_img_or_mask_affine(img, settings)
        else:
            return self._apply_img_or_mask_perspective(img, settings)

    def _apply_img_or_mask_perspective(self, img: np.ndarray, settings: dict):
        h_new, w_new = self.state_dict["h_new"], self.state_dict["w_new"]
        interp, padding = self.parse_settings(settings)
        transf_m = self.state_dict["transform_matrix_corrected"]

        def warp(chunk):
            return cv2.warpPerspective(chunk, transf_m, (w_new, h_new), flags=interp, borderMode=padding)

        return self._warp_in_groups(warp, img, settings)

    def _apply_img_or_mask_affine(self, img: np.ndarray, settings: dict):
        h_new, w_new = self.state_dict["h_new"], self.state_dict["w_new"]
        interp, padding = self.parse_settings(settings)
        transf_m = self.state_dict["transform_matrix_corrected"]

        def warp(chunk):
            return cv2.warpAffine(chunk, transf_m[:2, :], (w_new, h_new), flags=interp, borderMode=padding)

        return self._warp_in_groups(warp, img, settings)

    def _warp_in_groups(self, warp, img: np.ndarray, settings: dict):
        """
        Warps the image or mask in groups of at most 4 channels, since OpenCV gives wrong values (and fails for the
        bicubic interpolation) with more channels. A group never has exactly 2 channels, which OpenCV 5.0.0 warps
        wrongly: they are warped one by one. Raises ``TypeError``, if OpenCV cannot warp the data.

        """

        interpolation, padding = (
            settings[name][0] if settings[name][1] == "strict" else getattr(self, name)[0]
            for name in ("interpolation", "padding")
        )

        def apply(chunk):
            try:
                res = warp(chunk)
            except cv2.error as e:
                raise TypeError(
                    f"{type(self).__name__}: data of dtype {chunk.dtype} cannot be warped with "
                    f"interpolation={interpolation!r} and padding={padding!r}, got shape {img.shape}; "
                    f"{_SUPPORTED_WARP}"
                ) from e
            if res.dtype != chunk.dtype:
                # E.g. OpenCV warps int64 and uint64 data as int32
                raise TypeError(
                    f"{type(self).__name__}: data of dtype {chunk.dtype} cannot be warped with "
                    f"interpolation={interpolation!r} and padding={padding!r}, got shape {img.shape}; "
                    f"{_SUPPORTED_WARP}"
                )
            if chunk.ndim == 3 and res.ndim == 2:
                res = res[:, :, np.newaxis]
            return res

        if img.ndim == 2:
            return apply(img)
        groups = []
        for start in range(0, img.shape[2], 4):
            stop = min(start + 4, img.shape[2])
            if stop - start == 2:
                groups.extend([(start, start + 1), (start + 1, stop)])
            else:
                groups.append((start, stop))
        if len(groups) == 1:
            return apply(img)
        return np.concatenate([apply(img[:, :, start:stop]) for start, stop in groups], axis=2)

    @img_shape_checker
    def _apply_img(self, img: np.ndarray, settings: dict):
        """
        Applies a matrix transform to an image.
        If padding is None, the default behavior (zero padding) is expected.

        Parameters
        ----------
        img : numpy.ndarray
            Input Image
        settings : dict
            Item-wise settings

        Returns
        -------
        out : numpy.ndarray
            Output Image

        """

        return self._apply_img_or_mask(img, settings)

    @mask_handler
    def _apply_mask(self, mask: np.ndarray, settings: dict):
        """
        Abstract method, which defines the transform's behaviour when it is applied to masks HxW.

        If padding is None, the default behavior (zero padding) is expected.

        Parameters
        ----------
        mask : numpy.ndarray
            Mask to be augmented
        settings : dict
            Item-wise settings

        Returns
        -------
        out : numpy.ndarray
            Result

        """
        return self._apply_img_or_mask(mask, settings)

    def distance_scale(self):
        """
        Returns the factor, by which the transform changes the distances around the image center.

        It is the square root of the area change, i.e. of the Jacobian determinant of the transform. For a homography
        ``H``, it equals to ``det(H) / w ** 3``, where ``w`` is the homogeneous coordinate of the transformed center.
        This is exact for the similarity transforms (rotation, uniform scaling and translation), and an approximation
        otherwise.

        """
        transf_m = self.state_dict["transform_matrix_corrected"]
        center = np.array([(self.state_dict["w"] - 1) / 2, (self.state_dict["h"] - 1) / 2, 1])
        w = transf_m[2] @ center
        return np.sqrt(abs(np.linalg.det(transf_m) / w**3))

    @distance_map_handler
    def _apply_distance_map(self, dmap: np.ndarray, settings: dict):
        """
        Applies a matrix transform to a distance map, and rescales its values accordingly.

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
        h_new, w_new = self.state_dict["h_new"], self.state_dict["w_new"]
        interp, padding = self.parse_settings(settings)
        border_mode, border_value = distance_map_border(padding, settings)
        transf_m = self.state_dict["transform_matrix_corrected"]
        # The values are rescaled before warping, so that the fill value is used as is
        dmap = dmap * float(self.distance_scale())
        if self.affine:
            return cv2.warpAffine(
                dmap, transf_m[:2, :], (w_new, h_new), flags=interp, borderMode=border_mode, borderValue=border_value
            )
        return cv2.warpPerspective(
            dmap, transf_m, (w_new, h_new), flags=interp, borderMode=border_mode, borderValue=border_value
        )

    def _apply_labels(self, labels, settings: dict):
        """
        Transform's application to labels. Simply returns them back without modifications.

        Parameters
        ----------
        labels : numpy.ndarray
            Array of labels.
        settings : dict
            Item-wise settings

        Returns
        -------
        out : numpy.ndarray
            Result

        """
        return labels

    def _apply_pts(self, pts: Keypoints, settings: dict):
        """
        Abstract method, which defines the transform's behaviour when it is applied to keypoints.

        Parameters
        ----------
        pts : Keypoints
            Keypoints object
        settings : dict
            Item-wise settings

        Returns
        -------
        out : Keypoints
            Result

        """
        if self.padding[0] == "r":
            raise ValueError(
                f"{type(self).__name__}: padding must not be reflective ('r') for keypoints, got {self.padding[0]!r}"
            )

        pts_data = pts.data.copy()

        w_new = self.state_dict["w_new"]
        h_new = self.state_dict["h_new"]
        tm_corr = self.state_dict["transform_matrix_corrected"]

        pts_data = np.hstack((pts_data, np.ones((pts_data.shape[0], 1))))
        pts_data = np.dot(tm_corr, pts_data.T).T

        pts_data[:, 0] /= pts_data[:, 2]
        pts_data[:, 1] /= pts_data[:, 2]

        return Keypoints(pts_data[:, :-1], h_new, w_new)

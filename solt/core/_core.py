import collections.abc
import copy
import numbers
import random

import numpy as np

from solt.constants import ALLOWED_INTERPOLATIONS, ALLOWED_PADDINGS
from solt.utils import Serializable, validate_parameter
from solt.utils._utils import _to_builtin

from ._base_transforms import BaseTransform
from ._conditions import condition_holds, parse_condition
from ._data import DataContainer
from ._matrix_transform import MatrixTransform


class Stream(Serializable):
    """
    Stream class. Executes the list of transformations.

    The stream can be called directly on a dict of items,
    which get converted into a DataContainer. Note that the DataContainer assumes
    **the same** coordinate system for all the items it is storing.
    For instance, the behavior shown below is not supported for any stream:

    .. highlight:: python
    .. code-block:: python

        import solt.transforms as slt
        import numpy as np

        trf = solt.Stream([slt.Resize(resize_to=(50, 50)),
                               slt.Flip()])
        img1 = np.ones((100, 100, 3), dtype=np.uint8)
        img2 = np.ones((110, 110, 3), dtype=np.uint8)
        trf({'images': (img1, img2)})

    Parameters
    ----------
    transforms : list or None
        List of transforms to execute
    interpolation : str or None
        Stream-wide settings for interpolation. If for some particular transform your would like
        to still use its own mode, simply pass ``(<interpolation_value>, 'strict')``
        in the constructor of that transform.
    padding : str or None
        Stream-wide settings for padding. If for some particular transform your would like
        to still use its own mode, simply pass ``(<padding_value>, 'strict')``
        in the constructor of that transform.
    optimize_stack : bool
        Whether to run transforms stack optimization. It can only be useful if many matrix transformations are
        in a row. Every transform in the stream must then be a ``MatrixTransform`` (otherwise ``TypeError`` is raised
        at the call), nested streams and other transforms are not supported.
    ignore_fast_mode : bool
        Whether to ignore the fast mode. This option enables full geometric transforms. It always overrides the
        setting of the matrix transforms, including the ones in nested streams. Data with keypoints uses the full
        geometric transforms regardless of it. See ``MatrixTransform`` for the size of the output.
    shuffle : bool
        Whether to shuffle the transforms before applying them.
    in_place : bool
        Whether the transforms may modify the input arrays in place. Transforms do not copy the data unless
        necessary, e.g. ``CutOut`` writes into the image it receives, and ``Crop`` returns a view. If ``False``, the
        stream copies the input data once before applying the transforms, so the original arrays stay unchanged.
    max_bbox_area_loss : float or None
        Bounding boxes are dropped (with their labels), if their share of the image area at the end of the stream is
        smaller than at its start by more than this fraction. ``0.9`` by default, i.e. the boxes, which became more
        than 10 times smaller relative to the image, are dropped. Resizing the whole image does not change the share,
        while e.g. ``Scale`` in the same frame or ``Pad`` decrease it. ``None`` disables this check.
    max_bbox_outside : float or None
        Bounding boxes are dropped (with their labels), if more than this fraction of their area is outside the image
        at the end of the stream. ``0.5`` by default. ``None`` disables this check.
    n : int or tuple of int or None
        How many of the transforms to apply, chosen at random without repetition at every call, in a random order.
        If a tuple (or list), the number is chosen uniformly from its values at every call, e.g. ``n=(1, 3)``
        applies either 1 or 3 transforms. Every value must be between 0 and the number of transforms. ``None``
        (default) applies all of them, in their order (or shuffled, with ``shuffle``).
    probs : list of float or None
        Probabilities of the transforms to be chosen, with ``n``. If None, they are chosen uniformly.
    condition : dict or None
        On which data the stream applies: the rest passes on as it is. ``None`` (default): on all. A condition
        compares a named label (``{"label": "view", "op": "eq", "value": "lateral"}``, with the data
        ``{..., 'labels': {'view': 'lateral'}}``; the ops ``eq``, ``ne``, ``in``, and for numbers ``gt``, ``ge``,
        ``lt``, ``le``), or checks the classes of a mask (``{"mask": 1, "labels": [2, 3], "min_pixels": 50}``, the
        mask counted among all the items, like ``data_indices``), and ``{"all": [...]}``, ``{"any": [...]}`` and
        ``{"not": ...}`` combine them. See ``solt.core._conditions``. Checked on the data as the stream gets it,
        e.g. after a crop before it.

    Notes
    -----
    **Choosing and conditions.** A stream checks its ``condition`` first, then chooses its ``n`` transforms. When the
    condition does not hold, the stream draws no random numbers, so the transforms after it draw others than they
    would after the applied ones; a pipeline seeded per sample is reproducible all the same. For example, any of the
    eight square orientations, for the lateral views only, and one of two intensity changes:

    .. highlight:: python
    .. code-block:: python

        stream = solt.Stream([
            solt.Stream([slt.Flip(axis=0), slt.Flip(axis=1), slt.Rotate90(k=1)],
                        condition={"label": "view", "op": "eq", "value": "lateral"}),
            solt.Stream([slt.GammaCorrection(gamma_range=0.5, p=1), slt.Blur(p=1)], n=1),
        ])
        stream({"image": img, "mask": mask, "labels": {"view": "lateral"}})

    **One transform object must belong to one stream.** A stream sets its ``interpolation``, ``padding`` and
    ``ignore_fast_mode`` on the transform objects it contains, i.e. it modifies the objects of the caller (it does not
    copy them). If the same object is put into several streams, it gets the settings of the last stream created or
    reset, which the other streams then apply as well, while their own ``interpolation`` and ``padding`` attributes
    (and ``to_dict``) still show their own values. Create separate transform objects, or use ``copy.deepcopy``.

    **Output.** The tensors of ``to_torch`` (the default result of a stream) have the dtype ``float32`` for masks and
    distance maps, so integer ids above ``2**24`` are rounded, and ``uint64`` values above ``2**63`` turn negative.
    ``data_indices`` of a transform index the items of the data container (all the types, in the order of its
    format), not only the images: for ``'MII'``, ``data_indices=(1,)`` selects the first image.

    **Reproducibility with the PyTorch DataLoader.** With ``num_workers > 0``, seed both ``random`` and
    ``torch.manual_seed`` (the workers derive their seeds from them), e.g. with ``worker_init_fn``, to get the same
    augmentations in every run. On macOS, OpenCV 5 crashes (segfaults) in forked child processes, if the parent has
    already used OpenCV: use the ``spawn`` start method (``multiprocessing_context="spawn"``).

    ``DataContainer`` clips the bounding boxes to the image after every transform, and tracks the unclipped ones.
    At the end, the stream drops the boxes, which exceed ``max_bbox_area_loss`` or ``max_bbox_outside``, and the boxes
    fully outside of the image, also if both checks are disabled. Nested streams leave this to the outermost one.

    **Thread safety.** The transforms store the random parameters, which they sample for a call, on the transform
    objects themselves until the call ends. A ``Stream`` (and any transform in it) must therefore not be called from
    several threads at the same time: the calls overwrite each other's parameters, which raises ``KeyError`` or
    applies different parameters to the items (e.g. an image and its mask) of one call. Create one pipeline per
    thread instead, e.g. with ``copy.deepcopy``. Separate processes are not affected, so the worker processes of the
    PyTorch ``DataLoader`` (``num_workers > 0``), which get their own copy of the dataset and its pipeline, are safe.

    """

    serializable_name = "stream"
    """
    How the class should be stored in the registry"""

    def __init__(
        self,
        transforms=None,
        interpolation=None,
        padding=None,
        optimize_stack=False,
        ignore_fast_mode=False,
        shuffle=False,
        in_place=True,
        max_bbox_area_loss=0.9,
        max_bbox_outside=0.5,
        n=None,
        probs=None,
        condition=None,
    ):
        super(Stream, self).__init__()

        transforms = Stream._validate_transforms(transforms)
        for name, value in (
            ("optimize_stack", optimize_stack),
            ("ignore_fast_mode", ignore_fast_mode),
            ("shuffle", shuffle),
            ("in_place", in_place),
        ):
            Stream._validate_bool(value, name)

        self.shuffle = shuffle
        self.in_place = in_place
        self.max_bbox_area_loss = Stream._validate_fraction(max_bbox_area_loss, "max_bbox_area_loss")
        self.max_bbox_outside = Stream._validate_fraction(max_bbox_outside, "max_bbox_outside")
        self.optimize_stack = optimize_stack
        self.interpolation = interpolation
        self.padding = padding
        self.ignore_fast_mode = ignore_fast_mode
        self.transforms = transforms
        self.n = Stream._validate_n(n, transforms)
        if probs is not None and n is None:
            raise ValueError("Stream: probs are the probabilities of choosing n transforms, give n too")
        self.probs = Stream._validate_probs(probs, transforms, self.n)
        if shuffle and n is not None:
            raise ValueError("Stream: shuffle with n, the chosen transforms are applied in a random order already")
        self.condition = None if condition is None else parse_condition(condition, "Stream: condition")

        # The setting of the stream always overrides the one of its transforms and nested streams
        self.reset_ignore_fast_mode(ignore_fast_mode)
        self.reset_padding(padding)
        self.reset_interpolation(interpolation)

    def reset_ignore_fast_mode(self, value):
        """
        Sets whether to ignore the fast mode for all the matrix transforms of the stream, including the nested streams.

        Parameters
        ----------
        value : bool
            Whether to ignore the fast mode.

        """
        if not isinstance(value, bool):
            raise TypeError(f"Stream.reset_ignore_fast_mode: value must be a bool, got {value!r}")
        self.ignore_fast_mode = value
        for trf in self.transforms:
            if isinstance(trf, MatrixTransform):
                trf.ignore_fast_mode = value
            elif isinstance(trf, Stream):
                trf.reset_ignore_fast_mode(value)

    def reset_interpolation(self, value):
        """
        Resets the interpolation for the whole pipeline of transforms.

        Parameters
        ----------
        value : str or None
            A value from ``solt.constants.ALLOWED_INTERPOLATIONS``

        See also
        --------
        solt.constants.ALLOWED_INTERPOLATIONS

        """
        if value is None:
            return
        validate_parameter(value, ALLOWED_INTERPOLATIONS, "bilinear", heritable=False, name="interpolation")
        self.interpolation = value
        for trf in self.transforms:
            if self.interpolation is not None and hasattr(trf, "interpolation"):
                if isinstance(trf, BaseTransform):
                    if trf.interpolation[1] != "strict":
                        trf.interpolation = (self.interpolation, trf.interpolation[1])
                else:  # A stream: the elements of a stream are transforms or streams
                    trf.reset_interpolation(self.interpolation)

    def reset_padding(self, value):
        """
        Allows to reset the padding for the whole Stream

        Parameters
        ----------
        value : str
            Should be a string from ``solt.constants.ALLOWED_PADDINGS``

        See also
        --------
        solt.constants.ALLOWED_PADDINGS

        """
        if value is None:
            return
        validate_parameter(value, ALLOWED_PADDINGS, "z", heritable=False, name="padding")
        self.padding = value
        for trf in self.transforms:
            if self.padding is not None and hasattr(trf, "padding"):
                if isinstance(trf, BaseTransform):
                    if trf.padding[1] != "strict":
                        trf.padding = (self.padding, trf.padding[1])
                else:  # A stream: the elements of a stream are transforms or streams
                    trf.reset_padding(self.padding)

    def __call__(
        self,
        data,
        return_torch=True,
        as_dict=True,
        scale_keypoints=True,
        normalize=True,
        mean=None,
        std=None,
    ):
        """
        Executes the list of the pre-defined transformations for a given data container.

        Parameters
        ----------
        data : DataContainer or dict
            Data to be augmented. See ``solt.core.DataContainer.from_dict`` for details.
        return_torch : bool
            Whether to convert the result into a torch tensors. By default, it is false for transforms and
            true for the streams.
        as_dict : bool
            Whether to pool the results into a dict. See ``solt.core.DataContainer.to_torch`` for details
        scale_keypoints : bool
            Whether to scale the keypoints into 0-1 range
        normalize : bool
            Whether to normalize the resulting tensor. If mean or std args are None,
            ImageNet statistics will be used
        mean : None or tuple of float or np.ndarray or torch.FloatTensor
            Mean to subtract for the converted tensor
        std : None or tuple of float or np.ndarray or torch.FloatTensor
            Std to divide by for the converted tensor

        Returns
        -------
        out : DataContainer or dict or list
            Result

        """

        data = self.wrap_data(data)
        bboxes = [item for item, t, _ in data if t == "B"]
        res: DataContainer = self._apply(data)
        if bboxes:
            res = self.filter_bboxes(bboxes, res)

        if return_torch:
            return res.to_torch(
                as_dict=as_dict,
                scale_keypoints=scale_keypoints,
                normalize=normalize,
                mean=mean,
                std=std,
            )
        return res

    @staticmethod
    def optimize_transforms_stack(transforms, data):
        """
        Static method which fuses the transformations

        Parameters
        ----------
        transforms : list
            A list of transforms
        data : DataContainer
            Data container to be used to sample the transforms

        Returns
        -------
        out : list
            An optimized list of transforms

        """
        # First we should create a stack
        transforms_stack = []
        for trf in transforms:
            if isinstance(trf, MatrixTransform):
                # The transforms of the stream must not change: the first one would get the matrices, the interpolation
                # and the padding of the others. A shallow copy with its own state is enough, no arrays are copied.
                trf = copy.copy(trf)
                trf.reset_state()
                if trf.use_transform():
                    trf.sample_transform(data)
                    if len(transforms_stack) == 0:
                        transforms_stack.append(trf)
                    else:
                        transforms_stack[-1].fuse_with(trf)
            else:
                raise TypeError(
                    "Stream: the optimized stack supports only the Matrix transforms, "
                    f"got {type(trf).__name__} (use optimize_stack=False for nested streams and other transforms)"
                )

        if len(transforms_stack) > 0:
            transforms_stack[-1].correct_transform()
        return transforms_stack

    @staticmethod
    def _validate_transforms(transforms):
        if transforms is None:
            return []
        if isinstance(transforms, (str, bytes)) or not isinstance(transforms, collections.abc.Iterable):
            raise TypeError(f"Stream: transforms must be a list or None, got {transforms!r}")
        # A generator can be iterated only once
        transforms = list(transforms)
        for trf in transforms:
            if not isinstance(trf, BaseTransform) and not isinstance(trf, Stream):
                raise TypeError(
                    "Stream: transforms must contain BaseTransform or Stream objects, " f"got {type(trf).__name__}"
                )
        return transforms

    @staticmethod
    def _validate_n(n, transforms):
        if n is None:
            return None
        if isinstance(n, (tuple, list)):
            n = tuple(n)
            if len(n) == 0:
                raise ValueError("Stream: n must be a non-empty tuple of ints or an int, got an empty tuple")
            if not all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in n):
                raise TypeError(f"Stream: n must contain only ints, got {n!r}")
            n = tuple(int(x) for x in n)
        elif not isinstance(n, numbers.Integral) or isinstance(n, bool):
            raise TypeError(f"Stream: n must be an int or a tuple of ints, got {n!r}")
        else:
            n = int(n)
        if any(x < 0 or x > len(transforms) for x in (n if isinstance(n, tuple) else (n,))):
            raise ValueError(f"Stream: n must be between 0 and the number of transforms ({len(transforms)}), got {n!r}")
        return n

    @staticmethod
    def _validate_probs(probs, transforms, n):
        if probs is None:
            return None
        if not isinstance(probs, (list, tuple, np.ndarray)) or (isinstance(probs, np.ndarray) and probs.ndim != 1):
            raise TypeError(f"Stream: probs must be a list of numbers or None, got {probs!r}")
        if len(probs) != len(transforms):
            raise ValueError(
                f"Stream: probs must have one probability per transform ({len(transforms)}), " f"got {len(probs)}"
            )
        for x in probs:
            if not isinstance(x, numbers.Real) or isinstance(x, bool):
                raise TypeError(f"Stream: probs must contain only numbers, got {x!r}")
        probs = [_to_builtin(x) for x in probs]
        for x in probs:
            if not np.isfinite(x):
                raise ValueError(f"Stream: probs must be finite, got {x!r}")
            if x < 0:
                raise ValueError(f"Stream: probs must be non-negative, got {x!r}")
        if sum(probs) <= 0:
            raise ValueError(f"Stream: probs must have a positive sum, got {probs!r}")
        non_zero = sum(x > 0 for x in probs)
        if max(n if isinstance(n, tuple) else (n,)) > non_zero:
            raise ValueError(
                f"Stream: probs must have at least n non-zero probabilities, as the transforms are "
                f"selected without repetition, got {probs!r} for n={n!r}"
            )
        return probs

    @staticmethod
    def _validate_bool(value, name):
        if not isinstance(value, bool):
            raise TypeError(f"Stream: {name} must be a bool, got {value!r}")

    @staticmethod
    def _validate_fraction(value, name):
        if value is None:
            return None
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise TypeError(f"Stream: {name} must be a number or None, got {value!r}")
        if not 0 <= value <= 1:
            raise ValueError(f"Stream: {name} must be between 0 and 1, got {value!r}")
        return value.item() if isinstance(value, np.generic) else value

    def _apply(self, data):
        """
        Applies the transforms of the stream to a data container, without the final processing of ``__call__``.

        Parameters
        ----------
        data : DataContainer
            Data to be augmented

        Returns
        -------
        out : DataContainer
            Result

        """
        if not self.holds(data):
            return data
        if self.n is None:
            return Stream.exec_stream(self.transforms, data, self.optimize_stack, self.shuffle)
        if len(self.transforms) == 0:
            return data
        # One draw from random seeds the choice, as SelectiveStream of 0.3 did, so its pipelines augment as before
        random_state = np.random.RandomState(random.randint(0, 2**32 - 1))
        n = random_state.choice(self.n) if isinstance(self.n, tuple) else self.n
        probs = None if self.probs is None else np.asarray(self.probs, dtype=float) / sum(self.probs)
        trfs = random_state.choice(self.transforms, n, replace=False, p=probs)
        if self.optimize_stack:
            # The optimization fuses the transforms into the first one, so the chosen ones are copied.
            # exec_stream optimizes them, so this must happen only once.
            trfs = [copy.deepcopy(x) for x in trfs]
        return Stream.exec_stream(trfs, data, self.optimize_stack)

    def holds(self, data):
        """
        Whether the ``condition`` of the stream holds for the data, i.e. whether the stream
        applies to it. Always ``True`` for a stream without a condition.

        Parameters
        ----------
        data : DataContainer or dict
            Data to check.

        Returns
        -------
        out : bool
            Whether the stream applies to the data.

        """
        if self.condition is None:
            return True
        return condition_holds(self.condition, BaseTransform.wrap_data(data), "Stream")

    def filter_bboxes(self, bboxes_before, data):
        """
        Clips the bounding boxes to the image, and drops the ones, which exceed ``max_bbox_area_loss`` or
        ``max_bbox_outside``, together with their labels.

        Parameters
        ----------
        bboxes_before : list of BoundingBoxes
            Bounding boxes of the data container before the transforms, in the same order.
        data : DataContainer
            Data container after the transforms.

        Returns
        -------
        out : DataContainer
            Data container with the clipped and filtered bounding boxes.

        """
        return data.filter_bboxes(bboxes_before, self.max_bbox_area_loss, self.max_bbox_outside)

    def wrap_data(self, data):
        """
        Wraps the data into a ``DataContainer``, and copies it if the stream must not modify the input arrays.

        Parameters
        ----------
        data : DataContainer or dict or numpy.ndarray
            Data to be augmented

        Returns
        -------
        out : DataContainer
            Data to apply the transforms to

        """
        data = BaseTransform.wrap_data(data)
        if not self.in_place:
            data = data.copy()
        return data

    @staticmethod
    def exec_stream(transforms, data, optimize_stack, shuffle=False):
        """
        Static method, executes the list of transformations for a given data point.

        Parameters
        ----------
        transforms : list
            List of transformations to execute
        data : DataContainer or dict
            Data to be augmented. See ``solt.core.DataContainer.from_dict``
            to check how a conversion from dict is done.
        optimize_stack : bool
            Whether to execute augmentations stack optimization.
        shuffle : bool
            Whether to apply the transforms in a random order.

        Returns
        -------
        out : DataContainer
            Result
        """

        data = BaseTransform.wrap_data(data)
        if shuffle:
            # A shuffled list, the order of the stream itself is kept
            transforms = random.sample(transforms, len(transforms))
        # Performing the transforms using the optimized stack
        if optimize_stack:
            transforms = Stream.optimize_transforms_stack(transforms, data)
        for trf in transforms:
            if isinstance(trf, BaseTransform):
                if not optimize_stack:
                    data = trf(data, return_torch=False)
                else:
                    data = trf.apply(data)
            elif isinstance(trf, Stream):
                if type(trf).__call__ is Stream.__call__:
                    # Nested streams leave the final processing, e.g. of the bounding boxes, to the outermost stream
                    data = trf._apply(trf.wrap_data(data))
                else:
                    # A stream with its own __call__ must still run its logic
                    data = trf(data, return_torch=False)
            else:
                raise TypeError(
                    "Stream: transforms must contain BaseTransform or Stream objects, " f"got {type(trf).__name__}"
                )
        return data

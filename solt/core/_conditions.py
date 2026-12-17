"""
The conditions of a ``Stream``: on which data it applies. The public module is ``solt.conditions``.

A condition is an object of a subclass of ``Condition``: called with a ``DataContainer``, it says whether the stream
applies to it. The conditions have their own registry, separate from the one of the transforms, and are serialized as
the transforms are, ``{name: parameters}``.
"""

import inspect
import numbers

import numpy as np

from solt.utils import Serializable
from solt.utils._utils import _to_builtin

from ._data import DataContainer

__all__ = ["Condition", "LabelIn", "MaskHas", "AllOf", "AnyOf", "NoneOf", "as_condition"]


class Condition(Serializable):
    """
    Base class of the conditions of a ``Stream``.

    A subclass implements ``__call__(data)``, which gets the ``DataContainer`` as the stream gets it (e.g. after a
    crop before it) and returns a bool, and registers itself by defining its own ``serializable_name``. Its
    constructor takes the parameters and keeps each of them as an attribute of the same name, so that ``to_dict``
    finds them. A condition must not draw random numbers, and must not change the data.

    .. highlight:: python
    .. code-block:: python

        class KLAtLeast(Condition):
            serializable_name = "kl_at_least"

            def __init__(self, grade):
                super().__init__()
                self.grade = grade

            def __call__(self, data):
                return data.label("kl") >= self.grade

        solt.Stream([...], condition=KLAtLeast(2))
        solt.Stream([...], condition={"kl_at_least": {"grade": 2}})  # the same, e.g. from a config

    The names are unique among the conditions. A config can refer to a custom condition once the module, which
    defines it, is imported.
    """

    registry = {}
    serializable_name = None

    def __call__(self, data: DataContainer):
        raise NotImplementedError(f"{type(self).__name__}: a condition implements __call__(data)")

    def holds(self, data, name="Condition"):
        """
        Whether the condition holds for the data: calls the condition, and checks that it returned a bool.

        Parameters
        ----------
        data : DataContainer
            The data to check.
        name : str
            The name of the caller, for the error messages.

        Returns
        -------
        out : bool
            Whether the condition holds.
        """
        result = self(data)
        if not isinstance(result, (bool, np.bool_)):
            raise TypeError(f"{name}: the condition {type(self).__name__} must return a bool, got {result!r}")
        return bool(result)

    def __repr__(self):
        params = ", ".join(f"{k}={v!r}" for k, v in self.to_dict().items())
        return f"{type(self).__name__}({params})"


def as_condition(condition, name="condition"):
    """
    A condition from any of its forms.

    Parameters
    ----------
    condition : Condition or dict or str
        A ``Condition``; ``{name: parameters}``, the parameters a dict of the arguments, a list of conditions for
        ``all_of``, ``any_of`` and ``none_of``, or ``None`` for a condition without parameters; or the name of a
        condition without parameters.
    name : str
        The name of the caller, for the error messages.

    Returns
    -------
    out : Condition
        The condition.
    """
    if isinstance(condition, Condition):
        return condition
    if isinstance(condition, str):
        key, params = condition, None
    elif isinstance(condition, dict):
        if len(condition) != 1:
            raise ValueError(f"{name}: a condition is a dict with one key, its name, got {condition!r}")
        ((key, params),) = condition.items()
    elif isinstance(condition, (list, tuple)):
        raise TypeError(
            f"{name}: a list is not a condition, combine conditions with all_of, any_of or none_of, got {condition!r}"
        )
    else:
        raise TypeError(f"{name}: a condition must be a Condition, a dict or a str, got {condition!r}")
    if key not in Condition.registry:
        raise ValueError(
            f"{name}: {key!r} is not a registered condition, the registered ones are {sorted(Condition.registry)}"
        )
    cls = Condition.registry[key]
    if params is None:
        params = {}
    elif issubclass(cls, _Combination):
        if not isinstance(params, (list, tuple)):
            raise TypeError(f"{name}: {key} takes a list of conditions, got {params!r}")
        params = {"conditions": params}
    elif not isinstance(params, dict):
        raise TypeError(f"{name}: the parameters of the condition {key!r} must be a dict, got {params!r}")
    signature = inspect.signature(cls)
    accepted = signature.parameters
    if not any(p.kind == p.VAR_KEYWORD for p in accepted.values()):
        unknown = sorted(set(params) - set(accepted), key=str)
        if unknown:
            raise TypeError(
                f"{name}: the condition {key!r} got the unexpected parameters {unknown}, it takes {list(accepted)}"
            )
    try:
        signature.bind(**params)
    except TypeError as e:
        raise TypeError(f"{name}: the condition {key!r} got the parameters {params!r}: {e}") from None
    return cls(**params)


def _integer(name, key, value, minimum):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name}: {key} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name}: {key} must be at least {minimum}, got {value!r}")
    return int(value)


def _values(name, key, values):
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise TypeError(f"{name}: {key} must be a list, got {values!r}")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise TypeError(f"{name}: {key} must be a list, got an array of the shape {values.shape}")
    if len(values) == 0:
        raise ValueError(f"{name}: {key} must not be empty")
    return list(values)


def _scalar(name, value):
    """A value of a label: a string, a number or a bool, as a built-in type."""
    value = _to_builtin(value)
    if not isinstance(value, (str, numbers.Real)):
        raise TypeError(f"{name}: a label value is a string, a number or a bool, got {value!r}")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"{name}: a label value must be finite, got {value!r}")
    return value


class LabelIn(Condition):
    """
    The label of the name ``name`` is one of ``values``. The names come from the dict of the data
    (``{..., 'labels': {'view': 'lateral'}}``). The values are compared as they are, a string label by its text.

    Parameters
    ----------
    name : str
        The name of the label.
    values : list
        The values: strings, numbers or bools.

    Examples
    --------
    ``LabelIn("view", ["lateral"])``, in a config ``label_in: {name: view, values: [lateral]}``.
    """

    serializable_name = "label_in"

    def __init__(self, name, values):
        super().__init__()
        if not isinstance(name, str) or not name:
            raise TypeError(f"LabelIn: name must be the name of a label, a non-empty str, got {name!r}")
        self.name = name
        self.values = [_scalar("LabelIn", v) for v in _values("LabelIn", "values", values)]

    def __call__(self, data: DataContainer):
        label = data.label(self.name)
        if isinstance(label, np.ndarray):
            if label.ndim != 0:
                raise ValueError(
                    f"LabelIn: the label {self.name!r} must be a single value, got one of the shape {label.shape}"
                )
            label = label.item()
        elif isinstance(label, np.generic):
            label = label.item()
        if not isinstance(label, (str, numbers.Real)):
            raise TypeError(f"LabelIn: the label {self.name!r} must be a string, a number or a bool, got {label!r}")
        return label in self.values


class MaskHas(Condition):
    """
    The mask ``item`` has at least ``min_pixels`` pixels of any of the ``classes``.

    Parameters
    ----------
    item : int
        The position of the mask among all the items of the data container, like ``data_indices``: for ``'IMM'``
        the masks are 1 and 2.
    classes : list of int
        The classes.
    min_pixels : int
        How many pixels, 1 by default.

    Examples
    --------
    ``MaskHas(1, [2, 3], min_pixels=500)``, in a config ``mask_has: {item: 1, classes: [2, 3], min_pixels: 500}``.
    """

    serializable_name = "mask_has"

    def __init__(self, item, classes, min_pixels=1):
        super().__init__()
        self.item = _integer("MaskHas", "item", item, 0)
        self.classes = [
            _integer("MaskHas", "classes", c, np.iinfo(np.int64).min) for c in _values("MaskHas", "classes", classes)
        ]
        self.min_pixels = _integer("MaskHas", "min_pixels", min_pixels, 1)

    def __call__(self, data: DataContainer):
        if self.item >= len(data):
            raise ValueError(f"MaskHas: the item {self.item} is asked for, but the data container has {len(data)}")
        mask, item_type, _ = data[self.item]
        if item_type != "M":
            raise ValueError(f"MaskHas: the item {self.item} must be a mask, got the item type {item_type!r}")
        return int(np.isin(mask, self.classes).sum()) >= self.min_pixels


class _Combination(Condition):
    """Conditions combined. Serialized as the list of them: ``{"all_of": [...]}``."""

    def __init__(self, conditions):
        super().__init__()
        cls = type(self).__name__
        if not isinstance(conditions, (list, tuple)):
            raise TypeError(f"{cls}: conditions must be a list of conditions, got {conditions!r}")
        if len(conditions) == 0:
            raise ValueError(f"{cls}: conditions must have at least one condition")
        self.conditions = [as_condition(c, cls) for c in conditions]

    def to_dict(self):
        return [{c.serializable_name: c.to_dict()} for c in self.conditions]

    def _each(self, data):
        return (c.holds(data, type(self).__name__) for c in self.conditions)

    def __repr__(self):
        return f"{type(self).__name__}([{', '.join(repr(c) for c in self.conditions)}])"


class AllOf(_Combination):
    """
    All of the conditions hold. In a config ``all_of: [...]``.

    Parameters
    ----------
    conditions : list
        The conditions, in any of the forms of ``as_condition``.
    """

    serializable_name = "all_of"

    def __call__(self, data: DataContainer):
        return all(self._each(data))


class AnyOf(_Combination):
    """
    Any of the conditions holds. In a config ``any_of: [...]``.

    Parameters
    ----------
    conditions : list
        The conditions, in any of the forms of ``as_condition``.
    """

    serializable_name = "any_of"

    def __call__(self, data: DataContainer):
        return any(self._each(data))


class NoneOf(_Combination):
    """
    None of the conditions holds: ``NoneOf([c])`` is "not c". In a config ``none_of: [...]``.

    Parameters
    ----------
    conditions : list
        The conditions, in any of the forms of ``as_condition``.
    """

    serializable_name = "none_of"

    def __call__(self, data: DataContainer):
        return not any(self._each(data))

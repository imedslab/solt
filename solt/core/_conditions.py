"""
The condition of a ``Stream``: on which data it applies.

A condition is a dict, one of:

* ``{"label": name, "op": op, "value": v}``: the label of that name (``{'labels': {'view': 'pa'}}`` in the dict of the
  data) compares to ``v`` by ``op``: ``eq`` (equal), ``ne`` (not equal), ``in`` (one of the values of the list
  ``v``), or, for numbers only, ``gt``, ``ge``, ``lt`` and ``le`` (``label > v``, ``label >= v``, ...). The values are
  compared as they are, so a string label, e.g. ``"lateral"``, is compared by its text, not by its position in a list
  of classes.
* ``{"mask": i, "labels": [...], "min_pixels": n}``: the item ``i``, which must be a mask, has at least ``n`` pixels
  (1 by default) of any of the classes ``labels``. The position ``i`` counts all the items of the container, like
  ``data_indices``: for ``'IMM'`` the masks are 1 and 2.
* ``{"all": [...]}``: all of the conditions of the list hold.
* ``{"any": [...]}``: any of the conditions of the list holds.
* ``{"not": condition}``: the condition does not hold.

``all``, ``any`` and ``not`` nest. A condition is checked on the data as the stream gets it, e.g. after a crop.
"""

import numbers

import numpy as np

from solt.utils._utils import _to_builtin

from ._data import DataContainer

__all__ = ["LABEL_OPERATORS", "parse_condition", "condition_holds"]

#: The comparisons of a label condition. The ordered ones need numbers.
LABEL_OPERATORS = ("eq", "ne", "in", "gt", "ge", "lt", "le")
_ORDERED = ("gt", "ge", "lt", "le")
_COMPARE = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "in": lambda a, b: a in b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
}
_KINDS = ("label", "mask", "all", "any", "not")


def _integer(name, key, value, minimum):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name}: {key} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name}: {key} must be at least {minimum}, got {value!r}")
    return int(value)


def _is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _scalar(name, value):
    """A value to compare a label with: a string, a number or a bool, as a built-in type."""
    value = _to_builtin(value)
    if not isinstance(value, (str, numbers.Real)):
        raise TypeError(f"{name}: a label condition compares with a string, a number or a bool, got {value!r}")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"{name}: the value of a label condition must be finite, got {value!r}")
    return value


def _parse_mask(condition, name):
    unknown = set(condition) - {"mask", "labels", "min_pixels"}
    if unknown or "labels" not in condition:
        raise ValueError(
            f"{name}: a mask condition needs the keys mask and labels, and may have min_pixels, got {condition!r}"
        )
    labels = condition["labels"]
    if not isinstance(labels, (list, tuple, np.ndarray)):
        raise TypeError(f"{name}: labels must be a list of integers, got {labels!r}")
    if len(labels) == 0:
        raise ValueError(f"{name}: labels must not be empty, got {labels!r}")
    return {
        "mask": _integer(name, "mask", condition["mask"], 0),
        "labels": [_integer(name, "labels", v, np.iinfo(np.int64).min) for v in labels],
        "min_pixels": _integer(name, "min_pixels", condition.get("min_pixels", 1), 1),
    }


def _parse_label(condition, name):
    if set(condition) != {"label", "op", "value"}:
        raise ValueError(f"{name}: a label condition needs exactly the keys label, op and value, got {condition!r}")
    label = condition["label"]
    if not isinstance(label, str) or not label:
        raise TypeError(f"{name}: label must be the name of a label, a non-empty str, got {label!r}")
    op = condition["op"]
    if op not in LABEL_OPERATORS:
        raise ValueError(f"{name}: op must be one of {', '.join(LABEL_OPERATORS)}, got {op!r}")
    value = condition["value"]
    if op == "in":
        if not isinstance(value, (list, tuple, np.ndarray)) or isinstance(value, np.ndarray) and value.ndim != 1:
            raise TypeError(f"{name}: the value of the op in must be a list of values, got {value!r}")
        if len(value) == 0:
            raise ValueError(f"{name}: the value of the op in must not be empty, got {value!r}")
        value = [_scalar(name, v) for v in value]
    else:
        value = _scalar(name, value)
        if op in _ORDERED and not _is_number(value):
            raise TypeError(f"{name}: the op {op} compares numbers, got the value {value!r}")
    return {"label": label, "op": op, "value": value}


def parse_condition(condition, name):
    """
    Checks a condition and returns it as a new dict of built-in types, with the defaults filled in.

    Parameters
    ----------
    condition : dict
        A condition, see the module.
    name : str
        The name of the caller, for the error messages.

    Returns
    -------
    out : dict
        The condition.
    """
    if not isinstance(condition, dict):
        raise TypeError(f"{name}: a condition must be a dict, got {condition!r}")
    kinds = [k for k in _KINDS if k in condition]
    if len(kinds) != 1:
        raise ValueError(f"{name}: a condition needs exactly one of the keys {', '.join(_KINDS)}, got {condition!r}")
    kind = kinds[0]
    if kind == "label":
        return _parse_label(condition, name)
    if kind == "mask":
        return _parse_mask(condition, name)
    if len(condition) != 1:
        raise ValueError(f"{name}: a condition {kind!r} has no other keys, got {condition!r}")
    if kind == "not":
        return {"not": parse_condition(condition["not"], name)}
    parts = condition[kind]
    if not isinstance(parts, (list, tuple)):
        raise TypeError(f"{name}: {kind} must be a list of conditions, got {parts!r}")
    if len(parts) == 0:
        raise ValueError(f"{name}: {kind} must have at least one condition, got {parts!r}")
    return {kind: [parse_condition(c, name) for c in parts]}


def _mask(items, index, name):
    if index >= len(items):
        raise ValueError(
            f"{name}: a condition refers to the item {index}, but the data container has {len(items)} items"
        )
    item, item_type = items[index]
    if item_type != "M":
        raise ValueError(f"{name}: a condition needs the item {index} to be a mask, got the item type {item_type!r}")
    return item


def _label_value(label, key, name):
    if isinstance(label, np.ndarray):
        if label.ndim != 0:
            raise ValueError(
                f"{name}: a label condition compares a single value, got the label {key!r} of the shape {label.shape}"
            )
        label = label.item()
    elif isinstance(label, np.generic):
        label = label.item()
    if not isinstance(label, (str, numbers.Real)):
        raise TypeError(
            f"{name}: a label condition compares a string, a number or a bool, got the label {key!r} {label!r}"
        )
    return label


def _holds(condition, items, labels, name):
    if "all" in condition:
        return all(_holds(c, items, labels, name) for c in condition["all"])
    if "any" in condition:
        return any(_holds(c, items, labels, name) for c in condition["any"])
    if "not" in condition:
        return not _holds(condition["not"], items, labels, name)
    if "mask" in condition:
        mask = _mask(items, condition["mask"], name)
        return int(np.isin(mask, condition["labels"]).sum()) >= condition["min_pixels"]
    key = condition["label"]
    if key not in labels:
        raise KeyError(f"{name}: a condition needs the label {key!r}, but the named labels are {sorted(labels)}")
    label = _label_value(items[labels[key]][0], key, name)
    op = condition["op"]
    if op in _ORDERED and not _is_number(label):
        raise TypeError(f"{name}: the op {op} compares numbers, got the label {key!r} {label!r}")
    return bool(_COMPARE[op](label, condition["value"]))


def condition_holds(condition, data: DataContainer, name):
    """
    Whether a condition holds for the data.

    Parameters
    ----------
    condition : dict
        A condition from ``parse_condition``.
    data : DataContainer
        The data to check.
    name : str
        The name of the caller, for the error messages.

    Returns
    -------
    out : bool
        Whether the condition holds.
    """
    items = [(item, t) for item, t, _ in data]
    return _holds(condition, items, data.label_names, name)

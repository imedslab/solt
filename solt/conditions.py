"""
The conditions of a ``Stream``: on which data it applies.

``Stream([...], condition=...)`` applies its transforms only to the data, for which the condition holds, and passes
the rest on as it is. The standard conditions:

* ``LabelIn(name, values)``, ``label_in``: a named label is one of the values.
* ``MaskHas(item, classes, min_pixels=1)``, ``mask_has``: a mask has enough pixels of the classes.
* ``AllOf([...])``, ``AnyOf([...])``, ``NoneOf([...])``, ``all_of``, ``any_of``, ``none_of``: they combine and nest.

A custom condition subclasses ``Condition``, see there. In a config, a condition is written as a transform is,
``{name: parameters}``, e.g. ``{"none_of": [{"label_in": {"name": "view", "values": ["lateral"]}}]}``.
"""

from .core._conditions import AllOf, AnyOf, Condition, LabelIn, MaskHas, NoneOf, as_condition

__all__ = ["Condition", "LabelIn", "MaskHas", "AllOf", "AnyOf", "NoneOf", "as_condition"]

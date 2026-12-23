"""Component registries: registration rules and dispatch by kind."""

from typing import Literal

import pytest
from pydantic import BaseModel

from barnet.components import Component, Registry


class Shape(Component):
    pass


class Circle(Shape):
    kind: Literal["circle"] = "circle"
    radius: float


def _registry() -> Registry[Shape]:
    registry: Registry[Shape] = Registry(Shape)
    registry.register(Circle)
    return registry


def test_input_is_dispatched_to_the_class_its_kind_names():
    assert _registry().validate({"kind": "circle", "radius": 2.0}) == Circle(radius=2.0)


def test_input_without_a_kind_is_rejected_listing_the_known_kinds():
    with pytest.raises(
        ValueError, match=r"expected an object with a 'kind'; known kinds: \['circle'\]"
    ):
        _registry().validate({"radius": 2.0})


def test_class_outside_the_extension_point_cannot_register():
    class Stray(BaseModel):
        kind: Literal["stray"] = "stray"

    with pytest.raises(TypeError, match="Stray must subclass Shape"):
        _registry().register(Stray)  # type: ignore[type-var]  reason: asserting the runtime check


def test_class_without_a_kind_default_cannot_register():
    class Nameless(Shape):
        size: float

    with pytest.raises(TypeError, match="Nameless needs a 'kind' field with a string default"):
        _registry().register(Nameless)


def test_kind_cannot_be_registered_twice():
    class OtherCircle(Shape):
        kind: Literal["circle"] = "circle"

    with pytest.raises(ValueError, match="kind 'circle' is already registered by Circle"):
        _registry().register(OtherCircle)


def test_unregistered_instance_of_the_base_is_rejected():
    class Square(Shape):
        kind: Literal["square"] = "square"

    with pytest.raises(ValueError, match="Square is not registered"):
        _registry().validate(Square())


class Triangle(Shape):
    kind: Literal["triangle"] = "triangle"
    side: float


def test_classes_lists_each_registered_class_by_kind_sorted():
    registry = _registry()
    registry.register(Triangle)
    assert list(registry.classes().items()) == [("circle", Circle), ("triangle", Triangle)]

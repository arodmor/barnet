"""Configurable components: frozen config models registered by kind.

Each implementation of an extension point (``design/05 §3.1``), such as a topology, is a
frozen Pydantic model that carries a ``kind`` tag, its parameters and the method that
builds it. A :class:`Registry` per extension point maps kinds to models. Used as a field
annotation (``Annotated[Topology, topologies]``), the registry validates input by
dispatching on ``kind``, serializes the concrete model, and contributes a JSON Schema
that is the union of every registered kind. Adding an implementation means defining and
registering one class; nothing else changes.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema


class Component(BaseModel):
    """Base of every configurable component: immutable, and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Registry[C: Component]:
    """The registered implementations of one extension point, keyed by ``kind``.

    Parameters
    ----------
    base
        The extension point's base class; every registered class must subclass it.
    """

    def __init__(self, base: type[C]) -> None:
        self._base = base
        self._classes: dict[str, type[C]] = {}
        # Components whose JSON schema is being generated: a component nested in itself
        # (a network transform's base topology) gets brief descriptions, not full ones.
        self._describing: set[str] = set()

    def register[T: Component](self, cls: type[T]) -> type[T]:
        """Register ``cls`` under the default of its ``kind`` field (class decorator).

        Parameters
        ----------
        cls
            A subclass of the registry's base with a string default for ``kind``.

        Returns
        -------
        type
            ``cls`` itself, so the method works as a decorator.

        Raises
        ------
        TypeError
            If ``cls`` does not subclass the base or has no string default for ``kind``.
        ValueError
            If another class is already registered under the same kind.
        """
        candidate: type[Component] = cls
        if not issubclass(candidate, self._base):
            raise TypeError(f"{cls.__name__} must subclass {self._base.__name__}")
        field = cls.model_fields.get("kind")
        kind: object = field.default if field is not None else None
        if not isinstance(kind, str):
            raise TypeError(f"{cls.__name__} needs a 'kind' field with a string default")
        if kind in self._classes:
            raise ValueError(
                f"kind {kind!r} is already registered by {self._classes[kind].__name__}"
            )
        self._classes[kind] = candidate
        return cls

    def kinds(self) -> tuple[str, ...]:
        """Return the registered kinds, sorted.

        Returns
        -------
        tuple of str
            The registered kinds, sorted.
        """
        return tuple(sorted(self._classes))

    def classes(self) -> Mapping[str, type[C]]:
        """Return the registered classes by kind, sorted by kind.

        Returns
        -------
        Mapping of str to type
            Each registered class under its kind (read-only).
        """
        return MappingProxyType(dict(sorted(self._classes.items())))

    def validate(self, data: object) -> C:
        """Return ``data`` as the registered component its ``kind`` names.

        Parameters
        ----------
        data
            A mapping with a ``kind``, or an instance of a registered class.

        Returns
        -------
        Component
            The validated component of that kind.

        Raises
        ------
        ValueError
            If ``data`` has no ``kind``, names an unregistered one (the message lists the
            known kinds), or is an instance of an unregistered class.
        """
        if isinstance(data, self._base):
            if type(data) not in self._classes.values():
                raise ValueError(f"{type(data).__name__} is not registered")
            return data
        known = list(self.kinds())
        if not isinstance(data, dict) or "kind" not in data:
            raise ValueError(f"expected an object with a 'kind'; known kinds: {known}")
        kind: object = data["kind"]  # pyright: ignore[reportUnknownVariableType]  reason: arbitrary user input
        if not isinstance(kind, str) or kind not in self._classes:
            raise ValueError(f"unknown kind {kind!r}; known kinds: {known}")
        return self._classes[kind].model_validate(data)

    def _serialize(self, component: C, info: core_schema.SerializationInfo) -> dict[str, Any]:
        return component.model_dump(mode=info.mode)

    def __get_pydantic_core_schema__(
        self, source: object, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Validate by kind and serialize the concrete component (Pydantic hook)."""
        return core_schema.no_info_plain_validator_function(
            self.validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                self._serialize, info_arg=True, when_used="always"
            ),
        )

    def __get_pydantic_json_schema__(
        self, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Describe the field as one of the registered kinds (Pydantic hook)."""
        options: list[JsonSchemaValue] = []
        for kind, cls in self._classes.items():
            if self._describing:
                # Nested in a component of this registry (a transform's base topology):
                # each kind is described briefly; the enclosing schema has them in full.
                options.append(
                    {
                        "type": "object",
                        "title": cls.__name__,
                        "description": f"A {kind!r} component, as described at the top level.",
                        "properties": {"kind": {"const": kind}},
                        "required": ["kind"],
                    }
                )
                continue
            self._describing.add(kind)
            try:
                options.append(handler(cls.__pydantic_core_schema__))
            finally:
                self._describing.discard(kind)
        return {"oneOf": options, "discriminator": {"propertyName": "kind"}}

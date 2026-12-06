"""Lightweight component registry for swappable FinRoute prototypes."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, TypeVar

T = TypeVar("T")

_REGISTRY: dict[str, dict[str, type]] = defaultdict(dict)


def register(kind: str, name: str) -> Callable[[type[T]], type[T]]:
    """Register a plugin class under (kind, name), e.g. ('chunker', 'late_chunking')."""

    def decorator(cls: type[T]) -> type[T]:
        _REGISTRY[kind][name] = cls
        return cls

    return decorator


def get(kind: str, name: str) -> type:
    """Retrieve a registered plugin class."""
    if name not in _REGISTRY.get(kind, {}):
        available = sorted(_REGISTRY.get(kind, {}))
        raise KeyError(f"Unknown {kind} {name!r}. Available: {available}")
    return _REGISTRY[kind][name]


def list_registered(kind: str | None = None) -> dict[str, list[str]]:
    """List registered plugins, optionally filtered by kind."""
    if kind is not None:
        return {kind: sorted(_REGISTRY.get(kind, {}))}
    return {k: sorted(v) for k, v in sorted(_REGISTRY.items())}

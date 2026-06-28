from __future__ import annotations

from collections.abc import Callable
from typing import Any


Config = dict[str, Any]
Canonicalize = Callable[[Config], Any]
Legalize = Callable[[Config], Config]


def identity_legalize(config: Config) -> Config:
    return dict(config)


def default_canonical_key(config: Config) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(config.items()))

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple


Config = Dict[str, Any]
Canonicalize = Callable[[Config], Any]
Legalize = Callable[[Config], Config]


def identity_legalize(config: Config) -> Config:
    return dict(config)


def default_canonical_key(config: Config) -> Tuple[Tuple[str, Any], ...]:
    return tuple(sorted(config.items()))

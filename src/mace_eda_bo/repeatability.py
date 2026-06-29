from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class MetricNoiseStats:
    name: str
    count: int
    mean: float
    std: float
    min: float
    max: float
    recommended_abs_eps: float


def estimate_metric_noise(
    repeated_metrics: Iterable[Mapping[str, Any]],
    *,
    metric_names: Iterable[str] | None = None,
    multiplier: float = 3.0,
) -> list[MetricNoiseStats]:
    """Estimate metric repeatability from repeated evaluations of the same config."""

    if multiplier < 0:
        raise ValueError("multiplier must be non-negative")

    rows = [dict(row) for row in repeated_metrics]
    if not rows:
        raise ValueError("at least one repeated metric row is required")

    names = list(metric_names) if metric_names is not None else _numeric_metric_names(rows)
    stats: list[MetricNoiseStats] = []
    for name in names:
        values = np.asarray([float(row[name]) for row in rows], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"metric contains non-finite values: {name}")
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        stats.append(
            MetricNoiseStats(
                name=name,
                count=int(len(values)),
                mean=float(values.mean()),
                std=std,
                min=float(values.min()),
                max=float(values.max()),
                recommended_abs_eps=float(multiplier * std),
            )
        )
    return stats


def recommend_abs_epsilons(
    repeated_metrics: Iterable[Mapping[str, Any]],
    *,
    metric_names: Iterable[str] | None = None,
    multiplier: float = 3.0,
) -> dict[str, float]:
    """Return `{metric_name: recommended_abs_eps}` from repeated metric rows."""

    return {
        stat.name: stat.recommended_abs_eps
        for stat in estimate_metric_noise(repeated_metrics, metric_names=metric_names, multiplier=multiplier)
    }


def _numeric_metric_names(rows: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for name in rows[0]:
        try:
            values = [float(row[name]) for row in rows]
        except (KeyError, TypeError, ValueError):
            continue
        if all(np.isfinite(values)):
            names.append(name)
    return names

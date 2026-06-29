from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .objectives import Objective, dominates, objective_value


def pareto_count(records: Sequence[Any]) -> int:
    return len(records)


def coverage(
    candidate_records: Sequence[Any],
    reference_records: Sequence[Any],
    objectives: Sequence[Objective],
) -> float:
    """Fraction of reference records dominated by at least one candidate record."""

    if not reference_records:
        return 0.0
    dominated = 0
    for reference in reference_records:
        ref_metrics = _metrics(reference)
        if any(dominates(_metrics(candidate), ref_metrics, list(objectives)) for candidate in candidate_records):
            dominated += 1
    return dominated / len(reference_records)


def hypervolume_2d(
    records: Sequence[Any],
    objectives: Sequence[Objective],
    *,
    reference_point: Mapping[str, float],
) -> float:
    """Compute exact 2D dominated hypervolume for mixed min/max objectives."""

    if len(objectives) != 2:
        raise ValueError("hypervolume_2d requires exactly two objectives")
    points = [_to_max_point(_metrics(record), objectives, reference_point) for record in records]
    points = [(x, y) for x, y in points if x > 0.0 and y > 0.0]
    if not points:
        return 0.0

    front = _non_dominated_max(points)
    front.sort(key=lambda point: point[0])
    hv = 0.0
    prev_x = 0.0
    for x, y in front:
        width = max(0.0, x - prev_x)
        hv += width * y
        prev_x = max(prev_x, x)
    return hv


def _metrics(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        if "metrics" in record and isinstance(record["metrics"], Mapping):
            return record["metrics"]
        return record
    return record.metrics


def _to_max_point(
    metrics: Mapping[str, Any],
    objectives: Sequence[Objective],
    reference_point: Mapping[str, float],
) -> tuple[float, float]:
    converted = []
    for objective in objectives:
        value = objective_value(metrics, objective)
        reference = float(reference_point[objective.name])
        if objective.direction == "max":
            converted.append(value - reference)
        else:
            converted.append(reference - value)
    return float(converted[0]), float(converted[1])


def _non_dominated_max(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    front: list[tuple[float, float]] = []
    for i, point in enumerate(points):
        x, y = point
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            ox, oy = other
            if ox >= x and oy >= y and (ox > x or oy > y):
                dominated = True
                break
        if not dominated:
            front.append(point)
    return front

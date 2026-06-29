from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from .canonical import Config


@dataclass(frozen=True)
class Objective:
    name: str
    direction: str

    def __post_init__(self) -> None:
        if self.direction not in {"min", "max"}:
            raise ValueError("objective direction must be 'min' or 'max'")


@dataclass(frozen=True)
class MultiObjectiveRecord:
    config: Config
    metrics: dict[str, Any]
    artifacts_dir: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def objective_value(metrics: Mapping[str, Any], objective: Objective) -> float:
    try:
        value = float(metrics[objective.name])
    except KeyError as exc:
        raise KeyError(f"missing objective metric: {objective.name}") from exc
    if not math.isfinite(value):
        raise ValueError(f"objective metric is not finite: {objective.name}")
    return value


def dominates(
    candidate: Mapping[str, Any],
    other: Mapping[str, Any],
    objectives: list[Objective] | tuple[Objective, ...],
) -> bool:
    """Return True when candidate Pareto-dominates other."""

    if not objectives:
        raise ValueError("at least one objective is required")

    strictly_better = False
    for objective in objectives:
        cand_value = objective_value(candidate, objective)
        other_value = objective_value(other, objective)
        if objective.direction == "max":
            if cand_value < other_value:
                return False
            if cand_value > other_value:
                strictly_better = True
        else:
            if cand_value > other_value:
                return False
            if cand_value < other_value:
                strictly_better = True
    return strictly_better


def pareto_front(
    records: list[MultiObjectiveRecord] | tuple[MultiObjectiveRecord, ...],
    objectives: list[Objective] | tuple[Objective, ...],
    *,
    abs_eps: Mapping[str, float] | None = None,
    rel_eps: Mapping[str, float] | None = None,
) -> list[MultiObjectiveRecord]:
    """Return non-dominated records, preserving input order."""

    front: list[MultiObjectiveRecord] = []
    for i, record in enumerate(records):
        dominated = False
        for j, other in enumerate(records):
            if i == j:
                continue
            if dominates(other.metrics, record.metrics, objectives):
                dominated = True
                break
        if not dominated:
            front.append(record)
    if abs_eps or rel_eps:
        return prune_pareto_front(front, objectives, abs_eps=abs_eps, rel_eps=rel_eps)
    return front


def prune_pareto_front(
    records: list[MultiObjectiveRecord] | tuple[MultiObjectiveRecord, ...],
    objectives: list[Objective] | tuple[Objective, ...],
    *,
    abs_eps: Mapping[str, float] | None = None,
    rel_eps: Mapping[str, float] | None = None,
) -> list[MultiObjectiveRecord]:
    """Remove near-duplicate Pareto points using metric tolerances.

    A later record is dropped when it is epsilon-equivalent to an already kept
    record. This intentionally preserves input order so callers can choose their
    own priority, for example best score first or earliest discovery first.
    """

    abs_eps = dict(abs_eps or {})
    rel_eps = dict(rel_eps or {})
    _validate_eps(abs_eps, rel_eps)

    kept: list[MultiObjectiveRecord] = []
    for record in records:
        if any(_epsilon_equivalent(record.metrics, other.metrics, objectives, abs_eps, rel_eps) for other in kept):
            continue
        kept.append(record)
    return kept


class MultiObjectiveArchive:
    """Store EDA metrics and expose the current Pareto front."""

    def __init__(self, objectives: list[Objective] | tuple[Objective, ...]):
        if not objectives:
            raise ValueError("at least one objective is required")
        self.objectives = list(objectives)
        self.records: list[MultiObjectiveRecord] = []

    def add(
        self,
        config: Config,
        metrics: Mapping[str, Any],
        *,
        artifacts_dir: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MultiObjectiveRecord:
        for objective in self.objectives:
            objective_value(metrics, objective)
        record = MultiObjectiveRecord(
            config=dict(config),
            metrics=dict(metrics),
            artifacts_dir=artifacts_dir,
            metadata=dict(metadata or {}),
        )
        self.records.append(record)
        return record

    def pareto_front(
        self,
        *,
        abs_eps: Mapping[str, float] | None = None,
        rel_eps: Mapping[str, float] | None = None,
    ) -> list[MultiObjectiveRecord]:
        return pareto_front(self.records, self.objectives, abs_eps=abs_eps, rel_eps=rel_eps)


def _epsilon_equivalent(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    objectives: list[Objective] | tuple[Objective, ...],
    abs_eps: Mapping[str, float],
    rel_eps: Mapping[str, float],
) -> bool:
    for objective in objectives:
        a_value = objective_value(a, objective)
        b_value = objective_value(b, objective)
        tolerance = _metric_tolerance(objective.name, a_value, b_value, abs_eps, rel_eps)
        if abs(a_value - b_value) > tolerance:
            return False
    return True


def _metric_tolerance(
    name: str,
    a_value: float,
    b_value: float,
    abs_eps: Mapping[str, float],
    rel_eps: Mapping[str, float],
) -> float:
    tolerance = float(abs_eps.get(name, 0.0))
    if name in rel_eps:
        tolerance = max(tolerance, float(rel_eps[name]) * max(abs(a_value), abs(b_value), 1.0))
    return tolerance


def _validate_eps(abs_eps: Mapping[str, float], rel_eps: Mapping[str, float]) -> None:
    for name, value in {**abs_eps, **rel_eps}.items():
        if float(value) < 0:
            raise ValueError(f"epsilon must be non-negative for metric {name!r}")

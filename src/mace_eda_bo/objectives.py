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
    return front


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

    def pareto_front(self) -> list[MultiObjectiveRecord]:
        return pareto_front(self.records, self.objectives)

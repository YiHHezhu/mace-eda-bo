from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.stats import qmc

from .canonical import Canonicalize, Config, Legalize
from .objectives import MultiObjectiveArchive, Objective, objective_value
from .optimizer import MACEBO
from .space import DesignSpace
from .surrogate import Surrogate


class ParEGOOptimizer:
    """Multi-objective wrapper that reuses single-objective MACEBO.

    ParEGO samples objective weights and scalarizes each observed metric vector
    into a temporary scalar target. Over many evaluations, different weights
    encourage the inner optimizer to explore different Pareto-front regions.
    """

    def __init__(
        self,
        space: DesignSpace,
        objectives: list[Objective] | tuple[Objective, ...],
        *,
        rho: float = 0.05,
        weight_sampler: str = "random",
        seed: int | None = None,
        init_samples: int | None = None,
        candidate_pool_size: int = 2048,
        local_fraction: float = 0.5,
        initial_sampler: str = "random",
        legalize: Legalize | None = None,
        canonicalize: Canonicalize | None = None,
        surrogate: str | Surrogate | None = None,
        surrogate_kwargs: dict[str, Any] | None = None,
        kappa: float = 2.0,
    ):
        if not objectives:
            raise ValueError("at least one objective is required")
        if rho < 0:
            raise ValueError("rho must be non-negative")
        if weight_sampler not in {"random", "sobol"}:
            raise ValueError("weight_sampler must be 'random' or 'sobol'")
        self.objectives = list(objectives)
        self.rho = float(rho)
        self.weight_sampler = weight_sampler
        self.rng = np.random.default_rng(seed)
        self._sobol = qmc.Sobol(d=len(self.objectives), scramble=True, seed=seed)
        self._last_weights: list[float] | None = None
        self.archive = MultiObjectiveArchive(self.objectives)
        self.inner = MACEBO(
            space,
            init_samples=init_samples,
            candidate_pool_size=candidate_pool_size,
            local_fraction=local_fraction,
            initial_sampler=initial_sampler,
            maximize=False,
            seed=seed,
            legalize=legalize,
            canonicalize=canonicalize,
            surrogate=surrogate,
            surrogate_kwargs=surrogate_kwargs,
            kappa=kappa,
        )

    @property
    def trace(self):
        return self.inner.trace

    @property
    def observations(self):
        return self.inner.observations

    @property
    def best_y(self) -> float | None:
        return self.inner.best_y

    @property
    def best_config(self) -> Config | None:
        return self.inner.best_config

    def ask(self) -> Config:
        return self.inner.ask()

    def tell_metrics(
        self,
        config: Config,
        metrics: Mapping[str, Any],
        *,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        self.archive.add(config, metrics, artifacts_dir=artifacts_dir)
        scalar = self.scalarize(metrics)
        trace_metrics = dict(metrics)
        trace_metrics["parego_scalar"] = scalar
        if self._last_weights is not None:
            trace_metrics["parego_weights"] = dict(zip([obj.name for obj in self.objectives], self._last_weights))
        self.inner.tell_result(
            config,
            scalar,
            metrics=trace_metrics,
            artifacts_dir=artifacts_dir,
            runtime_sec=runtime_sec,
        )

    def tell_result(
        self,
        config: Config,
        y: float,
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        if metrics is None:
            raise ValueError("ParEGOOptimizer.tell_result requires raw multi-objective metrics")
        self.tell_metrics(config, metrics, artifacts_dir=artifacts_dir, runtime_sec=runtime_sec)

    def tell_failed(
        self,
        config: Config,
        reason: str = "",
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        self.inner.tell_failed(
            config,
            reason=reason,
            metrics=metrics,
            artifacts_dir=artifacts_dir,
            runtime_sec=runtime_sec,
        )

    def pareto_front(self):
        return self.archive.pareto_front()

    def save_trace(self, path):
        self.inner.save_trace(path)

    def scalarize(self, metrics: Mapping[str, Any]) -> float:
        values = self._normalized_minimize_values(metrics)
        weights = self._next_weights()
        weighted = weights * values
        return float(np.max(weighted) + self.rho * np.sum(weighted))

    def _next_weights(self) -> np.ndarray:
        if self.weight_sampler == "sobol":
            raw = self._sobol.random(1)[0]
            weights = raw + 1e-12
            weights = weights / weights.sum()
        else:
            weights = self.rng.dirichlet(np.ones(len(self.objectives)))
        self._last_weights = [float(value) for value in weights]
        return weights

    def _normalized_minimize_values(self, metrics: Mapping[str, Any]) -> np.ndarray:
        values = np.asarray([_to_minimize_value(metrics, objective) for objective in self.objectives], dtype=float)
        history = np.asarray(
            [
                [_to_minimize_value(record.metrics, objective) for objective in self.objectives]
                for record in self.archive.records
            ],
            dtype=float,
        )
        mins = history.min(axis=0)
        maxs = history.max(axis=0)
        spans = maxs - mins
        return np.divide(values - mins, spans, out=np.zeros_like(values), where=spans > 0.0)


def _to_minimize_value(metrics: Mapping[str, Any], objective: Objective) -> float:
    value = objective_value(metrics, objective)
    return -value if objective.direction == "max" else value

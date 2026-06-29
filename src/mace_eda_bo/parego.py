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
        normalization: str = "online",
        objective_bounds: Mapping[str, tuple[float, float] | list[float]] | None = None,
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
        if normalization not in {"online", "fixed"}:
            raise ValueError("normalization must be 'online' or 'fixed'")
        self.objectives = list(objectives)
        self.rho = float(rho)
        self.weight_sampler = weight_sampler
        self.normalization = normalization
        self.objective_bounds = _validate_objective_bounds(self.objectives, objective_bounds, normalization)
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
        if self.normalization == "fixed":
            mins, maxs = self._fixed_minimize_bounds()
            spans = maxs - mins
            return np.divide(values - mins, spans, out=np.zeros_like(values), where=spans > 0.0)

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

    def _fixed_minimize_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        mins = []
        maxs = []
        for objective in self.objectives:
            assert self.objective_bounds is not None
            raw_min, raw_max = self.objective_bounds[objective.name]
            if objective.direction == "max":
                mins.append(-raw_max)
                maxs.append(-raw_min)
            else:
                mins.append(raw_min)
                maxs.append(raw_max)
        return np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)


def _to_minimize_value(metrics: Mapping[str, Any], objective: Objective) -> float:
    value = objective_value(metrics, objective)
    return -value if objective.direction == "max" else value


def _validate_objective_bounds(
    objectives: list[Objective],
    bounds: Mapping[str, tuple[float, float] | list[float]] | None,
    normalization: str,
) -> dict[str, tuple[float, float]] | None:
    if normalization == "online":
        return None if bounds is None else {name: _validate_bound_pair(name, pair) for name, pair in bounds.items()}
    if bounds is None:
        raise ValueError("fixed normalization requires objective_bounds")
    validated = {name: _validate_bound_pair(name, pair) for name, pair in bounds.items()}
    missing = [objective.name for objective in objectives if objective.name not in validated]
    if missing:
        raise ValueError(f"fixed normalization missing bounds for: {', '.join(missing)}")
    return validated


def _validate_bound_pair(name: str, pair: tuple[float, float] | list[float]) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError(f"objective_bounds[{name!r}] must contain [min, max]")
    lower = float(pair[0])
    upper = float(pair[1])
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError(f"objective_bounds[{name!r}] must be finite")
    if upper <= lower:
        raise ValueError(f"objective_bounds[{name!r}] max must be greater than min")
    return lower, upper

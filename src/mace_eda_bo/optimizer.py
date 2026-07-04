from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, List

import numpy as np
from scipy.stats import qmc

from .acquisition import mace, pareto_front
from .canonical import Canonicalize, Config, Legalize, default_canonical_key, identity_legalize
from .space import DesignSpace
from .surrogate import Surrogate, make_surrogate

Perturb = Callable[[Config, np.random.Generator, float], Config]
GlobalSampler = Callable[[np.random.Generator, int], List[Config]]


@dataclass
class Observation:
    config: Config
    y: float
    key: Any


@dataclass
class TraceRecord:
    step: int
    status: str
    config: Config
    key: Any
    y: float | None = None
    best_y: float | None = None
    reason: str = ""
    timestamp: float = 0.0
    metrics: dict[str, Any] | None = None
    artifacts_dir: str = ""
    runtime_sec: float | str = ""


class MACEBO:
    """Cold-start ask/tell BO with MACE acquisition over a generated candidate pool."""

    def __init__(
        self,
        space: DesignSpace,
        *,
        init_samples: int | None = None,
        candidate_pool_size: int = 2048,
        local_fraction: float = 0.5,
        initial_sampler: str = "random",
        maximize: bool = False,
        seed: int | None = None,
        legalize: Legalize | None = None,
        canonicalize: Canonicalize | None = None,
        surrogate: str | Surrogate | None = None,
        surrogate_kwargs: dict[str, Any] | None = None,
        kappa: float = 2.0,
        perturb: Perturb | None = None,
        global_sampler: GlobalSampler | None = None,
    ):
        self.space = space
        self.init_samples = init_samples if init_samples is not None else max(5, 2 * space.dim)
        self.candidate_pool_size = candidate_pool_size
        self.local_fraction = local_fraction
        if initial_sampler not in {"random", "sobol"}:
            raise ValueError("initial_sampler must be 'random' or 'sobol'")
        self.initial_sampler = initial_sampler
        self.maximize = maximize
        self.rng = np.random.default_rng(seed)
        self._sobol = qmc.Sobol(d=space.dim, scramble=True, seed=seed)
        self.legalize = legalize or identity_legalize
        self.canonicalize = canonicalize or default_canonical_key
        if surrogate is None:
            surrogate = "extra_trees"
        surrogate_kwargs = dict(surrogate_kwargs or {})
        if isinstance(surrogate, str) and "random_state" not in surrogate_kwargs:
            surrogate_kwargs["random_state"] = seed
        self.surrogate = make_surrogate(surrogate, **surrogate_kwargs)
        self.kappa = kappa
        self.perturb = perturb
        self.global_sampler = global_sampler
        self.observations: list[Observation] = []
        self.trace: list[TraceRecord] = []
        self._seen: set[Any] = set()

    @property
    def best_observation(self) -> Observation | None:
        if not self.observations:
            return None
        return max(self.observations, key=lambda obs: obs.y) if self.maximize else min(self.observations, key=lambda obs: obs.y)

    @property
    def best_config(self) -> Config | None:
        best = self.best_observation
        return None if best is None else dict(best.config)

    @property
    def best_y(self) -> float | None:
        best = self.best_observation
        return None if best is None else best.y

    @classmethod
    def from_trace(cls, path: str | Path, space: DesignSpace, **kwargs: Any) -> "MACEBO":
        opt = cls(space, **kwargs)
        opt.load_trace(path)
        return opt

    def ask(self) -> Config:
        if len(self.observations) < self.init_samples:
            return self._random_unseen()

        x_train = self.space.encode([obs.config for obs in self.observations])
        y_train = np.asarray([self._to_minimize(obs.y) for obs in self.observations], dtype=float)
        self.surrogate.fit(x_train, y_train)

        pool = self._candidate_pool()
        x_pool = self.space.encode(pool)
        mu, var = self.surrogate.predict(x_pool)
        values = mace(mu, var, float(np.min(y_train)), kappa=self.kappa)
        front = np.flatnonzero(pareto_front(values))
        if len(front) == 0:
            front = np.arange(len(pool))

        # Prefer Pareto candidates with strong rank-sum performance, with a small random tie-break.
        ranks = np.argsort(np.argsort(values[front], axis=0), axis=0).sum(axis=1)
        noise = self.rng.random(len(front)) * 1e-6
        chosen = front[int(np.argmin(ranks + noise))]
        return dict(pool[chosen])

    def tell(self, config: Config, y: float) -> None:
        cfg = self._prepare(config)
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        if not np.isfinite(y):
            self.tell_failed(cfg, "non_finite_y")
            return
        self._seen.add(key)
        self.observations.append(Observation(cfg, float(y), key))
        self._append_trace("ok", cfg, key, y=float(y), best_y=self.best_y)

    def tell_result(
        self,
        config: Config,
        y: float,
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        cfg = self._prepare(config)
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        if not np.isfinite(y):
            self.tell_failed(cfg, "non_finite_y", metrics=metrics, artifacts_dir=artifacts_dir, runtime_sec=runtime_sec)
            return
        self._seen.add(key)
        self.observations.append(Observation(cfg, float(y), key))
        self._append_trace(
            "ok",
            cfg,
            key,
            y=float(y),
            best_y=self.best_y,
            metrics=metrics,
            artifacts_dir=artifacts_dir,
            runtime_sec=runtime_sec,
        )

    def tell_failed(
        self,
        config: Config,
        reason: str = "",
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        cfg = self._prepare(config)
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        self._seen.add(key)
        self._append_trace(
            "failed",
            cfg,
            key,
            reason=reason,
            best_y=self.best_y,
            metrics=metrics,
            artifacts_dir=artifacts_dir,
            runtime_sec=runtime_sec,
        )

    def save_trace(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "step",
                    "timestamp",
                    "status",
                    "y",
                    "best_y",
                    "reason",
                    "runtime_sec",
                    "artifacts_dir",
                    "metrics_json",
                    "config_json",
                    "key_json",
                ],
            )
            writer.writeheader()
            for rec in self.trace:
                writer.writerow(
                    {
                        "step": rec.step,
                        "timestamp": rec.timestamp,
                        "status": rec.status,
                        "y": "" if rec.y is None else rec.y,
                        "best_y": "" if rec.best_y is None else rec.best_y,
                        "reason": rec.reason,
                        "runtime_sec": rec.runtime_sec,
                        "artifacts_dir": rec.artifacts_dir,
                        "metrics_json": _json_dumps(rec.metrics or {}),
                        "config_json": _json_dumps(rec.config),
                        "key_json": _json_dumps(rec.key),
                    }
                )

    def load_trace(self, path: str | Path) -> None:
        with Path(path).open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cfg = self._prepare(json.loads(row["config_json"]))
                key = self.canonicalize(cfg)
                status = row["status"]
                if key in self._seen:
                    continue
                if status == "ok":
                    y = float(row["y"])
                    if not np.isfinite(y):
                        continue
                    self._seen.add(key)
                    self.observations.append(Observation(cfg, y, key))
                    best_y = self.best_y
                elif status == "failed":
                    self._seen.add(key)
                    y = None
                    best_y = self.best_y
                else:
                    continue
                self.trace.append(
                    TraceRecord(
                        step=len(self.trace) + 1,
                        status=status,
                        config=cfg,
                        key=key,
                        y=y,
                        best_y=best_y,
                        reason=row.get("reason", ""),
                        timestamp=float(row["timestamp"] or 0.0),
                        metrics=json.loads(row.get("metrics_json") or "{}"),
                        artifacts_dir=row.get("artifacts_dir", ""),
                        runtime_sec=row.get("runtime_sec", ""),
                    )
                )

    def _prepare(self, config: Config) -> Config:
        return self.legalize(dict(config))

    def _to_minimize(self, y: float) -> float:
        return -float(y) if self.maximize else float(y)

    def _random_unseen(self) -> Config:
        for _ in range(1000):
            cfg = self._prepare(self._sample_global(1)[0])
            if self.canonicalize(cfg) not in self._seen:
                return cfg
        return self._prepare(self._sample_global(1)[0])

    def _sample_global(self, n: int) -> list[Config]:
        if self.global_sampler is not None:
            return self.global_sampler(self.rng, n)
        if self.initial_sampler == "sobol":
            unit = self._sobol.random(n)
            return self.space.decode_array(self.space.unit_to_array(unit))
        return self.space.sample(self.rng, n)

    def _candidate_pool(self) -> list[Config]:
        n_local = int(round(self.candidate_pool_size * self.local_fraction))
        n_global = self.candidate_pool_size - n_local
        candidates: list[Config] = []

        candidates.extend(self._prepare(cfg) for cfg in self._sample_global(n_global))

        anchors = sorted(
            self.observations,
            key=lambda obs: self._to_minimize(obs.y),
        )[: max(1, min(8, len(self.observations)))]
        for i in range(n_local):
            anchor = anchors[i % len(anchors)].config
            strength = 0.1 + 0.4 * self.rng.random()
            candidates.append(self._prepare(self._perturb(anchor, strength)))

        unique: list[Config] = []
        keys: set[Any] = set()
        for cfg in candidates:
            key = self.canonicalize(cfg)
            if key in self._seen or key in keys:
                continue
            keys.add(key)
            unique.append(cfg)
        if not unique:
            unique.append(self._random_unseen())
        return unique

    def _perturb(self, anchor: Config, strength: float) -> Config:
        if self.perturb is not None:
            return self.perturb(dict(anchor), self.rng, strength)
        return self.space.mutate(anchor, self.rng, strength=strength)

    def _append_trace(
        self,
        status: str,
        config: Config,
        key: Any,
        *,
        y: float | None = None,
        best_y: float | None = None,
        reason: str = "",
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        self.trace.append(
            TraceRecord(
                step=len(self.trace) + 1,
                status=status,
                config=dict(config),
                key=key,
                y=y,
                best_y=best_y,
                reason=reason,
                timestamp=time.time(),
                metrics=dict(metrics or {}),
                artifacts_dir="" if artifacts_dir is None else artifacts_dir,
                runtime_sec="" if runtime_sec is None else runtime_sec,
            )
        )


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)

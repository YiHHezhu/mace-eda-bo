from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import numpy as np

from .canonical import Canonicalize, Config, Legalize, default_canonical_key, identity_legalize
from .optimizer import MACEBO
from .space import DesignSpace


Objective = Callable[[Config], float]
OptimizerFactory = Callable[[int], Any]


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    seed: int
    best_y: float | None
    best_config: Config | None
    evaluations: int
    failures: int
    trace_path: Path


class RandomSearch:
    """Small ask/tell-compatible random-search baseline."""

    def __init__(
        self,
        space: DesignSpace,
        *,
        maximize: bool = False,
        seed: int | None = None,
        legalize: Legalize | None = None,
        canonicalize: Canonicalize | None = None,
    ):
        self.space = space
        self.maximize = maximize
        self.rng = np.random.default_rng(seed)
        self.legalize = legalize or identity_legalize
        self.canonicalize = canonicalize or default_canonical_key
        self.observations: list[tuple[Config, float]] = []
        self.trace: list[dict[str, Any]] = []
        self._seen: set[Any] = set()

    @property
    def best_y(self) -> float | None:
        if not self.observations:
            return None
        vals = [y for _, y in self.observations]
        return max(vals) if self.maximize else min(vals)

    @property
    def best_config(self) -> Config | None:
        if not self.observations:
            return None
        key = (lambda item: item[1])
        cfg, _ = max(self.observations, key=key) if self.maximize else min(self.observations, key=key)
        return dict(cfg)

    def ask(self) -> Config:
        for _ in range(1000):
            cfg = self.legalize(self.space.sample(self.rng, 1)[0])
            if self.canonicalize(cfg) not in self._seen:
                return cfg
        return self.legalize(self.space.sample(self.rng, 1)[0])

    def tell(self, config: Config, y: float) -> None:
        cfg = self.legalize(dict(config))
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        if not np.isfinite(y):
            self.tell_failed(cfg, "non_finite_y")
            return
        self._seen.add(key)
        self.observations.append((cfg, float(y)))
        self.trace.append(
            {
                "step": len(self.trace) + 1,
                "timestamp": time.time(),
                "status": "ok",
                "y": float(y),
                "best_y": self.best_y,
                "reason": "",
                "config_json": _json_dumps(cfg),
                "key_json": _json_dumps(key),
            }
        )

    def tell_failed(self, config: Config, reason: str = "") -> None:
        cfg = self.legalize(dict(config))
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        self._seen.add(key)
        self.trace.append(
            {
                "step": len(self.trace) + 1,
                "timestamp": time.time(),
                "status": "failed",
                "y": "",
                "best_y": "" if self.best_y is None else self.best_y,
                "reason": reason,
                "config_json": _json_dumps(cfg),
                "key_json": _json_dumps(key),
            }
        )

    def save_trace(self, path: str | Path) -> None:
        _write_rows(Path(path), self.trace, ["step", "timestamp", "status", "y", "best_y", "reason", "config_json", "key_json"])


def make_macebo_factory(space: DesignSpace, **kwargs: Any) -> OptimizerFactory:
    return lambda seed: MACEBO(space, seed=seed, **kwargs)


def make_random_factory(space: DesignSpace, **kwargs: Any) -> OptimizerFactory:
    return lambda seed: RandomSearch(space, seed=seed, **kwargs)


def run_benchmark(
    factories: dict[str, OptimizerFactory],
    objective: Objective,
    *,
    budget: int,
    seeds: Iterable[int],
    output_dir: str | Path,
    continue_on_error: bool = True,
) -> list[BenchmarkResult]:
    """Run ask/tell optimizers and write trace, summary, and convergence CSVs."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    convergence: list[dict[str, Any]] = []
    results: list[BenchmarkResult] = []

    for name, factory in factories.items():
        for seed in seeds:
            opt = factory(int(seed))
            failures = 0
            for step in range(1, budget + 1):
                cfg = opt.ask()
                try:
                    y = float(objective(cfg))
                    opt.tell(cfg, y)
                except Exception as exc:
                    failures += 1
                    if hasattr(opt, "tell_failed"):
                        opt.tell_failed(cfg, reason=type(exc).__name__ if continue_on_error else str(exc))
                    if not continue_on_error:
                        raise
                convergence.append(
                    {
                        "optimizer": name,
                        "seed": seed,
                        "step": step,
                        "best_y": "" if opt.best_y is None else opt.best_y,
                    }
                )

            trace_path = out_dir / f"{name}_seed{seed}_trace.csv"
            opt.save_trace(trace_path)
            result = BenchmarkResult(
                name=name,
                seed=int(seed),
                best_y=opt.best_y,
                best_config=opt.best_config,
                evaluations=len(getattr(opt, "observations", [])),
                failures=failures,
                trace_path=trace_path,
            )
            results.append(result)
            summary.append(
                {
                    "optimizer": name,
                    "seed": seed,
                    "best_y": "" if result.best_y is None else result.best_y,
                    "evaluations": result.evaluations,
                    "failures": result.failures,
                    "best_config_json": _json_dumps(result.best_config),
                    "trace_path": str(trace_path),
                }
            )

    _write_rows(out_dir / "summary.csv", summary, ["optimizer", "seed", "best_y", "evaluations", "failures", "best_config_json", "trace_path"])
    _write_rows(out_dir / "convergence.csv", convergence, ["optimizer", "seed", "step", "best_y"])
    _write_mean_convergence(out_dir / "convergence_mean.csv", convergence)
    return results


def _write_mean_convergence(path: Path, convergence: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in convergence:
        if row["best_y"] == "":
            continue
        grouped.setdefault((row["optimizer"], int(row["step"])), []).append(float(row["best_y"]))

    rows = []
    for (name, step), vals in sorted(grouped.items()):
        arr = np.asarray(vals, dtype=float)
        rows.append(
            {
                "optimizer": name,
                "step": step,
                "best_y_mean": float(arr.mean()),
                "best_y_std": float(arr.std(ddof=0)),
                "runs": len(vals),
            }
        )
    _write_rows(path, rows, ["optimizer", "step", "best_y_mean", "best_y_std", "runs"])


def _write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)

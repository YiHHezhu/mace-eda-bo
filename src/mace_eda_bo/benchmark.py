from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Union

import numpy as np

from .canonical import Canonicalize, Config, Legalize, default_canonical_key, identity_legalize
from .evaluator import EvaluationResult, as_evaluator
from .objectives import MultiObjectiveArchive, Objective
from .optimizer import MACEBO
from .parego import ParEGOOptimizer
from .space import DesignSpace


ObjectiveFn = Callable[[Config], Union[float, EvaluationResult]]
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
        self.tell_result(config, y)

    def tell_result(
        self,
        config: Config,
        y: float,
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | None = None,
        runtime_sec: float | None = None,
    ) -> None:
        cfg = self.legalize(dict(config))
        key = self.canonicalize(cfg)
        if key in self._seen:
            return
        if not np.isfinite(y):
            self.tell_failed(cfg, "non_finite_y", metrics=metrics, artifacts_dir=artifacts_dir, runtime_sec=runtime_sec)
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
                "runtime_sec": "" if runtime_sec is None else runtime_sec,
                "artifacts_dir": "" if artifacts_dir is None else artifacts_dir,
                "metrics_json": _json_dumps(metrics or {}),
                "config_json": _json_dumps(cfg),
                "key_json": _json_dumps(key),
            }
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
                "runtime_sec": "" if runtime_sec is None else runtime_sec,
                "artifacts_dir": "" if artifacts_dir is None else artifacts_dir,
                "metrics_json": _json_dumps(metrics or {}),
                "config_json": _json_dumps(cfg),
                "key_json": _json_dumps(key),
            }
        )

    def save_trace(self, path: str | Path) -> None:
        _write_rows(
            Path(path),
            self.trace,
            [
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


def make_macebo_factory(space: DesignSpace, **kwargs: Any) -> OptimizerFactory:
    return lambda seed: MACEBO(space, seed=seed, **kwargs)


def make_random_factory(space: DesignSpace, **kwargs: Any) -> OptimizerFactory:
    return lambda seed: RandomSearch(space, seed=seed, **kwargs)


def make_parego_factory(space: DesignSpace, objectives: Iterable[Objective], **kwargs: Any) -> OptimizerFactory:
    objective_defs = list(objectives)
    return lambda seed: ParEGOOptimizer(space, objective_defs, seed=seed, **kwargs)


def run_benchmark(
    factories: dict[str, OptimizerFactory],
    objective: ObjectiveFn,
    *,
    budget: int,
    seeds: Iterable[int],
    output_dir: str | Path,
    continue_on_error: bool = True,
    multi_objectives: Iterable[Objective] | None = None,
    pareto_abs_eps: dict[str, float] | None = None,
    pareto_rel_eps: dict[str, float] | None = None,
) -> list[BenchmarkResult]:
    """Run ask/tell optimizers and write trace, summary, and convergence CSVs."""

    evaluator = as_evaluator(objective)
    objective_defs = list(multi_objectives or [])
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    convergence: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    results: list[BenchmarkResult] = []

    for name, factory in factories.items():
        for seed in seeds:
            opt = factory(int(seed))
            archive = MultiObjectiveArchive(objective_defs) if objective_defs else None
            failures = 0
            for step in range(1, budget + 1):
                cfg = opt.ask()
                try:
                    eval_result = evaluator.evaluate(cfg)
                    if eval_result.ok_status and eval_result.score is not None:
                        if archive is not None:
                            archive.add(
                                cfg,
                                eval_result.metrics,
                                artifacts_dir=eval_result.artifacts_dir,
                                metadata={"optimizer": name, "seed": int(seed), "step": step, "score": eval_result.score},
                            )
                        _tell_result(opt, cfg, eval_result)
                    else:
                        failures += 1
                        _tell_failed(opt, cfg, eval_result)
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
            if archive is not None:
                for rank, record in enumerate(archive.pareto_front(abs_eps=pareto_abs_eps, rel_eps=pareto_rel_eps), start=1):
                    pareto_rows.append(
                        {
                            "optimizer": name,
                            "seed": seed,
                            "rank": rank,
                            "step": record.metadata.get("step", ""),
                            "score": record.metadata.get("score", ""),
                            "artifacts_dir": record.artifacts_dir or "",
                            "config_json": _json_dumps(record.config),
                            "metrics_json": _json_dumps(record.metrics),
                        }
                    )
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
    if objective_defs:
        _write_rows(
            out_dir / "pareto_front.csv",
            pareto_rows,
            ["optimizer", "seed", "rank", "step", "score", "artifacts_dir", "config_json", "metrics_json"],
        )
    _write_mean_convergence(out_dir / "convergence_mean.csv", convergence)
    return results


def _tell_result(opt: Any, cfg: Config, result: EvaluationResult) -> None:
    if hasattr(opt, "tell_result"):
        opt.tell_result(
            cfg,
            float(result.score),
            metrics=result.metrics,
            artifacts_dir=result.artifacts_dir,
            runtime_sec=result.runtime_sec,
        )
    else:
        opt.tell(cfg, float(result.score))


def _tell_failed(opt: Any, cfg: Config, result: EvaluationResult) -> None:
    if hasattr(opt, "tell_failed"):
        opt.tell_failed(
            cfg,
            reason=result.error_message or result.status,
            metrics=result.metrics,
            artifacts_dir=result.artifacts_dir,
            runtime_sec=result.runtime_sec,
        )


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

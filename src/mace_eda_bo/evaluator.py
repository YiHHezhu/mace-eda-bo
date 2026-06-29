from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Protocol

from .canonical import Config


@dataclass(frozen=True)
class EvaluationResult:
    status: str
    score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts_dir: str | None = None
    runtime_sec: float | None = None
    error_message: str = ""

    @classmethod
    def ok(
        cls,
        score: float,
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | Path | None = None,
        runtime_sec: float | None = None,
    ) -> "EvaluationResult":
        return cls(
            status="ok",
            score=float(score),
            metrics=dict(metrics or {}),
            artifacts_dir=None if artifacts_dir is None else str(artifacts_dir),
            runtime_sec=runtime_sec,
        )

    @classmethod
    def failed(
        cls,
        reason: str,
        *,
        metrics: dict[str, Any] | None = None,
        artifacts_dir: str | Path | None = None,
        runtime_sec: float | None = None,
    ) -> "EvaluationResult":
        return cls(
            status="failed",
            score=None,
            metrics=dict(metrics or {}),
            artifacts_dir=None if artifacts_dir is None else str(artifacts_dir),
            runtime_sec=runtime_sec,
            error_message=reason,
        )

    @property
    def ok_status(self) -> bool:
        return self.status == "ok"


class Evaluator(Protocol):
    def evaluate(self, config: Config) -> EvaluationResult:
        ...


class FunctionEvaluator:
    """Wrap a callable objective as an evaluator."""

    def __init__(self, fn: Callable[[Config], float | EvaluationResult]):
        self.fn = fn

    def evaluate(self, config: Config) -> EvaluationResult:
        started = time.perf_counter()
        result = self.fn(config)
        runtime = time.perf_counter() - started
        if isinstance(result, EvaluationResult):
            if result.runtime_sec is not None:
                return result
            return EvaluationResult(
                status=result.status,
                score=result.score,
                metrics=result.metrics,
                artifacts_dir=result.artifacts_dir,
                runtime_sec=runtime,
                error_message=result.error_message,
            )
        return EvaluationResult.ok(float(result), runtime_sec=runtime)


def as_evaluator(obj: Callable[[Config], float | EvaluationResult] | Evaluator) -> Evaluator:
    if hasattr(obj, "evaluate"):
        return obj  # type: ignore[return-value]
    return FunctionEvaluator(obj)  # type: ignore[arg-type]

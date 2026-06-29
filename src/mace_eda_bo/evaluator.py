from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any, Callable, Protocol, Sequence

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


class ShellEvaluator:
    """Run an external command for each design and parse a metrics JSON file.

    The command should usually be passed as a list, for example:

    ```python
    ShellEvaluator([
        "python", "flow.py",
        "--config", "{config_json}",
        "--out", "{run_dir}",
    ])
    ```

    Supported template fields are `{config_json}` and `{run_dir}`.
    """

    def __init__(
        self,
        command_template: str | Sequence[str],
        *,
        root_dir: str | Path,
        metrics_file: str = "metrics.json",
        score_key: str = "score",
        timeout_sec: float | None = None,
    ):
        self.command_template = command_template
        self.root_dir = Path(root_dir)
        self.metrics_file = metrics_file
        self.score_key = score_key
        self.timeout_sec = timeout_sec
        self._counter = 0

    def evaluate(self, config: Config) -> EvaluationResult:
        self._counter += 1
        run_dir = self.root_dir / f"run_{self._counter:06d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

        command = self._format_command(config_path, run_dir)
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                cwd=run_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            runtime = time.perf_counter() - started
            (run_dir / "stdout.txt").write_text(exc.stdout or "", encoding="utf-8")
            (run_dir / "stderr.txt").write_text(exc.stderr or "", encoding="utf-8")
            return EvaluationResult.failed("timeout", artifacts_dir=run_dir, runtime_sec=runtime)

        runtime = time.perf_counter() - started
        (run_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (run_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

        if proc.returncode != 0:
            return EvaluationResult.failed(
                f"returncode_{proc.returncode}",
                artifacts_dir=run_dir,
                runtime_sec=runtime,
            )

        metrics_path = run_dir / self.metrics_file
        if not metrics_path.exists():
            return EvaluationResult.failed("missing_metrics", artifacts_dir=run_dir, runtime_sec=runtime)

        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            score = float(metrics[self.score_key])
        except Exception as exc:
            return EvaluationResult.failed(
                f"invalid_metrics:{type(exc).__name__}",
                artifacts_dir=run_dir,
                runtime_sec=runtime,
            )

        return EvaluationResult.ok(score, metrics=metrics, artifacts_dir=run_dir, runtime_sec=runtime)

    def _format_command(self, config_path: Path, run_dir: Path) -> list[str]:
        values = {
            "config_json": str(config_path),
            "run_dir": str(run_dir),
        }
        if isinstance(self.command_template, str):
            parts = shlex.split(self.command_template)
        else:
            parts = list(self.command_template)
        return [part.format(**values) for part in parts]

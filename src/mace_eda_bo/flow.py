from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import json
import shlex
import shutil
import string
import subprocess
import time
from typing import Any

from .canonical import Config
from .evaluator import EvaluationResult


class EDAFlowEvaluator:
    """Evaluate a design by rendering flow files and running an external command.

    This is a thin adapter for Yosys/OpenROAD-style flows. Each evaluation gets
    an isolated run directory containing:

    - `config.json`
    - rendered template files such as `flow.tcl` or `synth.ys`
    - copied static input files, if requested
    - `stdout.txt`, `stderr.txt`, and the tool-produced metrics file

    Templates use Python `string.Template` syntax, for example
    `${clock_period_ns}` or `${run_dir}`.
    """

    def __init__(
        self,
        command_template: str | Sequence[str],
        *,
        root_dir: str | Path,
        template_files: Mapping[str, str | Path] | None = None,
        template_texts: Mapping[str, str] | None = None,
        copy_files: Mapping[str, str | Path] | None = None,
        metrics_file: str = "metrics.json",
        score_key: str = "score",
        timeout_sec: float | None = None,
        extra_context: Mapping[str, Any] | None = None,
    ):
        self.command_template = command_template
        self.root_dir = Path(root_dir)
        self.template_files = dict(template_files or {})
        self.template_texts = dict(template_texts or {})
        self.copy_files = dict(copy_files or {})
        self.metrics_file = metrics_file
        self.score_key = score_key
        self.timeout_sec = timeout_sec
        self.extra_context = dict(extra_context or {})
        self._counter = 0

    def evaluate(self, config: Config) -> EvaluationResult:
        self._counter += 1
        run_dir = self.root_dir / f"run_{self._counter:06d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        config_path = run_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        context = self._context(config, config_path, run_dir)

        try:
            self._prepare_run_dir(run_dir, context)
            command = self._format_command(context)
        except Exception as exc:
            return EvaluationResult.failed(
                f"prepare_failed:{type(exc).__name__}",
                artifacts_dir=run_dir,
                runtime_sec=0.0,
            )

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

    def _context(self, config: Config, config_path: Path, run_dir: Path) -> dict[str, Any]:
        context = dict(self.extra_context)
        context.update(config)
        context.update(
            {
                "config_json": str(config_path),
                "run_dir": str(run_dir),
                "metrics_json": str(run_dir / self.metrics_file),
            }
        )
        return context

    def _prepare_run_dir(self, run_dir: Path, context: Mapping[str, Any]) -> None:
        for relative_dst, src in self.copy_files.items():
            dst = _safe_child(run_dir, relative_dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(src), dst)

        for relative_dst, template_path in self.template_files.items():
            template = Path(template_path).read_text(encoding="utf-8")
            self._write_template(run_dir, relative_dst, template, context)

        for relative_dst, template in self.template_texts.items():
            self._write_template(run_dir, relative_dst, template, context)

    def _write_template(self, run_dir: Path, relative_dst: str, template: str, context: Mapping[str, Any]) -> None:
        dst = _safe_child(run_dir, relative_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        rendered = string.Template(template).substitute({key: str(value) for key, value in context.items()})
        dst.write_text(rendered, encoding="utf-8")

    def _format_command(self, context: Mapping[str, Any]) -> list[str]:
        values = {key: str(value) for key, value in context.items()}
        if isinstance(self.command_template, str):
            parts = shlex.split(self.command_template)
        else:
            parts = list(self.command_template)
        return [string.Template(part).substitute(values) for part in parts]


def _safe_child(root: Path, relative_path: str) -> Path:
    dst = root / relative_path
    resolved_root = root.resolve()
    resolved_dst = dst.resolve()
    if resolved_root != resolved_dst and resolved_root not in resolved_dst.parents:
        raise ValueError(f"path escapes run directory: {relative_path}")
    return dst

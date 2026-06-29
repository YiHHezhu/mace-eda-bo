"""Run MACEBO against a shell-backed mock EDA flow.

Run:
    python examples/shell_evaluator_demo.py
"""

from __future__ import annotations

from pathlib import Path
import sys

from mace_eda_bo import DesignSpace, MACEBO, ShellEvaluator


def main() -> None:
    here = Path(__file__).resolve().parent
    flow_script = here / "mock_shell_flow.py"

    space = DesignSpace(
        [
            {"name": "clock_period_ns", "type": "num", "lb": 1.5, "ub": 3.0},
            {"name": "core_utilization", "type": "num", "lb": 0.45, "ub": 0.85},
            {"name": "pipeline_stages", "type": "int", "lb": 0, "ub": 5},
            {"name": "buffering", "type": "cat", "categories": ["low", "medium", "high"]},
            {"name": "placer", "type": "cat", "categories": ["fast", "balanced", "timing"]},
        ]
    )

    evaluator = ShellEvaluator(
        [sys.executable, str(flow_script), "--config", "{config_json}", "--out", "{run_dir}"],
        root_dir=here / "output" / "shell_evaluator_runs",
        score_key="score",
        timeout_sec=30,
    )

    opt = MACEBO(
        space,
        init_samples=8,
        candidate_pool_size=256,
        initial_sampler="sobol",
        maximize=True,
        seed=12,
    )

    for step in range(1, 31):
        config = opt.ask()
        result = evaluator.evaluate(config)
        if result.ok_status:
            opt.tell_result(
                config,
                result.score,
                metrics=result.metrics,
                artifacts_dir=result.artifacts_dir,
                runtime_sec=result.runtime_sec,
            )
        else:
            opt.tell_failed(
                config,
                reason=result.error_message,
                metrics=result.metrics,
                artifacts_dir=result.artifacts_dir,
                runtime_sec=result.runtime_sec,
            )

        if step % 5 == 0:
            print(f"step={step:02d} best={opt.best_y:.3f} ok_runs={len(opt.observations)}")

    trace_path = here / "output" / "shell_evaluator_trace.csv"
    opt.save_trace(trace_path)

    print("\nBest config:")
    print(opt.best_config)
    print(f"best_score={opt.best_y:.3f}")
    print(f"trace={trace_path}")
    if opt.trace:
        print(f"last_artifacts={opt.trace[-1].artifacts_dir}")


if __name__ == "__main__":
    main()

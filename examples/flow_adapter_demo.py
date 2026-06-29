"""Run MACEBO through the EDAFlowEvaluator adapter.

This example renders a per-run `flow.tcl` file before calling the mock flow.
In a real setup, the command would call Yosys or OpenROAD with that rendered
script.

Run:
    python examples/flow_adapter_demo.py
"""

from __future__ import annotations

from pathlib import Path
import sys

from mace_eda_bo import DesignSpace, EDAFlowEvaluator, MACEBO


FLOW_TCL_TEMPLATE = """\
# Mock OpenROAD/Yosys-style flow script.
set clock_period_ns ${clock_period_ns}
set core_utilization ${core_utilization}
set pipeline_stages ${pipeline_stages}
set buffering ${buffering}
set placer ${placer}
set metrics_json ${metrics_json}
"""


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

    evaluator = EDAFlowEvaluator(
        [sys.executable, str(flow_script), "--config", "${config_json}", "--out", "${run_dir}"],
        root_dir=here / "output" / "flow_adapter_runs",
        template_texts={"flow.tcl": FLOW_TCL_TEMPLATE},
        score_key="score",
        timeout_sec=30,
    )

    opt = MACEBO(
        space,
        init_samples=8,
        candidate_pool_size=256,
        initial_sampler="sobol",
        maximize=True,
        seed=21,
    )

    for step in range(1, 21):
        config = opt.ask()
        result = evaluator.evaluate(config)
        if result.ok_status:
            opt.tell_result(config, result.score, metrics=result.metrics, artifacts_dir=result.artifacts_dir)
        else:
            opt.tell_failed(config, reason=result.error_message, artifacts_dir=result.artifacts_dir)

        if step % 5 == 0:
            print(f"step={step:02d} best={opt.best_y:.3f} ok_runs={len(opt.observations)}")

    trace_path = here / "output" / "flow_adapter_trace.csv"
    opt.save_trace(trace_path)

    print("\nBest config:")
    print(opt.best_config)
    print(f"best_score={opt.best_y:.3f}")
    print(f"trace={trace_path}")
    print(f"example_flow_tcl={evaluator.root_dir / 'run_000001' / 'flow.tcl'}")


if __name__ == "__main__":
    main()

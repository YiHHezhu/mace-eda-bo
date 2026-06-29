"""Mock external EDA flow used by the ShellEvaluator demo.

This script imitates the contract of a real command-line EDA flow:

1. Read a design/configuration JSON.
2. Run the flow in an output directory.
3. Write a metrics JSON with a scalar score.

Run:
    python examples/mock_shell_flow.py --config path/to/config.json --out path/to/run_dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(config: dict) -> dict:
    """Return deterministic toy EDA metrics.

    Higher score is better. The formulas are synthetic, but they have the
    same shape as many flow objectives: timing improves with a looser clock,
    area/power increase with utilization and buffering, and invalid corners can
    fail timing.
    """

    clock_period = float(config["clock_period_ns"])
    utilization = float(config["core_utilization"])
    pipeline_stages = int(config["pipeline_stages"])
    buffering = str(config["buffering"])
    placer = str(config["placer"])

    buffer_factor = {"low": 0.92, "medium": 1.0, "high": 1.16}[buffering]
    placer_bonus = {"fast": -0.06, "balanced": 0.0, "timing": 0.08}[placer]

    area_um2 = 82000.0 * (0.9 + utilization) * buffer_factor + 2600.0 * pipeline_stages
    power_mw = 34.0 + 45.0 * utilization * buffer_factor + 2.8 * pipeline_stages
    timing_slack_ns = (
        clock_period
        - 1.55
        - 0.55 * utilization
        + 0.07 * pipeline_stages
        + placer_bonus
        + (0.04 if buffering == "high" else 0.0)
    )
    frequency_mhz = 1000.0 / clock_period

    if timing_slack_ns < -0.25:
        raise RuntimeError(f"timing violation: slack={timing_slack_ns:.3f} ns")

    score = frequency_mhz + 180.0 * timing_slack_ns - 0.0012 * area_um2 - 1.7 * power_mw
    return {
        "score": score,
        "frequency_mhz": frequency_mhz,
        "area_um2": area_um2,
        "power_mw": power_mw,
        "timing_slack_ns": timing_slack_ns,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = evaluate(config)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "report_timing.rpt").write_text(
        f"WNS {metrics['timing_slack_ns']:.4f}\nFREQ_MHZ {metrics['frequency_mhz']:.2f}\n",
        encoding="utf-8",
    )
    (out_dir / "report_power.rpt").write_text(f"POWER_MW {metrics['power_mw']:.4f}\n", encoding="utf-8")

    print(f"score={metrics['score']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

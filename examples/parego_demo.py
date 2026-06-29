"""Run a small ParEGO multi-objective optimization demo.

Run:
    python examples/parego_demo.py
"""

from __future__ import annotations

from mace_eda_bo import DesignSpace, Objective, ParEGOOptimizer


def evaluate(config):
    x = float(config["x"])
    mode = str(config["mode"])
    boost = 0.1 if mode == "fast" else -0.05
    frequency = 700.0 + 120.0 * x + 40.0 * boost
    area = 90000.0 + 28000.0 * x + (9000.0 if mode == "fast" else -4000.0)
    power = 50.0 + 30.0 * x + (8.0 if mode == "fast" else -5.0)
    slack = 0.08 - 0.05 * x + (0.02 if mode == "safe" else -0.01)
    return {
        "frequency_mhz": frequency,
        "timing_slack_ns": slack,
        "area_um2": area,
        "power_mw": power,
    }


def main() -> None:
    space = DesignSpace(
        [
            {"name": "x", "type": "num", "lb": 0.0, "ub": 1.0},
            {"name": "mode", "type": "cat", "categories": ["fast", "safe"]},
        ]
    )
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("timing_slack_ns", "max"),
        Objective("area_um2", "min"),
        Objective("power_mw", "min"),
    ]
    opt = ParEGOOptimizer(space, objectives, init_samples=6, candidate_pool_size=128, seed=5)

    for _ in range(30):
        config = opt.ask()
        metrics = evaluate(config)
        opt.tell_metrics(config, metrics)

    print("Pareto front:")
    for record in opt.pareto_front():
        print(record.config, record.metrics)


if __name__ == "__main__":
    main()

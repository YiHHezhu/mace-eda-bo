"""Track a Pareto front from raw EDA metrics.

Run:
    python examples/multi_objective_archive.py
"""

from __future__ import annotations

from mace_eda_bo import MultiObjectiveArchive, Objective


def main() -> None:
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("timing_slack_ns", "max"),
        Objective("area_um2", "min"),
        Objective("power_mw", "min"),
    ]
    archive = MultiObjectiveArchive(objectives)

    archive.add(
        {"design": "fast_large"},
        {"frequency_mhz": 820.0, "timing_slack_ns": 0.02, "area_um2": 130000.0, "power_mw": 92.0},
    )
    archive.add(
        {"design": "balanced"},
        {"frequency_mhz": 700.0, "timing_slack_ns": 0.08, "area_um2": 90000.0, "power_mw": 61.0},
    )
    archive.add(
        {"design": "small_low_power"},
        {"frequency_mhz": 610.0, "timing_slack_ns": 0.05, "area_um2": 62000.0, "power_mw": 38.0},
    )
    archive.add(
        {"design": "dominated"},
        {"frequency_mhz": 650.0, "timing_slack_ns": 0.01, "area_um2": 95000.0, "power_mw": 70.0},
    )

    print("Pareto front:")
    for record in archive.pareto_front():
        print(record.config["design"], record.metrics)


if __name__ == "__main__":
    main()

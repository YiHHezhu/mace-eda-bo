"""Estimate metric noise and recommended Pareto epsilon values.

Run:
    python examples/repeatability_check.py
"""

from __future__ import annotations

import numpy as np

from mace_eda_bo import estimate_metric_noise, recommend_abs_epsilons


def main() -> None:
    rng = np.random.default_rng(3)
    repeated_metrics = []
    for _ in range(8):
        repeated_metrics.append(
            {
                "frequency_mhz": 802.0 + rng.normal(0.0, 1.4),
                "timing_slack_ns": 0.035 + rng.normal(0.0, 0.001),
                "area_um2": 100120.0 + rng.normal(0.0, 85.0),
                "power_mw": 61.2 + rng.normal(0.0, 0.2),
            }
        )

    stats = estimate_metric_noise(repeated_metrics, multiplier=3.0)
    print("metric,count,mean,std,min,max,recommended_abs_eps")
    for stat in stats:
        print(
            f"{stat.name},{stat.count},{stat.mean:.6g},{stat.std:.6g},"
            f"{stat.min:.6g},{stat.max:.6g},{stat.recommended_abs_eps:.6g}"
        )

    print("\nRecommended pareto_abs_eps:")
    print(recommend_abs_epsilons(repeated_metrics, multiplier=3.0))


if __name__ == "__main__":
    main()

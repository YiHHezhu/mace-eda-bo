"""Analyze a multi-objective benchmark Pareto front.

Run after:
    mace-eda-bo benchmark --config configs/parego_chiplet_like.json

Then:
    python examples/analyze_pareto.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from mace_eda_bo import Objective, coverage, hypervolume_2d


DEFAULT_INPUT = Path("examples/output/parego_chiplet_like/pareto_front.csv")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Path to pareto_front.csv")
    parser.add_argument("--output-dir", default=None, help="Directory for analysis outputs")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_pareto_rows(input_path)
    summary = _summarize(rows)
    summary_path = output_dir / "pareto_summary.csv"
    _write_summary(summary_path, summary)

    print(f"read={input_path}")
    print(f"rows={len(rows)}")
    print(f"summary={summary_path}")

    if _try_plot(rows, output_dir):
        print(f"plots={output_dir}")
    else:
        print("plots=skipped (matplotlib is not installed)")

    return 0


def _read_pareto_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            metrics = json.loads(row["metrics_json"])
            config = json.loads(row["config_json"])
            rows.append(
                {
                    "optimizer": row["optimizer"],
                    "seed": int(row["seed"]),
                    "rank": int(row["rank"]),
                    "step": int(row["step"]) if row["step"] else None,
                    "score": float(row["score"]) if row["score"] else None,
                    "config": config,
                    "metrics": metrics,
                }
            )
    return rows


def _summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["optimizer"], row["seed"]), []).append(row)

    ppa_objectives = [
        Objective("throughput", "max"),
        Objective("area_mm2", "min"),
        Objective("power_w", "min"),
        Objective("latency_ns", "min"),
    ]
    throughput_area = [Objective("throughput", "max"), Objective("area_mm2", "min")]
    latency_power = [Objective("latency_ns", "min"), Objective("power_w", "min")]
    reference = _reference_point(rows)
    summary: list[dict] = []
    for (optimizer, seed), group in sorted(grouped.items()):
        summary.append(
            {
                "optimizer": optimizer,
                "seed": seed,
                "pareto_points": len(group),
                "coverage_vs_all": coverage(group, rows, ppa_objectives),
                "hv_throughput_area": hypervolume_2d(group, throughput_area, reference_point=reference),
                "hv_latency_power": hypervolume_2d(group, latency_power, reference_point=reference),
                "max_throughput": _metric_max(group, "throughput"),
                "min_area_mm2": _metric_min(group, "area_mm2"),
                "min_power_w": _metric_min(group, "power_w"),
                "min_latency_ns": _metric_min(group, "latency_ns"),
                "mean_step": _mean_present([row["step"] for row in group]),
            }
        )
    return summary


def _write_summary(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "optimizer",
        "seed",
        "pareto_points",
        "coverage_vs_all",
        "hv_throughput_area",
        "hv_latency_power",
        "max_throughput",
        "min_area_mm2",
        "min_power_w",
        "min_latency_ns",
        "mean_step",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _try_plot(rows: list[dict], output_dir: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    _scatter(
        plt,
        rows,
        x_key="area_mm2",
        y_key="throughput",
        xlabel="Area (mm2)",
        ylabel="Throughput",
        title="Pareto Front: Throughput vs Area",
        path=output_dir / "pareto_scatter_throughput_area.png",
    )
    _scatter(
        plt,
        rows,
        x_key="power_w",
        y_key="latency_ns",
        xlabel="Power (W)",
        ylabel="Latency (ns)",
        title="Pareto Front: Latency vs Power",
        path=output_dir / "pareto_scatter_power_latency.png",
    )
    return True


def _scatter(plt, rows: list[dict], *, x_key: str, y_key: str, xlabel: str, ylabel: str, title: str, path: Path) -> None:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        metrics = row["metrics"]
        if x_key in metrics and y_key in metrics:
            groups.setdefault(row["optimizer"], []).append(row)

    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=140)
    for optimizer, group in sorted(groups.items()):
        xs = [row["metrics"][x_key] for row in group]
        ys = [row["metrics"][y_key] for row in group]
        ax.scatter(xs, ys, label=optimizer, alpha=0.78, s=28)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _metric_max(rows: list[dict], name: str) -> float | str:
    values = [row["metrics"][name] for row in rows if name in row["metrics"]]
    return "" if not values else max(values)


def _metric_min(rows: list[dict], name: str) -> float | str:
    values = [row["metrics"][name] for row in rows if name in row["metrics"]]
    return "" if not values else min(values)


def _mean_present(values: list[int | None]) -> float | str:
    present = [value for value in values if value is not None]
    return "" if not present else mean(present)


def _reference_point(rows: list[dict]) -> dict[str, float]:
    return {
        "throughput": min(row["metrics"]["throughput"] for row in rows) - 1.0,
        "area_mm2": max(row["metrics"]["area_mm2"] for row in rows) + 1.0,
        "power_w": max(row["metrics"]["power_w"] for row in rows) + 1.0,
        "latency_ns": max(row["metrics"]["latency_ns"] for row in rows) + 1.0,
    }


if __name__ == "__main__":
    raise SystemExit(main())

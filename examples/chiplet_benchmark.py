"""Run a small chiplet-like benchmark.

Run:
    python examples/chiplet_benchmark.py

Outputs are written under examples/output/chiplet_benchmark/.
"""

from __future__ import annotations

from pathlib import Path

from mace_eda_bo import DesignSpace, make_macebo_factory, make_random_factory, run_benchmark
from chiplet_like import canonical_key, evaluate_throughput, refine_action


def main() -> None:
    space = DesignSpace(
        [
            {"name": "arch", "type": "cat", "categories": ["monolithic", "organic", "2.5d"]},
            {"name": "chiplets", "type": "int", "lb": 1, "ub": 16},
            {"name": "mem_bw", "type": "int", "lb": 1, "ub": 128},
            {"name": "noc_width", "type": "int", "lb": 1, "ub": 64},
            {"name": "interposer", "type": "bool"},
        ]
    )

    factories = {
        "random": make_random_factory(
            space,
            maximize=True,
            legalize=refine_action,
            canonicalize=canonical_key,
        ),
        "macebo_sobol": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_action,
            canonicalize=canonical_key,
            surrogate="extra_trees",
        ),
        "macebo_rf": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_action,
            canonicalize=canonical_key,
            surrogate="random_forest",
        ),
        "macebo_tpe": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_action,
            canonicalize=canonical_key,
            surrogate="tpe",
        ),
    }

    out_dir = Path("examples") / "output" / "chiplet_benchmark"
    results = run_benchmark(
        factories,
        evaluate_throughput,
        budget=40,
        seeds=[0, 1, 2],
        output_dir=out_dir,
    )

    for result in results:
        print(f"{result.name:12s} seed={result.seed} best={result.best_y:.3f} evals={result.evaluations}")
    print(f"\nWrote CSV outputs to {out_dir}")


if __name__ == "__main__":
    main()

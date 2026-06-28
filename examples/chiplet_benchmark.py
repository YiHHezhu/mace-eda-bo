"""Run a small chiplet-like benchmark.

Run:
    python examples/chiplet_benchmark.py

Outputs are written under examples/output/chiplet_benchmark/.
"""

from __future__ import annotations

from pathlib import Path

from mace_eda_bo import make_macebo_factory, make_random_factory, run_benchmark
from mace_eda_bo import chiplet_like_key, chiplet_like_space, evaluate_chiplet_like, refine_chiplet_like


def main() -> None:
    space = chiplet_like_space()

    factories = {
        "random": make_random_factory(
            space,
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
        ),
        "macebo_sobol": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
            surrogate="extra_trees",
        ),
        "macebo_rf": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
            surrogate="random_forest",
        ),
        "macebo_tpe": make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
            surrogate="tpe",
        ),
    }

    out_dir = Path("examples") / "output" / "chiplet_benchmark"
    results = run_benchmark(
        factories,
        evaluate_chiplet_like,
        budget=40,
        seeds=[0, 1, 2],
        output_dir=out_dir,
    )

    for result in results:
        print(f"{result.name:12s} seed={result.seed} best={result.best_y:.3f} evals={result.evaluations}")
    print(f"\nWrote CSV outputs to {out_dir}")


if __name__ == "__main__":
    main()

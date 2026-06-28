"""Chiplet-like example for MACE-EDA BO.

This example is intentionally small and self-contained. It mimics a common EDA
pattern:

1. The optimizer proposes a raw mixed-variable design.
2. A legalizer/refiner maps invalid or redundant raw designs to legal designs.
3. A canonical key de-duplicates designs that are equivalent after refinement.
4. An expensive evaluator returns a scalar metric.

Run:
    python examples/chiplet_like.py
"""

from __future__ import annotations

from mace_eda_bo import MACEBO
from mace_eda_bo import chiplet_like_key, chiplet_like_space, evaluate_chiplet_like, refine_chiplet_like


def main() -> None:
    opt = MACEBO(
        chiplet_like_space(),
        init_samples=10,
        candidate_pool_size=512,
        local_fraction=0.6,
        maximize=True,
        seed=7,
        legalize=refine_chiplet_like,
        canonicalize=chiplet_like_key,
    )

    budget = 50
    for step in range(1, budget + 1):
        config = opt.ask()
        score = evaluate_chiplet_like(config)
        opt.tell(config, score)
        if step % 10 == 0:
            print(f"step={step:02d} best={opt.best_y:.3f} observed_unique={len(opt.observations)}")

    print("\nBest effective design:")
    print(refine_chiplet_like(opt.best_config))
    print(f"best_score={opt.best_y:.3f}")


if __name__ == "__main__":
    main()

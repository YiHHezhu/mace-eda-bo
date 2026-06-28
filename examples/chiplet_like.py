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

from mace_eda_bo import DesignSpace, MACEBO


def refine_action(config: dict) -> dict:
    """Map raw chiplet-like actions to a legal effective design."""

    refined = dict(config)

    arch = refined["arch"]
    refined["chiplets"] = max(1, min(int(round(refined["chiplets"])), 16))
    refined["mem_bw"] = max(1, min(int(round(refined["mem_bw"])), 128))
    refined["noc_width"] = max(1, min(int(round(refined["noc_width"])), 64))

    if arch == "monolithic":
        refined["chiplets"] = 1
        refined["interposer"] = False
        refined["noc_width"] = 1
    elif arch == "2.5d":
        refined["chiplets"] = max(2, refined["chiplets"])
        refined["interposer"] = True
    elif arch == "organic":
        refined["chiplets"] = max(2, refined["chiplets"])
        refined["noc_width"] = min(refined["noc_width"], 32)

    # A toy divisibility rule like a placement/channel legality constraint.
    if refined["chiplets"] > 1:
        refined["mem_bw"] = int(round(refined["mem_bw"] / refined["chiplets"]) * refined["chiplets"])
        refined["mem_bw"] = max(refined["chiplets"], min(refined["mem_bw"], 128))

    return refined


def canonical_key(config: dict) -> tuple:
    """Use the refined design as the equivalence key."""

    refined = refine_action(config)
    return tuple(sorted(refined.items()))


def evaluate_throughput(config: dict) -> float:
    """Toy throughput-like objective to maximize."""

    design = refine_action(config)
    arch_bonus = {"monolithic": 7.0, "organic": 9.0, "2.5d": 12.0}[design["arch"]]
    chiplet_gain = 4.0 * design["chiplets"]
    memory_gain = 0.35 * design["mem_bw"]
    noc_gain = 0.45 * design["noc_width"]
    interposer_bonus = 10.0 if design["interposer"] else 0.0

    area_penalty = 0.18 * design["chiplets"] ** 2
    routing_penalty = 0.012 * design["mem_bw"] * design["noc_width"]
    package_penalty = 6.0 if design["arch"] == "organic" and design["chiplets"] > 10 else 0.0

    return arch_bonus + chiplet_gain + memory_gain + noc_gain + interposer_bonus - area_penalty - routing_penalty - package_penalty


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

    opt = MACEBO(
        space,
        init_samples=10,
        candidate_pool_size=512,
        local_fraction=0.6,
        maximize=True,
        seed=7,
        legalize=refine_action,
        canonicalize=canonical_key,
    )

    budget = 50
    for step in range(1, budget + 1):
        config = opt.ask()
        score = evaluate_throughput(config)
        opt.tell(config, score)
        if step % 10 == 0:
            print(f"step={step:02d} best={opt.best_y:.3f} observed_unique={len(opt.observations)}")

    print("\nBest effective design:")
    print(refine_action(opt.best_config))
    print(f"best_score={opt.best_y:.3f}")


if __name__ == "__main__":
    main()

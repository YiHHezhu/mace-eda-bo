from __future__ import annotations

from .space import DesignSpace


def chiplet_like_space() -> DesignSpace:
    return DesignSpace(
        [
            {"name": "arch", "type": "cat", "categories": ["monolithic", "organic", "2.5d"]},
            {"name": "chiplets", "type": "int", "lb": 1, "ub": 16},
            {"name": "mem_bw", "type": "int", "lb": 1, "ub": 128},
            {"name": "noc_width", "type": "int", "lb": 1, "ub": 64},
            {"name": "interposer", "type": "bool"},
        ]
    )


def refine_chiplet_like(config: dict) -> dict:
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

    if refined["chiplets"] > 1:
        refined["mem_bw"] = int(round(refined["mem_bw"] / refined["chiplets"]) * refined["chiplets"])
        refined["mem_bw"] = max(refined["chiplets"], min(refined["mem_bw"], 128))

    return refined


def chiplet_like_key(config: dict) -> tuple:
    refined = refine_chiplet_like(config)
    return tuple(sorted(refined.items()))


def evaluate_chiplet_like(config: dict) -> float:
    """Toy throughput-like objective to maximize."""

    design = refine_chiplet_like(config)
    arch_bonus = {"monolithic": 7.0, "organic": 9.0, "2.5d": 12.0}[design["arch"]]
    chiplet_gain = 4.0 * design["chiplets"]
    memory_gain = 0.35 * design["mem_bw"]
    noc_gain = 0.45 * design["noc_width"]
    interposer_bonus = 10.0 if design["interposer"] else 0.0

    area_penalty = 0.18 * design["chiplets"] ** 2
    routing_penalty = 0.012 * design["mem_bw"] * design["noc_width"]
    package_penalty = 6.0 if design["arch"] == "organic" and design["chiplets"] > 10 else 0.0

    return arch_bonus + chiplet_gain + memory_gain + noc_gain + interposer_bonus - area_penalty - routing_penalty - package_penalty

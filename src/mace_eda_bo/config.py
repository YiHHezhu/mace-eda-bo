from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .benchmark import OptimizerFactory, make_macebo_factory, make_parego_factory, make_random_factory, run_benchmark
from .objectives import Objective
from .problems import chiplet_like_key, chiplet_like_space, evaluate_chiplet_like, evaluate_chiplet_like_metrics, refine_chiplet_like


PROBLEMS = {
    "chiplet_like": {
        "space": chiplet_like_space,
        "objective": evaluate_chiplet_like,
        "maximize": True,
        "legalize": refine_chiplet_like,
        "canonicalize": chiplet_like_key,
    },
    "chiplet_like_multi": {
        "space": chiplet_like_space,
        "objective": evaluate_chiplet_like_metrics,
        "maximize": True,
        "legalize": refine_chiplet_like,
        "canonicalize": chiplet_like_key,
    }
}


def load_benchmark_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    suffix = path.suffix.lower()
    with path.open("r", encoding="utf-8") as fh:
        if suffix == ".json":
            return json.load(fh)
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
            except ImportError as exc:
                raise RuntimeError("YAML configs require PyYAML; use JSON or install pyyaml") from exc
            return yaml.safe_load(fh)
    raise ValueError(f"unsupported config format {suffix!r}; use .json, .yaml, or .yml")


def run_benchmark_config(path: str | Path):
    cfg = load_benchmark_config(path)
    problem_name = cfg.get("problem", "chiplet_like")
    if problem_name not in PROBLEMS:
        valid = ", ".join(sorted(PROBLEMS))
        raise ValueError(f"unknown problem {problem_name!r}; expected one of: {valid}")

    problem = PROBLEMS[problem_name]
    space = problem["space"]()
    objectives = _load_objectives(cfg.get("objectives"))
    factories = _build_factories(space, problem, cfg.get("optimizers", []), objectives)
    if not factories:
        raise ValueError("config must define at least one optimizer")

    return run_benchmark(
        factories,
        problem["objective"],
        budget=int(cfg["budget"]),
        seeds=[int(seed) for seed in cfg.get("seeds", [0])],
        output_dir=cfg.get("output_dir", "benchmark_output"),
        continue_on_error=bool(cfg.get("continue_on_error", True)),
        multi_objectives=objectives,
        pareto_abs_eps=cfg.get("pareto_abs_eps"),
        pareto_rel_eps=cfg.get("pareto_rel_eps"),
    )


def _build_factories(
    space,
    problem: dict[str, Any],
    optimizer_cfgs: list[dict[str, Any]],
    objectives: list[Objective] | None = None,
) -> dict[str, OptimizerFactory]:
    factories: dict[str, OptimizerFactory] = {}
    common = {
        "maximize": bool(problem["maximize"]),
        "legalize": problem["legalize"],
        "canonicalize": problem["canonicalize"],
    }
    for item in optimizer_cfgs:
        kind = item.get("type", "macebo")
        name = item.get("name") or kind
        if name in factories:
            raise ValueError(f"duplicated optimizer name {name!r}")
        if kind == "random":
            factories[name] = make_random_factory(space, **common)
        elif kind == "macebo":
            kwargs = dict(common)
            for key in [
                "init_samples",
                "candidate_pool_size",
                "local_fraction",
                "initial_sampler",
                "surrogate",
                "surrogate_kwargs",
                "kappa",
            ]:
                if key in item:
                    kwargs[key] = item[key]
            factories[name] = make_macebo_factory(space, **kwargs)
        elif kind == "parego":
            if not objectives:
                raise ValueError("parego optimizer requires config-level objectives")
            kwargs = {
                "legalize": problem["legalize"],
                "canonicalize": problem["canonicalize"],
            }
            for key in [
                "rho",
                "weight_sampler",
                "normalization",
                "objective_bounds",
                "init_samples",
                "candidate_pool_size",
                "local_fraction",
                "initial_sampler",
                "surrogate",
                "surrogate_kwargs",
                "kappa",
            ]:
                if key in item:
                    kwargs[key] = item[key]
            factories[name] = make_parego_factory(space, objectives, **kwargs)
        else:
            raise ValueError(f"unsupported optimizer type {kind!r}")
    return factories


def _load_objectives(items: list[dict[str, Any]] | None) -> list[Objective] | None:
    if not items:
        return None
    objectives = []
    for item in items:
        objectives.append(Objective(name=str(item["name"]), direction=str(item["direction"])))
    return objectives

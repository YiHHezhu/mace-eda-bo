from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import make_macebo_factory, make_random_factory, run_benchmark
from .config import run_benchmark_config
from .optimizer import MACEBO
from .problems import chiplet_like_key, chiplet_like_space, evaluate_chiplet_like, refine_chiplet_like


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mace-eda-bo", description="MACE EDA BO command line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("chiplet-like", help="Run one chiplet-like optimization loop")
    demo.add_argument("--budget", type=int, default=50)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--surrogate", default="extra_trees")
    demo.add_argument("--initial-sampler", default="sobol", choices=["random", "sobol"])

    bench = sub.add_parser("benchmark-chiplet-like", help="Benchmark chiplet-like optimizers")
    bench.add_argument("--budget", type=int, default=40)
    bench.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    bench.add_argument("--output-dir", default="examples/output/chiplet_benchmark")
    bench.add_argument("--surrogates", nargs="+", default=["extra_trees", "random_forest", "tpe"])

    cfg_bench = sub.add_parser("benchmark", help="Run benchmark from a JSON/YAML config file")
    cfg_bench.add_argument("--config", required=True)

    args = parser.parse_args(argv)
    if args.command == "chiplet-like":
        return _run_chiplet_like(args)
    if args.command == "benchmark-chiplet-like":
        return _run_benchmark_chiplet_like(args)
    if args.command == "benchmark":
        return _run_benchmark_from_config(args)
    parser.error(f"unknown command {args.command}")
    return 2


def _run_chiplet_like(args: argparse.Namespace) -> int:
    space = chiplet_like_space()
    opt = MACEBO(
        space,
        init_samples=10,
        candidate_pool_size=512,
        local_fraction=0.6,
        initial_sampler=args.initial_sampler,
        maximize=True,
        seed=args.seed,
        legalize=refine_chiplet_like,
        canonicalize=chiplet_like_key,
        surrogate=args.surrogate,
    )

    for step in range(1, args.budget + 1):
        config = opt.ask()
        score = evaluate_chiplet_like(config)
        opt.tell(config, score)
        if step % 10 == 0 or step == args.budget:
            print(f"step={step:02d} best={opt.best_y:.3f} observed_unique={len(opt.observations)}")

    print("\nBest effective design:")
    print(refine_chiplet_like(opt.best_config))
    print(f"best_score={opt.best_y:.3f}")
    return 0


def _run_benchmark_chiplet_like(args: argparse.Namespace) -> int:
    space = chiplet_like_space()
    factories = {
        "random": make_random_factory(
            space,
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
        )
    }
    for surrogate in args.surrogates:
        name = f"macebo_{surrogate}"
        factories[name] = make_macebo_factory(
            space,
            init_samples=10,
            candidate_pool_size=512,
            local_fraction=0.6,
            initial_sampler="sobol",
            maximize=True,
            legalize=refine_chiplet_like,
            canonicalize=chiplet_like_key,
            surrogate=surrogate,
        )

    out_dir = Path(args.output_dir)
    results = run_benchmark(
        factories,
        evaluate_chiplet_like,
        budget=args.budget,
        seeds=args.seeds,
        output_dir=out_dir,
    )

    for result in results:
        print(f"{result.name:20s} seed={result.seed} best={result.best_y:.3f} evals={result.evaluations}")
    print(f"\nWrote CSV outputs to {out_dir}")
    return 0


def _run_benchmark_from_config(args: argparse.Namespace) -> int:
    results = run_benchmark_config(args.config)
    for result in results:
        print(f"{result.name:20s} seed={result.seed} best={result.best_y:.3f} evals={result.evaluations}")
    print("\nWrote configured benchmark outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

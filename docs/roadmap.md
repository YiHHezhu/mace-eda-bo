# Roadmap

MACE EDA BO is a cold-start Bayesian optimization toolkit for mixed-variable EDA design spaces. The current design keeps the HEBO-style MACE acquisition idea while improving the engineering loop around legal design generation, canonicalization, traceability, and benchmarking.

## Completed

- Core `MACEBO` ask/tell optimizer.
- Mixed-variable `DesignSpace` with `num`, `int`, `cat`, and `bool`.
- HEBO-style MACE acquisition over candidate pools.
- Legalization and canonicalization hooks.
- Sobol and random initialization.
- `tell_failed()` for failed EDA evaluations.
- Trace save/load and optimizer resume.
- Benchmark runner with trace, summary, convergence, and mean convergence CSV outputs.
- Surrogate plugins:
  - `extra_trees`
  - `random_forest`
  - `gaussian_process`
  - `tpe`
- Chiplet-like mock problem and examples.

## P1: Usability

- CLI commands for built-in examples and benchmarks.
- Config-file driven benchmark runs.
- Evaluator result abstraction for metrics, runtime, artifacts, and failures.
- `ShellEvaluator` bridge for command-line EDA flows.
- `EDAFlowEvaluator` adapter for template-driven EDA flows.
- EDA flow contract documentation for inputs, outputs, failures, and artifacts.
- Multi-objective definitions, dominance checks, and Pareto archive utilities.
- Benchmark `pareto_front.csv` output for multi-objective metrics.
- ParEGO optimizer wrapper for first-pass multi-objective BO.
- Optional epsilon pruning for near-duplicate Pareto-front points.
- Repeatability-based metric noise estimates and epsilon recommendations.
- Reproducible ParEGO chiplet-like multi-objective benchmark config.
- Pareto-front analysis script with summary CSV and optional plots.
- Multi-objective quality metrics: Pareto count, coverage, and 2D hypervolume.
- Sobol objective-weight sampling for ParEGO.
- Fixed objective-bound normalization for ParEGO.
- Versioned example output folders.

## P1: Algorithm Plugins

- Improve TPE candidate scoring and uncertainty calibration.
- Add optional CatBoost / LightGBM surrogate plugins.
- Add trust-region candidate generators.
- Add diversity-aware candidate pool filtering.

## P2: EDA Workflows

- Multi-objective BO support for PPA:
  - performance
  - power
  - area
  - timing slack
- Candidate selection strategies for multi-objective EDA:
  - EHVI
  - NSGA-II over surrogate predictions
- Failed-run policy options:
  - ignore
  - mark seen
  - train with penalty
- Resume benchmark runs from existing output directories.
- External evaluator adapter pattern for shell-backed tools.

## P3: Open EDA Adapters

- Yosys / OpenROAD example adapter.
- Flow result parser templates.
- Run-directory management for large EDA experiments.
- Artifact retention policy for logs, reports, and failed designs.

## Design Principles

- Keep the optimizer independent of any single EDA tool.
- Treat legalization and canonicalization as first-class user hooks.
- Make every expensive evaluation traceable and resumable.
- Keep acquisition functions and surrogate models swappable.
- Prefer benchmarkable changes over opaque algorithm tweaks.

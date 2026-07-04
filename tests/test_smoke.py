import json
import sys

from mace_eda_bo import DesignSpace, MACEBO, ParEGOOptimizer
from mace_eda_bo import make_macebo_factory, make_parego_factory, make_random_factory, run_benchmark
from mace_eda_bo import make_surrogate
from mace_eda_bo import estimate_metric_noise, recommend_abs_epsilons, run_benchmark_config
from mace_eda_bo import EDAFlowEvaluator, EvaluationResult, MultiObjectiveArchive, Objective, ShellEvaluator, dominates
from mace_eda_bo import evaluate_chiplet_like_metrics
from mace_eda_bo import coverage, hypervolume_2d, pareto_count
from mace_eda_bo.cli import main as cli_main


def test_macebo_smoke_minimize_mixed_space():
    space = DesignSpace(
        [
            {"name": "x", "type": "num", "lb": -5.0, "ub": 5.0},
            {"name": "n", "type": "int", "lb": 1, "ub": 8},
            {"name": "kind", "type": "cat", "categories": ["a", "b", "c"]},
            {"name": "flag", "type": "bool"},
        ]
    )
    opt = MACEBO(space, init_samples=6, candidate_pool_size=128, seed=3, maximize=False)

    for _ in range(20):
        cfg = opt.ask()
        y = (cfg["x"] - 1.0) ** 2 + (cfg["n"] - 3) ** 2
        if cfg["kind"] != "b":
            y += 1.0
        if cfg["flag"]:
            y += 0.2
        opt.tell(cfg, y)

    assert opt.best_config is not None
    assert opt.best_y is not None
    assert len(opt.observations) > 0


def test_canonicalize_skips_equivalent_configs():
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 10}])
    opt = MACEBO(space, seed=1, canonicalize=lambda cfg: cfg["x"] % 2)
    opt.tell({"x": 2}, 1.0)
    opt.tell({"x": 4}, 0.0)
    assert len(opt.observations) == 1


def test_macebo_accepts_custom_local_perturbation():
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 10}])
    calls = []

    def perturb(anchor, rng, strength):
        calls.append((dict(anchor), strength))
        return {"x": min(10, int(anchor["x"]) + 1)}

    opt = MACEBO(
        space,
        init_samples=2,
        candidate_pool_size=32,
        local_fraction=1.0,
        seed=1,
        perturb=perturb,
        maximize=True,
    )
    for _ in range(2):
        cfg = opt.ask()
        opt.tell(cfg, float(cfg["x"]))

    opt.ask()

    assert calls
    assert all(0.1 <= strength <= 0.5 for _, strength in calls)


def test_macebo_accepts_custom_global_sampler():
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 10}])
    calls = []

    def global_sampler(rng, n):
        calls.append(n)
        return [{"x": 7} for _ in range(n)]

    opt = MACEBO(
        space,
        init_samples=1,
        candidate_pool_size=8,
        seed=1,
        global_sampler=global_sampler,
        maximize=True,
    )
    cfg = opt.ask()
    opt.tell(cfg, float(cfg["x"]))

    assert cfg["x"] == 7
    assert calls


def test_sobol_initial_sampler_produces_valid_configs():
    space = DesignSpace(
        [
            {"name": "x", "type": "num", "lb": 0.0, "ub": 1.0},
            {"name": "n", "type": "int", "lb": 1, "ub": 3},
            {"name": "kind", "type": "cat", "categories": ["a", "b"]},
        ]
    )
    opt = MACEBO(space, init_samples=4, seed=2, initial_sampler="sobol")
    configs = [opt.ask() for _ in range(4)]
    for cfg in configs:
        opt.tell(cfg, cfg["x"])
    assert len(opt.observations) == 4
    assert all(0.0 <= cfg["x"] <= 1.0 for cfg in configs)
    assert all(cfg["n"] in {1, 2, 3} for cfg in configs)
    assert all(cfg["kind"] in {"a", "b"} for cfg in configs)


def test_trace_resume_and_tell_failed(tmp_path):
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 5}])
    trace_path = tmp_path / "trace.csv"

    opt = MACEBO(space, seed=4, initial_sampler="sobol")
    ok = opt.ask()
    opt.tell(ok, 3.0)
    failed = opt.ask()
    opt.tell_failed(failed, reason="eda_timeout")
    opt.save_trace(trace_path)

    restored = MACEBO.from_trace(trace_path, space, seed=4, initial_sampler="sobol")
    assert len(restored.observations) == 1
    assert len(restored.trace) == 2
    assert restored.best_y == 3.0
    assert restored.trace[1].status == "failed"
    assert restored.trace[1].reason == "eda_timeout"


def test_run_benchmark_writes_csv_outputs(tmp_path):
    space = DesignSpace([{"name": "x", "type": "num", "lb": -2.0, "ub": 2.0}])

    def objective(cfg):
        return -(cfg["x"] - 0.5) ** 2

    results = run_benchmark(
        {
            "random": make_random_factory(space, maximize=True),
            "macebo": make_macebo_factory(space, init_samples=3, candidate_pool_size=32, maximize=True),
        },
        objective,
        budget=6,
        seeds=[0, 1],
        output_dir=tmp_path,
    )

    assert len(results) == 4
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "convergence.csv").exists()
    assert (tmp_path / "convergence_mean.csv").exists()
    assert any(path.name.endswith("_trace.csv") for path in tmp_path.iterdir())


def test_run_benchmark_records_evaluation_result_metadata(tmp_path):
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 2}])

    def evaluator(cfg):
        if cfg["x"] == 0:
            return EvaluationResult.failed("invalid_zero", metrics={"x": cfg["x"]}, artifacts_dir="runs/fail")
        return EvaluationResult.ok(
            float(cfg["x"]),
            metrics={"area": 10 + cfg["x"], "slack": 0.1 * cfg["x"]},
            artifacts_dir=f"runs/{cfg['x']}",
            runtime_sec=0.25,
        )

    run_benchmark(
        {"random": make_random_factory(space, maximize=True)},
        evaluator,
        budget=3,
        seeds=[0],
        output_dir=tmp_path,
    )

    trace_text = next(tmp_path.glob("*_trace.csv")).read_text(encoding="utf-8")
    assert "metrics_json" in trace_text
    assert "artifacts_dir" in trace_text
    assert "runtime_sec" in trace_text


def test_run_benchmark_writes_multi_objective_pareto_front(tmp_path):
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 2}])
    sequence = [
        {"frequency_mhz": 800.0, "area_um2": 130000.0, "power_mw": 92.0, "timing_slack_ns": 0.02},
        {"frequency_mhz": 700.0, "area_um2": 90000.0, "power_mw": 61.0, "timing_slack_ns": 0.08},
        {"frequency_mhz": 650.0, "area_um2": 95000.0, "power_mw": 70.0, "timing_slack_ns": 0.01},
    ]

    def evaluator(cfg):
        metrics = dict(sequence[len(evaluator.calls)])
        evaluator.calls.append(cfg)
        return EvaluationResult.ok(metrics["frequency_mhz"], metrics=metrics, artifacts_dir=f"runs/{len(evaluator.calls)}")

    evaluator.calls = []

    run_benchmark(
        {"random": make_random_factory(space, maximize=True)},
        evaluator,
        budget=3,
        seeds=[0],
        output_dir=tmp_path,
        multi_objectives=[
            Objective("frequency_mhz", "max"),
            Objective("timing_slack_ns", "max"),
            Objective("area_um2", "min"),
            Objective("power_mw", "min"),
        ],
    )

    pareto_path = tmp_path / "pareto_front.csv"
    assert pareto_path.exists()
    text = pareto_path.read_text(encoding="utf-8")
    assert "frequency_mhz" in text
    assert "800.0" in text
    assert "700.0" in text
    assert "650.0" not in text


def test_run_benchmark_prunes_pareto_front_with_epsilon(tmp_path):
    space = DesignSpace([{"name": "x", "type": "int", "lb": 0, "ub": 2}])
    sequence = [
        {"frequency_mhz": 800.0, "area_um2": 100000.0},
        {"frequency_mhz": 802.0, "area_um2": 100500.0},
        {"frequency_mhz": 830.0, "area_um2": 130000.0},
    ]

    def evaluator(cfg):
        metrics = dict(sequence[len(evaluator.calls)])
        evaluator.calls.append(cfg)
        return EvaluationResult.ok(metrics["frequency_mhz"], metrics=metrics)

    evaluator.calls = []
    objectives = [Objective("frequency_mhz", "max"), Objective("area_um2", "min")]

    run_benchmark(
        {"random": make_random_factory(space, maximize=True)},
        evaluator,
        budget=3,
        seeds=[0],
        output_dir=tmp_path,
        multi_objectives=objectives,
        pareto_abs_eps={"frequency_mhz": 5.0, "area_um2": 1000.0},
    )

    text = (tmp_path / "pareto_front.csv").read_text(encoding="utf-8")
    assert "800.0" in text
    assert "802.0" not in text
    assert "830.0" in text


def test_shell_evaluator_runs_external_mock_flow(tmp_path):
    script = tmp_path / "mock_flow.py"
    script.write_text(
        """
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--out")
args = parser.parse_args()

cfg = json.loads(Path(args.config).read_text())
score = float(cfg["x"]) * 2.0
metrics = {"score": score, "area": 100.0 - score}
Path(args.out, "metrics.json").write_text(json.dumps(metrics))
""".strip(),
        encoding="utf-8",
    )

    evaluator = ShellEvaluator(
        [sys.executable, str(script), "--config", "{config_json}", "--out", "{run_dir}"],
        root_dir=tmp_path / "runs",
    )
    result = evaluator.evaluate({"x": 3})
    assert result.ok_status
    assert result.score == 6.0
    assert result.metrics["area"] == 94.0
    assert result.artifacts_dir is not None
    assert (tmp_path / "runs" / "run_000001" / "config.json").exists()
    assert (tmp_path / "runs" / "run_000001" / "stdout.txt").exists()


def test_eda_flow_evaluator_renders_templates_and_runs_tool(tmp_path):
    script = tmp_path / "mock_flow.py"
    script.write_text(
        """
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config")
parser.add_argument("--out")
args = parser.parse_args()

cfg = json.loads(Path(args.config).read_text())
flow_text = Path(args.out, "flow.tcl").read_text()
score = float(cfg["clock_period_ns"]) + (1.0 if "set placer timing" in flow_text else 0.0)
Path(args.out, "metrics.json").write_text(json.dumps({"score": score, "flow_len": len(flow_text)}))
""".strip(),
        encoding="utf-8",
    )

    evaluator = EDAFlowEvaluator(
        [sys.executable, str(script), "--config", "${config_json}", "--out", "${run_dir}"],
        root_dir=tmp_path / "runs",
        template_texts={
            "flow.tcl": "set clock ${clock_period_ns}\nset placer ${placer}\nset metrics ${metrics_json}\n",
        },
    )
    result = evaluator.evaluate({"clock_period_ns": 2.5, "placer": "timing"})

    assert result.ok_status
    assert result.score == 3.5
    assert result.artifacts_dir is not None
    flow_text = (tmp_path / "runs" / "run_000001" / "flow.tcl").read_text(encoding="utf-8")
    assert "set clock 2.5" in flow_text
    assert "set placer timing" in flow_text
    assert (tmp_path / "runs" / "run_000001" / "metrics.json").exists()


def test_multi_objective_archive_tracks_pareto_front():
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("timing_slack_ns", "max"),
        Objective("area_um2", "min"),
        Objective("power_mw", "min"),
    ]
    archive = MultiObjectiveArchive(objectives)

    fast_large = archive.add(
        {"name": "fast_large"},
        {"frequency_mhz": 820.0, "timing_slack_ns": 0.02, "area_um2": 130000.0, "power_mw": 92.0},
    )
    balanced = archive.add(
        {"name": "balanced"},
        {"frequency_mhz": 700.0, "timing_slack_ns": 0.08, "area_um2": 90000.0, "power_mw": 61.0},
    )
    small = archive.add(
        {"name": "small"},
        {"frequency_mhz": 610.0, "timing_slack_ns": 0.05, "area_um2": 62000.0, "power_mw": 38.0},
    )
    dominated_record = archive.add(
        {"name": "dominated"},
        {"frequency_mhz": 650.0, "timing_slack_ns": 0.01, "area_um2": 95000.0, "power_mw": 70.0},
    )

    front = archive.pareto_front()
    assert fast_large in front
    assert balanced in front
    assert small in front
    assert dominated_record not in front
    assert dominates(balanced.metrics, dominated_record.metrics, objectives)
    assert not dominates(fast_large.metrics, small.metrics, objectives)


def test_pareto_front_can_prune_epsilon_equivalent_points():
    objectives = [Objective("frequency_mhz", "max"), Objective("area_um2", "min")]
    archive = MultiObjectiveArchive(objectives)
    first = archive.add({"name": "first"}, {"frequency_mhz": 800.0, "area_um2": 100000.0})
    near = archive.add({"name": "near"}, {"frequency_mhz": 802.0, "area_um2": 100500.0})
    far = archive.add({"name": "far"}, {"frequency_mhz": 830.0, "area_um2": 130000.0})

    raw_front = archive.pareto_front()
    pruned = archive.pareto_front(abs_eps={"frequency_mhz": 5.0, "area_um2": 1000.0})

    assert first in raw_front
    assert near in raw_front
    assert far in raw_front
    assert first in pruned
    assert near not in pruned
    assert far in pruned


def test_multi_objective_quality_metrics():
    objectives = [Objective("throughput", "max"), Objective("area", "min")]
    candidate = [
        {"metrics": {"throughput": 10.0, "area": 5.0}},
        {"metrics": {"throughput": 7.0, "area": 3.0}},
    ]
    reference = [
        {"metrics": {"throughput": 8.0, "area": 6.0}},
        {"metrics": {"throughput": 11.0, "area": 5.0}},
    ]

    assert pareto_count(candidate) == 2
    assert coverage(candidate, reference, objectives) == 0.5
    assert hypervolume_2d(
        candidate,
        objectives,
        reference_point={"throughput": 0.0, "area": 10.0},
    ) == 64.0


def test_multi_objective_archive_rejects_missing_objective_metric():
    archive = MultiObjectiveArchive([Objective("frequency_mhz", "max")])
    try:
        archive.add({"name": "bad"}, {"area_um2": 10.0})
    except KeyError as exc:
        assert "frequency_mhz" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def test_parego_optimizer_tracks_metrics_and_pareto_front():
    space = DesignSpace(
        [
            {"name": "x", "type": "num", "lb": 0.0, "ub": 1.0},
            {"name": "mode", "type": "cat", "categories": ["fast", "safe"]},
        ]
    )
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("area_um2", "min"),
    ]
    opt = ParEGOOptimizer(space, objectives, init_samples=3, candidate_pool_size=32, seed=3)

    for _ in range(8):
        cfg = opt.ask()
        x = float(cfg["x"])
        metrics = {
            "frequency_mhz": 600.0 + 100.0 * x,
            "area_um2": 70000.0 + 20000.0 * x,
        }
        opt.tell_metrics(cfg, metrics)

    assert len(opt.observations) > 0
    assert len(opt.pareto_front()) > 0
    assert "parego_scalar" in opt.trace[-1].metrics


def test_parego_sobol_weight_sampler_records_weights():
    space = DesignSpace([{"name": "x", "type": "num", "lb": 0.0, "ub": 1.0}])
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("area_um2", "min"),
        Objective("power_mw", "min"),
    ]
    opt = ParEGOOptimizer(
        space,
        objectives,
        init_samples=2,
        candidate_pool_size=16,
        seed=4,
        weight_sampler="sobol",
    )

    cfg = opt.ask()
    opt.tell_metrics(cfg, {"frequency_mhz": 700.0, "area_um2": 90000.0, "power_mw": 60.0})

    weights = opt.trace[-1].metrics["parego_weights"]
    assert set(weights) == {"frequency_mhz", "area_um2", "power_mw"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_parego_fixed_normalization_uses_objective_bounds():
    space = DesignSpace([{"name": "x", "type": "num", "lb": 0.0, "ub": 1.0}])
    objectives = [Objective("frequency_mhz", "max"), Objective("area_um2", "min")]
    opt = ParEGOOptimizer(
        space,
        objectives,
        normalization="fixed",
        objective_bounds={"frequency_mhz": [600.0, 800.0], "area_um2": [70000.0, 90000.0]},
        seed=0,
    )

    values = opt._normalized_minimize_values({"frequency_mhz": 700.0, "area_um2": 80000.0})
    assert values.tolist() == [0.5, 0.5]


def test_parego_fixed_normalization_requires_bounds():
    space = DesignSpace([{"name": "x", "type": "num", "lb": 0.0, "ub": 1.0}])
    try:
        ParEGOOptimizer(space, [Objective("frequency_mhz", "max")], normalization="fixed")
    except ValueError as exc:
        assert "objective_bounds" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_parego_rejects_unknown_weight_sampler():
    space = DesignSpace([{"name": "x", "type": "num", "lb": 0.0, "ub": 1.0}])
    try:
        ParEGOOptimizer(space, [Objective("frequency_mhz", "max")], weight_sampler="bad")
    except ValueError as exc:
        assert "weight_sampler" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_parego_runs_inside_benchmark(tmp_path):
    space = DesignSpace([{"name": "x", "type": "num", "lb": 0.0, "ub": 1.0}])
    objectives = [
        Objective("frequency_mhz", "max"),
        Objective("area_um2", "min"),
    ]

    def evaluator(cfg):
        x = float(cfg["x"])
        metrics = {"frequency_mhz": 600.0 + 100.0 * x, "area_um2": 70000.0 + 20000.0 * x}
        return EvaluationResult.ok(metrics["frequency_mhz"], metrics=metrics)

    run_benchmark(
        {"parego": make_parego_factory(space, objectives, init_samples=3, candidate_pool_size=32)},
        evaluator,
        budget=6,
        seeds=[0],
        output_dir=tmp_path,
        multi_objectives=objectives,
    )

    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "pareto_front.csv").exists()
    trace_text = next(tmp_path.glob("*_trace.csv")).read_text(encoding="utf-8")
    assert "parego_scalar" in trace_text


def test_estimate_metric_noise_recommends_abs_epsilons():
    repeated = [
        {"frequency_mhz": 800.0, "area_um2": 100000.0, "label": "a"},
        {"frequency_mhz": 802.0, "area_um2": 100100.0, "label": "a"},
        {"frequency_mhz": 804.0, "area_um2": 99900.0, "label": "a"},
    ]

    stats = estimate_metric_noise(repeated, multiplier=2.0)
    by_name = {stat.name: stat for stat in stats}
    eps = recommend_abs_epsilons(repeated, metric_names=["frequency_mhz"], multiplier=2.0)

    assert "label" not in by_name
    assert by_name["frequency_mhz"].count == 3
    assert by_name["frequency_mhz"].mean == 802.0
    assert by_name["frequency_mhz"].recommended_abs_eps > 0.0
    assert list(eps) == ["frequency_mhz"]
    assert eps["frequency_mhz"] == by_name["frequency_mhz"].recommended_abs_eps


def test_estimate_metric_noise_rejects_empty_input():
    try:
        estimate_metric_noise([])
    except ValueError as exc:
        assert "at least one" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_chiplet_like_multi_objective_metrics_available():
    result = evaluate_chiplet_like_metrics(
        {"arch": "2.5d", "chiplets": 8, "mem_bw": 64, "noc_width": 32, "interposer": True}
    )
    assert result.ok_status
    assert result.score is not None
    assert "throughput" in result.metrics
    assert "area_mm2" in result.metrics
    assert "power_w" in result.metrics
    assert "latency_ns" in result.metrics


def test_surrogate_plugins_run_in_optimizer():
    space = DesignSpace(
        [
            {"name": "x", "type": "num", "lb": -2.0, "ub": 2.0},
            {"name": "n", "type": "int", "lb": 0, "ub": 4},
        ]
    )

    for surrogate in ["extra_trees", "random_forest", "gaussian_process", "tpe"]:
        opt = MACEBO(
            space,
            init_samples=5,
            candidate_pool_size=48,
            seed=11,
            maximize=False,
            surrogate=surrogate,
        )
        for _ in range(10):
            cfg = opt.ask()
            opt.tell(cfg, (cfg["x"] - 0.25) ** 2 + (cfg["n"] - 2) ** 2)
        assert opt.best_y is not None


def test_make_surrogate_rejects_unknown_name():
    try:
        make_surrogate("does_not_exist")
    except ValueError as exc:
        assert "unknown surrogate" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cli_chiplet_like_smoke():
    assert cli_main(["chiplet-like", "--budget", "3", "--seed", "0"]) == 0


def test_cli_benchmark_chiplet_like_smoke(tmp_path):
    assert (
        cli_main(
            [
                "benchmark-chiplet-like",
                "--budget",
                "3",
                "--seeds",
                "0",
                "--surrogates",
                "extra_trees",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "summary.csv").exists()


def test_run_benchmark_from_json_config(tmp_path):
    config_path = tmp_path / "bench.json"
    out_dir = tmp_path / "out"
    config_path.write_text(
        json.dumps(
            {
                "problem": "chiplet_like",
                "budget": 3,
                "seeds": [0],
                "output_dir": str(out_dir),
                "optimizers": [
                    {"name": "random", "type": "random"},
                    {
                        "name": "macebo_extra_trees",
                        "type": "macebo",
                        "init_samples": 2,
                        "candidate_pool_size": 16,
                        "initial_sampler": "sobol",
                        "surrogate": "extra_trees",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    results = run_benchmark_config(config_path)
    assert len(results) == 2
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "convergence.csv").exists()


def test_cli_benchmark_config_smoke(tmp_path):
    config_path = tmp_path / "bench.json"
    out_dir = tmp_path / "cli_out"
    config_path.write_text(
        json.dumps(
            {
                "problem": "chiplet_like",
                "budget": 2,
                "seeds": [0],
                "output_dir": str(out_dir),
                "optimizers": [{"name": "random", "type": "random"}],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["benchmark", "--config", str(config_path)]) == 0
    assert (out_dir / "summary.csv").exists()


def test_parego_chiplet_like_config_smoke(tmp_path):
    config_path = tmp_path / "parego_chiplet.json"
    out_dir = tmp_path / "parego_out"
    config_path.write_text(
        json.dumps(
            {
                "problem": "chiplet_like_multi",
                "budget": 3,
                "seeds": [0],
                "output_dir": str(out_dir),
                "objectives": [
                    {"name": "throughput", "direction": "max"},
                    {"name": "area_mm2", "direction": "min"},
                    {"name": "power_w", "direction": "min"},
                    {"name": "latency_ns", "direction": "min"},
                ],
                "pareto_abs_eps": {"throughput": 1.0, "area_mm2": 1.0},
                "optimizers": [
                    {"name": "random", "type": "random"},
                    {"name": "parego", "type": "parego", "init_samples": 2, "candidate_pool_size": 16},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert cli_main(["benchmark", "--config", str(config_path)]) == 0
    assert (out_dir / "summary.csv").exists()
    pareto_text = (out_dir / "pareto_front.csv").read_text(encoding="utf-8")
    assert "throughput" in pareto_text
    assert "area_mm2" in pareto_text


def test_parego_config_accepts_fixed_normalization(tmp_path):
    config_path = tmp_path / "parego_fixed.json"
    out_dir = tmp_path / "parego_fixed_out"
    config_path.write_text(
        json.dumps(
            {
                "problem": "chiplet_like_multi",
                "budget": 2,
                "seeds": [0],
                "output_dir": str(out_dir),
                "objectives": [
                    {"name": "throughput", "direction": "max"},
                    {"name": "area_mm2", "direction": "min"},
                ],
                "optimizers": [
                    {
                        "name": "parego",
                        "type": "parego",
                        "init_samples": 2,
                        "candidate_pool_size": 16,
                        "normalization": "fixed",
                        "objective_bounds": {
                            "throughput": [0.0, 100.0],
                            "area_mm2": [50.0, 160.0],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert cli_main(["benchmark", "--config", str(config_path)]) == 0
    assert (out_dir / "pareto_front.csv").exists()

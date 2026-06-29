# EDA Flow Contract

This document defines the minimal interface between `mace-eda-bo` and an
external EDA flow such as a Yosys/OpenROAD script. The optimizer does not need
to know how synthesis, placement, routing, or report parsing works. It only
needs a stable contract for inputs, outputs, failures, and artifacts.

## Evaluation Model

Each proposed design is evaluated in an isolated run directory:

```text
runs/
  run_000001/
    config.json
    flow.tcl
    stdout.txt
    stderr.txt
    metrics.json
    reports/
```

The optimizer calls the evaluator with a Python config dictionary. The
evaluator writes that config to `config.json`, optionally renders flow templates,
runs the external command, and reads `metrics.json`.

## Required Inputs

Every run receives a `config.json` file. It contains the concrete design
parameters selected by the optimizer after any user-defined legalization step.

Example:

```json
{
  "clock_period_ns": 2.0,
  "core_utilization": 0.65,
  "pipeline_stages": 3,
  "buffering": "medium",
  "placer": "timing"
}
```

Parameter names are project-specific. Good BO parameters are usually knobs that
the flow can change without editing the optimizer:

- synthesis options
- target clock period
- floorplan utilization
- placement/routing effort
- buffering or repair strategy
- architecture-level integer/categorical choices

## Template Variables

`EDAFlowEvaluator` renders templates with `${name}` placeholders. The available
names are:

- every key from `config.json`
- `${run_dir}`: absolute path to the current run directory
- `${config_json}`: absolute path to the current config file
- `${metrics_json}`: absolute path where metrics should be written
- any `extra_context` values passed to the evaluator

Example `flow.tcl` template:

```tcl
set clock_period_ns ${clock_period_ns}
set core_utilization ${core_utilization}
set metrics_json ${metrics_json}

# Real flows would call synthesis, floorplanning, placement, routing,
# report generation, and a metrics parser here.
```

For a real Yosys/OpenROAD integration, the rendered files might include:

- `synth.ys`
- `flow.tcl`
- `constraints.sdc`
- helper parser scripts

## Required Outputs

The external flow must write a metrics JSON file. By default, the evaluator
expects:

```text
metrics.json
```

The only required key is `score`:

```json
{
  "score": 318.42
}
```

`score` must be a numeric scalar. The optimizer will minimize or maximize this
value depending on the `MACEBO(maximize=...)` setting.

## Recommended Metrics

For EDA experiments, include enough raw metrics to understand why a design won
or failed:

```json
{
  "score": 318.42,
  "frequency_mhz": 500.0,
  "area_um2": 93000.0,
  "power_mw": 71.5,
  "timing_slack_ns": 0.08,
  "wirelength": 1250000.0,
  "runtime_sec": 412.7
}
```

Keep `score` as the scalar training target, but keep raw PPA metrics for
analysis, debugging, and later objective redesign.

## Score Semantics

Choose one score direction and keep it consistent:

- Use `MACEBO(maximize=True)` when larger score is better.
- Use `MACEBO(maximize=False)` when smaller score is better.

For example, a maximization score could be:

```text
frequency_mhz + 100 * timing_slack_ns - 0.001 * area_um2 - 2 * power_mw
```

Avoid hiding hard constraints inside unclear scores. For example, if timing
violations are unacceptable, either return a failed evaluation or apply a clear
penalty that is documented with the experiment.

## Failure Contract

A flow run is treated as failed when any of these happens:

- the external command exits with a non-zero return code
- the command times out
- `metrics.json` is missing
- `metrics.json` cannot be parsed
- `score` is missing or non-numeric

Failed runs are recorded with `tell_failed()`. They are marked as seen so the
optimizer does not repeatedly evaluate the same broken design.

Common failure reasons include:

- `timeout`
- `returncode_1`
- `missing_metrics`
- `invalid_metrics:KeyError`
- `invalid_metrics:ValueError`

## Artifact Contract

Every run directory should keep enough files to reproduce and debug the result:

- `config.json`
- rendered flow scripts
- `stdout.txt`
- `stderr.txt`
- `metrics.json`
- timing, power, area, routing, and design-rule reports
- generated netlists or layouts when storage budget allows

Large experiments should define an artifact retention policy, for example:

- keep all failed-run artifacts
- keep all best-so-far artifacts
- keep only metrics and logs for ordinary successful runs

## Minimal Python Adapter

```python
from mace_eda_bo import EDAFlowEvaluator

evaluator = EDAFlowEvaluator(
    ["openroad", "flow.tcl"],
    root_dir="runs/openroad",
    template_files={"flow.tcl": "templates/flow.tcl"},
    metrics_file="metrics.json",
    score_key="score",
    timeout_sec=3600,
)

result = evaluator.evaluate(
    {
        "clock_period_ns": 2.0,
        "core_utilization": 0.65,
        "placer": "timing",
    }
)
```

In the optimization loop:

```python
config = opt.ask()
result = evaluator.evaluate(config)

if result.ok_status:
    opt.tell_result(
        config,
        result.score,
        metrics=result.metrics,
        artifacts_dir=result.artifacts_dir,
        runtime_sec=result.runtime_sec,
    )
else:
    opt.tell_failed(
        config,
        reason=result.error_message,
        metrics=result.metrics,
        artifacts_dir=result.artifacts_dir,
        runtime_sec=result.runtime_sec,
    )
```

## Checklist for New EDA Flows

- Define the search space in `DesignSpace`.
- Decide whether the objective is maximize or minimize.
- Add a legalizer for invalid parameter combinations.
- Add a canonicalizer if different raw configs can map to the same real design.
- Write templates for flow scripts.
- Make the flow write `metrics.json`.
- Keep raw PPA metrics, not only `score`.
- Test the flow with one fixed config before launching BO.
- Run a small BO budget first and inspect artifacts manually.

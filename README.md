# A Deep Second-Order Stochastic Residual Method for Fully Nonlinear Parabolic PDEs

This repository contains the D2SRM implementation used by the three numerical
experiments in the paper. It provides two related entry points:

- frozen G-Brownian cases and experiment specifications for reproducing the
  paper workloads;
- a programmatic PDE interface for solving other equations in the problem
  class treated by the paper.


## Overview

### Supported Problem Class

D2SRM approximates terminal-value fully nonlinear parabolic PDEs of the form

\[
\partial_t u
+ \frac12 \Delta u
+ f(t,x,u,\nabla_x u,D_x^2u)
=0,
\qquad
u(T,x)=g(x),
\]

on $[0,T]\times\mathbb R^d$.

A PDE can request the Hessian trace, exact diagonal, or exact full Hessian. The trace and diagonal channels retain their lower-memory implementations; the full-Hessian fallback is available when the nonlinearity genuinely requires it.

### Code Architecture

The main execution path is:

```text
ParabolicPDE + BrownianSampler
  -> neural model
  -> spatial derivative backend
  -> stochastic residual
  -> trainer and checkpoints
  -> fixed-bank selection and held-out evaluation
```

| Path | Responsibility |
|---|---|
| `configs/default.yaml` | PDE-independent algorithm and runtime defaults |
| `src/d2srm/pde/` | PDE contracts, concrete problems, exact-solution oracles, and problem-owned data |
| `src/d2srm/pde/g_brownian/` | Complete paper PDE, analytic fast path, frozen cases, and paper/smoke experiment specifications |
| `src/d2srm/pde/custom_pde/` | Small manufactured PDE, exact oracle, and serializable problem specification intended for adaptation |
| `src/d2srm/sampler/` | `BrownianSampler`, Brownian batches, seeds, and microbatch handling |
| `src/d2srm/model/` | Time-layer and space-time neural parameterizations |
| `src/d2srm/derivative_backend/` | `torch.func` spatial derivatives and Hessian channels |
| `src/d2srm/residual/` | D2SRM time-block residual and terminal losses |
| `src/d2srm/trainer/` | `SolverConfig`, training, checkpointing, resume, and cross-module validation |
| `src/d2srm/evaluator/` | Validation, fixed-bank selection, and held-out diagnostics |
| `src/d2srm/utilities/` | Configuration and tensor-shape helpers shared across modules |
| `scripts/g_brownian/` | Paper suite preparation, execution, memory measurement, collection, and plotting |
| `scripts/custom_pde/` | Standalone custom-PDE solve, diagnostics, and solution-slice plotting |

Historical provenance under `results/paper/` retains the former `neural_j`
paths verbatim because they identify the source used by the recorded runs; they
are not import paths for the current package.

Configuration is composed in one direction:

```text
configs/default.yaml
  + g_brownian/experiments/{paper,smoke}/experiment_*.yaml
  + per-workload overrides
  -> complete SolverConfig
```

Configuration dataclasses do not contain a second set of implicit defaults.
PDE, model, sampler, derivative, loss, trainer, and evaluator settings live
with their owning modules. `trainer.config` composes them into `SolverConfig`,
while `trainer.experiment` validates constraints that cross module boundaries.

## Environment And Smoke Test

### Requirements
Create the project environment from the repository root:

```bash
python3.12 -m venv --prompt D2SRM .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The editable install exposes the `d2srm` package from `src/d2srm`. Run all
commands from the repository root because scripts and experiment configurations
remain repository-owned assets.

### End-To-End Smoke Test

The following workload uses $d=4$, four time steps, and two optimizer steps. It
still exercises the complete public workflow: suite preparation, training,
checkpoint selection, a held-out test, and the row-streaming full-Hessian
diagnostic.

Use a new output directory:

```bash
G_BROWNIAN_EXPERIMENTS=src/d2srm/pde/g_brownian/experiments
SMOKE_SUITE=outputs/smoke/experiment_1

python scripts/g_brownian/run.py prepare \
  --config "$G_BROWNIAN_EXPERIMENTS/smoke/experiment_1.yaml" \
  --output "$SMOKE_SUITE"

python scripts/g_brownian/run.py run \
  --suite "$SMOKE_SUITE" \
  --workload st_hard \
  --device-batch-size 2 \
  --validation-device-batch-size 2 \
  --full-hessian-device-batch-size 2
```

The smoke run is complete when this file exists:

```text
outputs/smoke/experiment_1/workloads/st_hard/full_hessian/full_hessian_test_metrics.json
```

The other two smoke suites can be checked with the same prepare/run pattern and
their representative workloads `alpha_inside` and `n4_r1`.

## Reproducing The Paper Experiments

The formal study contains 23 workloads:

| Experiment | Comparison | Workloads |
|---|---|---:|
| 1 | Parameterization and terminal treatment | 4 |
| 2 | Hessian coupling strength | 4 |
| 3 | Temporal refinement over five grids and three replicates | 15 |

The commands below rerun those workloads from their frozen cases and
configurations. This is substantially more expensive than the smoke test.
Experiment 3 also generates coupled path banks that require several GiB of
disk space.

### 1. Prepare The Frozen Suites

Preparation freezes the workload configurations and deterministically creates
the coupled validation and held-out path banks. Every destination must be new
or empty.

```bash
PAPER_OUTPUT=outputs/paper

python scripts/g_brownian/run.py prepare --experiment 1 \
  --output "$PAPER_OUTPUT/experiment_1"
python scripts/g_brownian/run.py prepare --experiment 2 \
  --output "$PAPER_OUTPUT/experiment_2"
python scripts/g_brownian/run.py prepare --experiment 3 \
  --output "$PAPER_OUTPUT/experiment_3"
```

Inspect the resolved workload matrices before launching training:

```bash
python scripts/g_brownian/run.py list --suite "$PAPER_OUTPUT/experiment_1"
python scripts/g_brownian/run.py list --suite "$PAPER_OUTPUT/experiment_2"
python scripts/g_brownian/run.py list --suite "$PAPER_OUTPUT/experiment_3"
```

### 2. Choose Device Microbatches

The global training and validation batches are part of the paper experiment
and must not be reduced to fit GPU memory. Device batches only split those
fixed Monte Carlo batches into microbatches. They affect memory, throughput,
and floating-point summation order, but not the mathematical global batch.

Measure conservative candidates on the target GPU. For example:

```bash
python scripts/g_brownian/estimate_memory.py \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --workload st_hard \
  --device-batch-size 1 \
  --validation-device-batch-size 1 \
  --target-device-batch-size 2 \
  --output "$PAPER_OUTPUT/experiment_1/st_hard_memory_estimate.json"
```

The estimator executes two real optimizer steps and one validation pass. Its
projection is approximate and does not certify that a larger batch will fit.
Measure structurally different workloads separately when necessary, especially
the time-layer model in Experiment 1 and the largest grid in Experiment 3.

### 3. Run All Workloads

Set the following example values only after validating them on the target GPU:

```bash
TRAIN_BATCH=8
VALIDATION_BATCH=8
FULL_HESSIAN_BATCH=2
```

Omitting `--workload` runs every workload in a suite:

```bash
python scripts/g_brownian/run.py run \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"

python scripts/g_brownian/run.py run \
  --suite "$PAPER_OUTPUT/experiment_2" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"

python scripts/g_brownian/run.py run \
  --suite "$PAPER_OUTPUT/experiment_3" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"
```

Each workload performs training, fixed-bank checkpoint selection, one regular
held-out test, and one row-streaming full-Hessian held-out diagnostic. To run a
subset, repeat `--workload`, for example:

```bash
python scripts/g_brownian/run.py run \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --workload tl_exact \
  --workload st_hard \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"
```

### 4. Resume Interrupted Work

Repeat the original command with `--resume`. The runner resumes from the latest
compatible checkpoint and verifies and reuses completed training, selection,
and test phases.

```bash
python scripts/g_brownian/run.py run \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH" \
  --resume
```

If only the full-Hessian diagnostic runs out of memory, keep the training and
validation device batches unchanged and retry with `--resume` and a smaller
`--full-hessian-device-batch-size`. Completed earlier phases are not repeated.
Once training and checkpoint selection exist, a full-Hessian candidate can be
measured directly:

```bash
python scripts/g_brownian/estimate_memory.py \
  --stage full-hessian \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --workload st_hard \
  --device-batch-size 1 \
  --target-device-batch-size 2 \
  --output "$PAPER_OUTPUT/experiment_1/st_hard_full_hessian_memory_estimate.json"
```

### 5. Collect Results And Generate Figures

After all three suites are complete, generate plotting CSV files locally and
then build the five figures:

```bash
REPRODUCTION_RESULTS="$PAPER_OUTPUT/reproduction_results"

python scripts/g_brownian/collect_results.py \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --suite "$PAPER_OUTPUT/experiment_2" \
  --suite "$PAPER_OUTPUT/experiment_3" \
  --output "$REPRODUCTION_RESULTS"

python scripts/g_brownian/plot_results.py \
  --data-dir "$REPRODUCTION_RESULTS" \
  --output-dir "$REPRODUCTION_RESULTS/figures"
```

`collect_results.py` creates `metrics.csv` and `validation_curves.csv` inside
the chosen local output directory. These CSV files are generated reproduction
artifacts and are not submitted with the repository. Checkpoints and path-bank
tensors are likewise local artifacts under `outputs/`.

## Solving Another PDE

D2SRM accepts a programmatically injected `ParabolicPDE`; custom problems do
not need to modify or register with the paper experiment runners. See
[Adding a Custom PDE](docs/custom-pde.md) for the supported scope, a runnable
CPU solve, the problem and derivative contracts, diagnostics, solution slices,
checkpoint handling, and focused tests.

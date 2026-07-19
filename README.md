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

```math
\partial_t u
+ \frac12 \Delta u
+ f(t,x,u,\nabla_x u,D_x^2u)
=0,
\qquad
u(T,x)=g(x),
```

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

See [Reproducing the Paper Experiments](docs/reproducing-paper.md) for the
complete 23-workload procedure, including frozen-suite preparation, optional
CUDA memory sizing, execution, resume, result collection, and figure generation.

## Solving Another PDE

D2SRM accepts a programmatically injected `ParabolicPDE`; custom problems do
not need to modify or register with the paper experiment runners. See
[Adding a Custom PDE](docs/custom-pde.md) for the supported scope, a runnable
CPU solve, the problem and derivative contracts, diagnostics, solution slices,
checkpoint handling, and focused tests.

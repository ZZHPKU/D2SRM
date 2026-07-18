# A Deep Second-Order Stochastic Residual Method for Fully Nonlinear Parabolic PDEs

This repository contains the D2SRM implementation used by the three numerical
experiments in the paper. It provides two related entry points:

- frozen G-Brownian cases and experiment specifications for reproducing the
  paper workloads;
- a programmatic PDE interface for solving other equations in the problem
  class treated by the paper.

The repository intentionally contains one production implementation. Historical
compatibility layers and alternative stochastic samplers are not part of the
public code path.

## Overview

### Supported Problem Class

D2SRM approximates terminal-value fully nonlinear parabolic PDEs of the form

$$
\partial_t u
+ \frac12 \Delta u
+ f(t,x,u,\nabla_x u,D_x^2u)
=0,
\qquad
u(T,x)=g(x),
$$

on $[0,T]\times\mathbb R^d$. The state process is fixed to

$$
X_t=x_0+W_t,
$$

and is sampled by `BrownianSampler`. Drifted or non-identity diffusions,
spatial boundaries, random initial states, and other PDE classes are outside
the current interface.

For every sampled path, the solver evaluates a neural approximation and its
required spatial derivatives, assembles the second-order stochastic residual,
and optimizes its Monte Carlo loss. A PDE can request the Hessian trace, exact
diagonal, or exact full Hessian. The trace and diagonal channels retain their
lower-memory implementations; the full-Hessian fallback is available when the
nonlinearity genuinely requires it.

The paper studies three experiment groups:

1. neural parameterization and terminal treatment;
2. Hessian coupling strength;
3. temporal refinement.

The public experiment numbering follows the paper. Experiments 2 and 3 were
reversed in some historical internal runs.

### Paper G-Brownian Problem

The paper equation is a manufactured fully nonlinear parabolic PDE with the
frozen two-mode exact solution

$$
u^\star(t,x)
=
\sum_{j=1}^2 v_j
\sin\!\left(t+b_j+(w^{(j)})^\top x\right),
$$

and a nonlinearity containing

$$
\alpha\sum_{k=1}^d |\Gamma_{kk}|.
$$

`neural_j/pde/g_brownian/problem.py` contains the complete paper PDE and exact
oracle. Its sibling `case.py` owns frozen-case data, while `derivatives.py`
contains the problem-specific analytic derivative fast path. The six JSON
files under `neural_j/pde/g_brownian/cases/` are the paper cases; paper and
smoke suite specifications are under its `experiments/` directory.

`neural_j/pde/examples/full_hessian.py` is a separate manufactured example for
the general full-Hessian interface. It is not part of the paper suite.

### Numerical Implementation

The repository provides two neural parameterization families:

- `BatchedTimeLayerModel` stores time-indexed spatial MLP parameters in stacked
  tensors and supports the fixed initial quadratic jet used by TL-exact in
  Experiment 1.
- `SpaceTimeModel` is one scalar MLP in time and space.
- `HardTerminalSpaceTimeModel` wraps a space-time network with

$$
U^{\mathrm{hard}}(t,x)
=
\frac{t}{T}g(x)
+\left(1-\frac{t}{T}\right)U^{\mathrm{NN}}(t,x),
$$

so its terminal value and spatial derivatives are exact. Paper configurations
use centered Softplus in every hidden layer.

`neural_j/derivative_backend/func_backend.py` is the only training derivative
backend. It uses `torch.func` to compute the directional gradient, directional
Hessian contraction, and exact Hessian trace required by D2SRM. For the paper
PDE it also computes every Hessian diagonal entry exactly; there is no
coordinate subsampling or Hutchinson estimate.

For injected PDEs, `DerivativeRequirements` selects any additional trace,
diagonal, or full-Hessian channel consumed by the nonlinearity. The full path
constructs coordinate rows in chunks and materializes `[L, B, d, d]`.
Chunking reduces transform workspace but not the quadratic output storage.

For one time interval, `neural_j/residual/time_block.py` assembles

$$
\rho_i
=
Y_{i+1}-Y_i+h f_i
-Z_i\cdot\Delta W_i
-\frac12\Gamma_i:
\left(\Delta W_i\Delta W_i^\top-hI\right).
$$

The last contraction is evaluated through one directional second derivative
and the exact Hessian trace. `neural_j/residual/terminal_mode.py` handles exact,
learned, and hard terminal behavior.

Training splits a fixed global Monte Carlo batch into device microbatches,
accumulates correctly normalized gradients, and performs one optimizer update.
The paper evaluation protocol is:

```text
suite YAML
  -> frozen cases and coupled Brownian path banks
  -> fresh training paths at every optimizer step
  -> checkpoints at the configured frequency
  -> minimum loss on one frozen validation bank
  -> one held-out test of the selected checkpoint
  -> row-streaming full-Hessian diagnostic on the same test bank
```

The dense full Hessian is never formed during training or checkpoint selection
for a paper workload. The final diagnostic streams Hessian rows and accumulates
the Frobenius error.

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
| `neural_j/pde/` | PDE contracts, concrete problems, exact-solution oracles, and problem-owned data |
| `neural_j/pde/g_brownian/` | Complete paper PDE, analytic fast path, frozen cases, and paper/smoke experiment specifications |
| `neural_j/sampler/` | `BrownianSampler`, Brownian batches, seeds, and microbatch handling |
| `neural_j/model/` | Time-layer and space-time neural parameterizations |
| `neural_j/derivative_backend/` | `torch.func` spatial derivatives and Hessian channels |
| `neural_j/residual/` | D2SRM time-block residual and terminal losses |
| `neural_j/trainer/` | `SolverConfig`, training, checkpointing, resume, and cross-module validation |
| `neural_j/evaluator/` | Validation, fixed-bank checkpoint selection, and held-out diagnostics |
| `neural_j/utilities/` | Dependency-light configuration and tensor-shape helpers shared across modules |
| `scripts/` | Paper suite preparation, execution, memory measurement, collection, and plotting |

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

## Installation And Smoke Test

### Requirements

The verified environment uses Python 3.12 and the CUDA 12.8 PyTorch wheel. The
reported runs used Python 3.12.3, PyTorch 2.11.0+cu128, matplotlib 3.10.8,
PyYAML 6.0.1, pytest 9.1.1, and one NVIDIA GeForce RTX 4070 SUPER.

The paper and smoke configurations request CUDA, float32, and no AMP. Training
does not silently fall back to CPU. The installed NVIDIA driver must support
the CUDA runtime shipped with the pinned PyTorch wheel.

Create the project environment from the repository root:

```bash
python3.12 -m venv --prompt D2SRM .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This is a source-run repository, not an installed Python package. Run all
commands from the repository root. A quick CUDA check is:

```bash
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

### End-To-End Smoke Test

The following workload uses $d=4$, four time steps, and two optimizer steps. It
still exercises the complete public workflow: suite preparation, training,
checkpoint selection, a held-out test, and the row-streaming full-Hessian
diagnostic.

Use a new output directory:

```bash
G_BROWNIAN_EXPERIMENTS=neural_j/pde/g_brownian/experiments
SMOKE_SUITE=outputs/smoke/experiment_1

python scripts/run_experiment_1.py prepare \
  --config "$G_BROWNIAN_EXPERIMENTS/smoke/experiment_1.yaml" \
  --output "$SMOKE_SUITE"

python scripts/run_experiment_1.py run \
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

python scripts/run_experiment_1.py prepare \
  --output "$PAPER_OUTPUT/experiment_1"
python scripts/run_experiment_2.py prepare \
  --output "$PAPER_OUTPUT/experiment_2"
python scripts/run_experiment_3.py prepare \
  --output "$PAPER_OUTPUT/experiment_3"
```

Inspect the resolved workload matrices before launching training:

```bash
python scripts/run_experiment_1.py list --suite "$PAPER_OUTPUT/experiment_1"
python scripts/run_experiment_2.py list --suite "$PAPER_OUTPUT/experiment_2"
python scripts/run_experiment_3.py list --suite "$PAPER_OUTPUT/experiment_3"
```

### 2. Choose Device Microbatches

The global training and validation batches are part of the paper experiment
and must not be reduced to fit GPU memory. Device batches only split those
fixed Monte Carlo batches into microbatches. They affect memory, throughput,
and floating-point summation order, but not the mathematical global batch.

Measure conservative candidates on the target GPU. For example:

```bash
python scripts/estimate_memory.py \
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
python scripts/run_experiment_1.py run \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"

python scripts/run_experiment_2.py run \
  --suite "$PAPER_OUTPUT/experiment_2" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"

python scripts/run_experiment_3.py run \
  --suite "$PAPER_OUTPUT/experiment_3" \
  --device-batch-size "$TRAIN_BATCH" \
  --validation-device-batch-size "$VALIDATION_BATCH" \
  --full-hessian-device-batch-size "$FULL_HESSIAN_BATCH"
```

Each workload performs training, fixed-bank checkpoint selection, one regular
held-out test, and one row-streaming full-Hessian held-out diagnostic. To run a
subset, repeat `--workload`, for example:

```bash
python scripts/run_experiment_1.py run \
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
python scripts/run_experiment_1.py run \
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
python scripts/estimate_memory.py \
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

python scripts/collect_results.py \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --suite "$PAPER_OUTPUT/experiment_2" \
  --suite "$PAPER_OUTPUT/experiment_3" \
  --output "$REPRODUCTION_RESULTS"

python scripts/plot_results.py \
  --data-dir "$REPRODUCTION_RESULTS" \
  --output-dir "$REPRODUCTION_RESULTS/figures"
```

`collect_results.py` creates `metrics.csv` and `validation_curves.csv` inside
the chosen local output directory. These CSV files are generated reproduction
artifacts and are not submitted with the repository. Checkpoints and path-bank
tensors are likewise local artifacts under `outputs/`.

## Solving Another PDE

### Implement The Problem Contract

For a new equation in the supported problem class, create a module such as
`neural_j/pde/my_equation/problem.py`. Keep the complete solver-facing problem
definition in that file; place only problem-specific data generation or
analytic performance helpers in sibling modules.

A `ParabolicPDE` implementation supplies:

- stable `problem_id` and `fingerprint()` values;
- `d`, `T`, and a floating `x0` tensor on the configured device and dtype;
- `terminal(x)` and `terminal_grad(x)`;
- `nonlinearity(t, x, y, derivatives)`;
- `derivative_requirements` describing the largest Hessian channel consumed by
  the nonlinearity.

Tensor contracts use `P` evaluation points:

```text
t                              scalar or [P]
x                              [P, d]
y                              [P]
terminal(x)                    [P]
terminal_grad(x)               [P, d]
nonlinearity(...)              [P]
```

`terminal(x)` must remain differentiable with respect to `x` when the generic
hard-terminal ansatz is used.

### Derivative Channels

The stochastic residual always computes these contractions:

```text
grad(u) . dW
dW^T Hess(u) dW
trace(Hess(u))
```

The PDE declares the largest additional Hessian representation consumed by
its nonlinearity:

| Request | Materialized PDE channel | Relative storage |
|---|---|---:|
| `HessianChannel.TRACE` | `derivatives.trace` | $O(P)$ |
| `HessianChannel.DIAGONAL` | trace and `diag_hessian` | $O(Pd)$ |
| `HessianChannel.FULL` | trace, diagonal, and `full_hessian` | $O(Pd^2)$ |

`FULL` is the exact fallback for a general Hessian-dependent nonlinearity.
`coordinate_chunk` reduces derivative-transform workspace, and
`time_block_size` reduces the number of simultaneous points, but the full
output itself remains $O(Pd^2)$. The paper G-Brownian PDE requests `DIAGONAL`
and therefore retains the efficient paper path.

### Optional Exact Solution And Terminal Fast Path

An exact solution is optional. Implement it separately as a `SolutionOracle`
when error diagnostics are available. It may provide exact values, gradients,
full Hessians, and Hessian rows. With an oracle, validation reports RMSE and
relative RMSE fields; with `oracle=None`, training, residual validation,
checkpointing, and checkpoint selection continue, while exact-error metrics
are omitted.

For a hard-terminal model, the generic path differentiates `terminal(x)` with
`torch.func`. A problem may instead define `terminal_condition()` and return an
`nn.Module` with `terminal_value(x)` and
`prepare_terminal_derivatives(x)` as a performance optimization.

### Run A Programmatically Injected PDE

The repository includes a complete manufactured full-Hessian example. This
small run demonstrates the intended injection path:

```python
import torch

from neural_j import run_training
from neural_j.pde.examples.full_hessian import (
    FullHessianExampleOracle,
    FullHessianExamplePDE,
)
from neural_j.trainer.config import load_global_config

cfg = load_global_config("configs/default.yaml")
cfg.runtime.device = "cpu"
cfg.runtime.dtype = "float64"
cfg.runtime.log_peak_memory = False
cfg.grid.N = 4
cfg.sampler.global_batch_size = 4
cfg.sampler.device_batch_size = 2
cfg.sampler.val_global_batch_size = 8
cfg.sampler.val_device_batch_size = 2
cfg.model.mode = "space_time"
cfg.model.space_time_ansatz = "hard_terminal"
cfg.model.hidden_layers = 2
cfg.model.width = 8
cfg.train.steps = 2
cfg.validation.frequency = 0

pde = FullHessianExamplePDE(
    d=4,
    T=0.5,
    x0=torch.zeros(4, dtype=torch.float64),
)
oracle = FullHessianExampleOracle(pde)

model, history = run_training(cfg, pde=pde, oracle=oracle)
```

`configs/default.yaml` deliberately has no `pde` section. Geometry and
derivative requirements come from the injected object. Arbitrary Python PDEs
are not reconstructed from YAML or checkpoints; callers must recreate and
inject the same problem identity when resuming or evaluating a custom run.

### Checkpoint Identity And Selection

Custom runs persist `problem.json`. Checkpoints validate the problem id,
fingerprint, geometry, and derivative requirements before loading. For
programmatic checkpoint selection, inject the same PDE and optional oracle:

```python
from neural_j.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
)

selection = select_checkpoint_by_validation_loss(
    run_dir,
    output_dir=selection_dir,
    checkpoint_frequency=100,
    expected_candidate_count=4,
    expected_validation_paths=2048,
    pde=pde,
    oracle=None,
)
```

The caller must reconstruct the problem object because arbitrary Python code
is never imported from YAML or a checkpoint artifact.

### Paper And Custom Problem Boundary

`GBrownianPDE` and `GBrownianSolutionOracle` share immutable frozen case data.
The problem's analytic prepared-derivative types remain inside
`neural_j/pde/g_brownian/`; the solver core does not depend on them.

The paper suite runner remains specific to G-Brownian reproducibility. A custom
PDE does not need case generation, coupled experiment path banks, plotting, or
provenance machinery, and it does not need to modify the paper runner or
register compatibility aliases.

## Tests

Run the complete test suite from the activated project environment:

```bash
python -m pytest -q
```

GPU-only tests are skipped when CUDA is unavailable. Unit tests are useful for
development, but the end-to-end smoke workload above is the installation check
for the actual training and evaluation workflow.

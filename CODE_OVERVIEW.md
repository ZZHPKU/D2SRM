# Code Overview

This note describes the implementation used by the three paper experiments.
The repository intentionally contains one production path rather than the
historical prototype, migration, tuning, and experiment-specific continuation
scripts.

## Numerical Problem

The benchmark is a manufactured fully nonlinear parabolic PDE driven by
Brownian motion. Its exact solution is a frozen two-mode function

$$
u^\star(t,x)
=
\sum_{j=1}^2 v_j
\sin\!\left(t+b_j+(w^{(j)})^\top x\right),
$$

and the nonlinear driver contains

$$
\alpha\sum_{k=1}^d |\Gamma_{kk}|.
$$

`neural_j/benchmark/` stores the frozen modes and evaluates the exact value,
gradient, Hessian, terminal data, and manufactured source. The six JSON files
in `configs/cases/` are the exact cases used for the paper results.

`neural_j/problem/` defines the solver-facing `ParabolicPDE` contract and the
optional `SolutionOracle` diagnostic contract. The G-Brownian problem
implements `ParabolicPDE` and its exact manufactured solution is exposed
separately through `GBrownianSolutionOracle`. The independent dense-Hessian
example validates extension behavior but is not part of the paper suite.

## Models

`neural_j/model/` contains the two production parameterizations.

- `BatchedTimeLayerModel` stores all time-indexed spatial MLP parameters in
  stacked tensors. Its initial time slice can be a trainable quadratic jet.
  This is the TL-exact model in Experiment 1.
- `SpaceTimeModel` is one scalar MLP in normalized time and space.
- `HardTerminalSpaceTimeModel` applies

$$
U^{\mathrm{hard}}(t,x)
=
\frac{t}{T}g(x)
+\left(1-\frac{t}{T}\right)U^{\mathrm{NN}}(t,x),
$$

so its terminal value and spatial derivatives are exact.

All hidden layers use centered Softplus in the paper configurations.

## Derivatives And Residual

`neural_j/derivative_backend/func_backend.py` is the only training derivative
backend. It uses `torch.func` transforms. For every path-time point it computes
the directional gradient and Hessian contractions in the sampled Brownian
direction. It also evaluates every coordinate Hessian diagonal exactly. There
is no coordinate subsampling or Hutchinson estimate. This diagonal path is the
one used by every paper workload.

For injected PDEs, the backend derives additional materialized channels from
`DerivativeRequirements`: trace-only, exact diagonal, or exact full Hessian.
The full path builds coordinate rows in chunks and then materializes
`[L,B,d,d]`; chunking reduces transform workspace, not the quadratic output
storage.

`neural_j/residual/time_block.py` assembles

$$
\rho_i
=
Y_{i+1}-Y_i+h f_i
-Z_i\cdot\Delta W_i
-\frac12\Gamma_i:
\left(\Delta W_i\Delta W_i^\top-hI\right).
$$

The implementation expands the last contraction through one directional
second derivative and the exact Hessian trace. `neural_j/residual/terminal_mode.py`
handles exact, learned, and hard terminal behavior.

## Training And Evaluation

`neural_j/trainer/loop.py` splits a fixed global batch into device
microbatches, accumulates correctly normalized gradients, and performs one
optimizer update. Device batch affects memory, runtime, and floating-point
summation order; it does not change the global Monte Carlo batch.

The experiment protocol is implemented by these components:

```text
suite YAML
  -> frozen cases and coupled Brownian path banks
  -> training with fresh paths at every optimizer step
  -> checkpoints at the configured frequency
  -> minimum loss on one frozen validation bank
  -> one held-out test of the selected checkpoint
  -> row-streaming full-Hessian diagnostic on the same test bank
```

The dense full Hessian is never formed during training or checkpoint selection
for the paper G-Brownian workloads. Their final diagnostic uses
`neural_j/evaluator/full_hessian.py` to stream Hessian rows and accumulate the
Frobenius error.

## Repository Map

```text
configs/
  cases/                 frozen paper PDEs
  paper/                 exact 4 + 4 + 15 workload specifications
  smoke/                 small end-to-end configurations
neural_j/
  problem/               public PDE/oracle contracts and extension example
  benchmark/             manufactured PDE and exact reference
  model/                 time-layer and space-time networks
  derivative_backend/    vectorized spatial derivatives
  residual/              D2SRM residual and terminal loss
  sampler/               Brownian paths and microbatches
  trainer/               optimization, checkpoints, history, resume
  evaluator/             validation, selection, held-out and Hessian tests
scripts/
  run_experiment.py       shared suite implementation
  run_experiment_1.py     paper Experiment 1 entry point
  run_experiment_2.py     paper Experiment 2 entry point
  run_experiment_3.py     paper Experiment 3 entry point
  estimate_memory.py      train/validation and full-Hessian memory measurements
  collect_results.py      portable CSV export
  import_paper_runs.py    verified import of the archived formal-run JSON
  plot_results.py         all five paper figures
results/paper/
  metrics and curves      compact inputs used by the plotting script
  runs/                   23 portable formal-run bundles plus a hash manifest
  source/                 non-executable, hash-verified historical source patch
  figures/                five committed paper figures
tests/                    focused production-path tests
```

Suite manifests record fully merged workload configs; run artifacts additionally
record the explicit device batches chosen at launch. Source configs and committed
results contain no machine-specific absolute paths. The archived run bundles keep
source-artifact hashes but omit checkpoint and path-bank tensors. The code under
`neural_j/` is the only importable implementation; `results/paper/source/` is an
audit artifact and is not a second library copy.

# PDE Interface

The public problem interface is deliberately narrower than a general PDE or
stochastic-process framework. D2SRM supports terminal-value equations of the
form

$$
\partial_t u
+ \frac12 \Delta u
+ f(t,x,u,\nabla_x u,D_x^2u)
=0,
\qquad
u(T,x)=g(x),
$$

on $[0,T]\times\mathbb R^d$. The solver always samples
$X_t=x_0+W_t$ with `BrownianSampler`. Drifted or non-identity diffusions,
spatial boundaries, random initial states, and other PDE classes are outside
this interface.

## Implement A Problem

Implement the structural `ParabolicPDE` protocol from
`neural_j.problem.base`. A problem supplies:

- a stable `problem_id` and `fingerprint()`;
- `d`, `T`, and a floating tensor `x0` on the configured device and dtype;
- `terminal(x)` and `terminal_grad(x)`;
- `nonlinearity(t, x, y, derivatives)`;
- `derivative_requirements`.

Tensor contracts use `P` evaluation points:

```text
t                              scalar or [P]
x                              [P, d]
y                              [P]
terminal(x)                    [P]
terminal_grad(x)               [P, d]
nonlinearity(...)              [P]
```

`terminal` must remain differentiable with respect to `x` when the generic
hard-terminal ansatz is used. A problem with a faster analytic terminal jet may
instead define `terminal_condition()` and return an `nn.Module` with
`terminal_value(x)` and `prepare_terminal_derivatives(x)`.

The included dense-Hessian example shows a complete implementation:

```python
import torch

from neural_j import ExperimentConfig, run_training
from neural_j.problem import (
    DenseHessianManufacturedOracle,
    DenseHessianManufacturedPDE,
)

cfg = ExperimentConfig()
cfg.runtime.device = "cpu"
cfg.runtime.dtype = "float64"
cfg.pde.d = 4
cfg.pde.T = 0.5
cfg.pde.x0 = 0.0

pde = DenseHessianManufacturedPDE(
    d=cfg.pde.d,
    T=cfg.pde.T,
    x0=torch.zeros(cfg.pde.d, dtype=torch.float64),
)
oracle = DenseHessianManufacturedOracle(pde)

model, history = run_training(cfg, pde=pde, oracle=oracle)
```

The common geometry in `cfg.pde` must match the injected object. The remaining
G-Brownian-specific fields in `PDEConfig` and the historical `driver_*`
derivative fields are retained only so the frozen paper YAML files continue to
load. They do not select derivative channels for an injected PDE.

## Derivative Channels

The D2SRM residual always computes the contractions it mathematically needs:

```text
grad(u) . dW
dW^T Hess(u) dW
trace(Hess(u))
```

The PDE declares the largest additional Hessian representation consumed by its
nonlinearity:

| Request | Materialized driver channel | Relative storage |
|---|---|---|
| `TRACE` | `derivatives.trace` | $O(P)$ |
| `DIAGONAL` | trace and `diag_hessian` | $O(Pd)$ |
| `FULL` | trace, diagonal, and `full_hessian` | $O(Pd^2)$ |

`FULL` is the exact fallback for a general Hessian-dependent nonlinearity.
`coordinate_chunk` reduces derivative-transform workspace, and
`time_block_size` reduces the number of simultaneous points, but the full
output itself remains $O(Pd^2)$. The paper G-Brownian PDE requests `DIAGONAL`
and therefore retains its original efficient path.

## Optional Exact Solution

`SolutionOracle` is diagnostic and never defines the PDE being optimized. It
may provide exact value, gradient, full Hessian, and Hessian rows. With an
oracle, validation reports the paper-style RMSE and relative RMSE fields. With
`oracle=None`, training, residual validation, checkpointing, and checkpoint
selection continue normally; only exact-error metrics are omitted.

For programmatic checkpoint selection, inject the same problem identity:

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

Custom runs persist `problem.json`; checkpoints verify the problem id,
fingerprint, geometry, and derivative requirements before loading. The caller
must reconstruct and inject the problem object because arbitrary Python code is
never imported from a YAML or checkpoint artifact.

## Paper Example Boundary

The G-Brownian manufactured case is an implementation of `ParabolicPDE`, and
`GBrownianSolutionOracle` supplies its exact solution. Both share the immutable
frozen case data. The solver core does not import G-Brownian derivative types.

The paper suite remains a separate application layer. Case generation, coupled
path banks, workload matrices, full-Hessian held-out diagnostics, plotting, and
provenance checks stay in the paper scripts and configs; they are not required
of a general `ParabolicPDE` implementation.

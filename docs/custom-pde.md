# Adding a Custom PDE

D2SRM includes one small manufactured problem as a reference implementation.
The equation, its serializable parameters, and its exact solution live in
`src/d2srm/pde/custom_pde/`; the scripts only solve that problem or visualize a
saved run. To add a more complicated PDE, start by changing the source module
instead of putting PDE logic in `scripts/`.

## Supported Problem Class

The public interface represents terminal-value equations

$$
\partial_t u
+ \frac12 \Delta u
+ f(t,x,u,\nabla_x u,D_x^2u)
=0,
\qquad
u(T,x)=g(x),
$$

on $[0,T]\times\mathbb R^d$, using the reference process
$X_t=x_0+W_t$. The current solver does not provide spatial boundary
conditions, a different forward diffusion, or a random initial state.

The G-Brownian paper workflow under `scripts/g_brownian/` is deliberately
separate. A custom PDE does not need a paper experiment number, frozen case, or
registration with that runner.

## Reference Problem

The included problem is

$$
\partial_t u
+ \frac12 \Delta u
+ \alpha\left|\operatorname{tr}(D_x^2u)\right|
- s(t,x)
=0,
$$

with the manufactured exact solution

$$
u^*(t,x)=\sin(t+b+v^\mathsf{T}x),
\qquad
v=\frac{(1,2,\ldots,d)}{\lVert(1,2,\ldots,d)\rVert_2}.
$$

Writing $\theta=t+b+v^\mathsf{T}x$ and using $\lVert v\rVert_2=1$, the source
and terminal condition are

$$
s(t,x)=\cos(\theta)-\frac12\sin(\theta)+\alpha|\sin(\theta)|,
\qquad
g(x)=\sin(T+b+v^\mathsf{T}x).
$$

Substituting $u^*$ therefore gives zero residual. The specification requires
$0\leq\alpha<\frac12$, which keeps the effective diffusion coefficient positive
on both branches of the absolute value. Its defaults are $d=2$, $T=1$,
$x_0=(0,0)$, $\alpha=0.1$, and $b=0.25$. This example uses only the Hessian
trace; it does not materialize a dense Hessian.

The implementation is split by responsibility:

| Path | Responsibility |
|---|---|
| [`src/d2srm/pde/custom_pde/problem.py`](../src/d2srm/pde/custom_pde/problem.py) | Problem parameters, PDE, exact oracle, fingerprint, and construction |
| [`scripts/custom_pde/solve.py`](../scripts/custom_pde/solve.py) | Runtime configuration and persistent training |
| [`scripts/custom_pde/plot_diagnostics.py`](../scripts/custom_pde/plot_diagnostics.py) | Loss, validation-error, throughput, and memory plots |
| [`scripts/custom_pde/plot_solution_slice.py`](../scripts/custom_pde/plot_solution_slice.py) | Model/exact-solution comparison along a one-dimensional slice |

## Run The Example

Run commands from the repository root with the project environment activated.
The solve destination must be new or empty.

```bash
CUSTOM_RUN=outputs/custom_pde/example

python scripts/custom_pde/solve.py --output "$CUSTOM_RUN"
python scripts/custom_pde/plot_diagnostics.py --run-dir "$CUSTOM_RUN"
python scripts/custom_pde/plot_solution_slice.py --run-dir "$CUSTOM_RUN"
```

The solve defaults to CPU and `float64`. It is a compact demonstration, not a
paper benchmark. Useful overrides include:

```bash
python scripts/custom_pde/solve.py \
  --output outputs/custom_pde/d4 \
  --dimension 4 \
  --x0 0 0 0 0 \
  --terminal-time 0.5 \
  --trace-abs-coefficient 0.2 \
  --grid-steps 10 \
  --train-steps 100 \
  --global-batch-size 32 \
  --device-batch-size 8
```

`--x0` must contain exactly `--dimension` values. Use `--help` on any script
for the complete option list.

The persistent run contains the standard checkpoint, configuration, history,
metrics, and problem-identity artifacts. `solve.py` also writes
`problem_spec.json`, which is the source-defined information needed to rebuild
this custom problem.

By default both plotting scripts write PNG and PDF files to
`$CUSTOM_RUN/figures/`. The diagnostics script produces loss, relative-error,
and runtime curves. The slice script loads `final_checkpoint.pt`, compares the
model with the exact solution at $t=0,T/2,T$, and writes both a figure and
`solution_slice.csv`. Its default line is

$$
x(s)=x_0+s\frac{v}{\lVert v\rVert_2},\qquad -2\leq s\leq2.
$$

For example, select another checkpoint and slice range with:

```bash
python scripts/custom_pde/plot_solution_slice.py \
  --run-dir "$CUSTOM_RUN" \
  --checkpoint checkpoints/checkpoint_step_00000100.pt \
  --span -1 1 \
  --time 0 \
  --time 1
```

Both plotters write manifests containing the problem fingerprint and hashes of
their inputs. A solution-slice plot refuses to load a specification whose
identity differs from the saved run.

## Adapt The Source Problem

For a new equation, copy the structure of `src/d2srm/pde/custom_pde/` into a
new package under `src/d2srm/pde/`, or edit the reference package while
developing locally. Keep the following concerns together in the source module:

1. A serializable specification containing every parameter that changes the
   mathematical problem.
2. A `ParabolicPDE` implementation defining the terminal condition,
   terminal gradient, nonlinearity, derivative requirements, and stable
   fingerprint.
3. An optional exact-solution oracle used only for validation and plotting.
4. A builder that constructs tensors on the configured device and dtype.

Then update the imports in `scripts/custom_pde/solve.py` and, when an exact
solution is available, `scripts/custom_pde/plot_solution_slice.py`. The generic
diagnostics plotter reads standard run artifacts and normally needs no PDE
changes.

The authoritative protocol is
[`src/d2srm/pde/base.py`](../src/d2srm/pde/base.py). A PDE supplies:

| Member | Contract |
|---|---|
| `problem_id` | Non-empty, stable identifier for the problem type |
| `d` | Positive spatial dimension |
| `T` | Positive finite terminal time |
| `x0` | Floating tensor of shape `[d]` on the configured device and dtype |
| `derivative_requirements` | Derivatives consumed by `nonlinearity()` |
| `fingerprint()` | Stable identity of the complete problem instance |
| `terminal(x)` | $g(x)$ with shape `[P]` |
| `terminal_grad(x)` | $\nabla g(x)$ with shape `[P,d]` |
| `nonlinearity(t,x,y,derivatives)` | $f$ with shape `[P]` |

Here `P` is the number of evaluation points. Inputs and derivative fields have
these shapes:

```text
t                              scalar or [P]
x                              [P, d]
y                              [P]
derivatives.grad_x             [P, d] or None
derivatives.trace              [P]
derivatives.diag_hessian       [P, d] or None
derivatives.full_hessian       [P, d, d] or None
```

`nonlinearity()` returns only $f$. Do not add $\partial_tu$,
$\frac12\Delta u$, or the terminal loss there; the residual constructs those
terms separately. With the generic hard-terminal ansatz, `terminal(x)` must
remain differentiable with respect to `x` even though `terminal_grad(x)` is
also required by the public contract.

## Request The Smallest Derivative Channel

`DerivativeRequirements` controls the extra derivatives made available to the
PDE nonlinearity. Set `gradient=True` only if the nonlinearity reads
`derivatives.grad_x`. Select the least expensive Hessian representation that
contains the required information:

| Request | Available fields | Materialized storage |
|---|---|---:|
| `HessianChannel.TRACE` | `trace` | $O(P)$ |
| `HessianChannel.DIAGONAL` | `trace`, `diag_hessian` | $O(Pd)$ |
| `HessianChannel.FULL` | `trace`, `diag_hessian`, `full_hessian` | $O(Pd^2)$ |

The reference equation requests `TRACE`. Use `FULL` only when the equation
genuinely depends on cross-coordinate entries; it is supported by the solver
but intentionally is not the default custom example.

## Preserve Problem Identity

The fingerprint connects a Python problem object to its checkpoints and
evaluation artifacts. It must change whenever the geometry, initial state,
coefficients, or frozen problem data changes. Build it from deterministic
serialization and a stable digest such as SHA-256; never use Python's
process-randomized `hash()`.

The reference `CustomPDESpec` uses strict JSON and rejects unknown or missing
fields. The corresponding fingerprint also includes the problem id and the
derived direction vector. Checkpoints store the problem id, fingerprint,
geometry, and derivative requirements. Loading a checkpoint therefore requires
reconstructing the same PDE object; no arbitrary Python code is imported from
the checkpoint or JSON specification.

An exact oracle is optional for training. Without one, pass `oracle=None` and
validation still reports the stochastic residual loss, but exact relative
errors and the supplied solution-slice plot are unavailable.

## Test A New Problem

The focused checks for the reference problem and general PDE interface are:

```bash
python -m pytest -q \
  tests/test_custom_pde.py \
  tests/test_parabolic_pde_interface.py
```

Before treating a new problem as complete, verify that it:

- satisfies the exact equation numerically when a manufactured solution exists;
- returns the documented shapes on the configured device and dtype;
- has a deterministic fingerprint that changes with every semantic parameter;
- requests no larger derivative channel than its nonlinearity consumes;
- completes a small CPU solve with finite training and validation metrics;
- reloads a checkpoint only with the matching problem identity;
- keeps `terminal(x)` differentiable for the hard-terminal ansatz;
- produces diagnostics and, when an oracle exists, a solution-slice plot.

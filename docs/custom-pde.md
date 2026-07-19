# Adding a Custom PDE

D2SRM includes one small manufactured problem as a reference implementation.
The equation, its serializable parameters, and its exact solution live in
`src/d2srm/pde/custom_pde/`; the scripts only solve that problem or visualize a
saved run. To add a more complicated PDE, start by changing the source module
instead of putting PDE logic in `scripts/`.

## Reference Problem

The included problem is

```math
\partial_t u
+ \frac12 \Delta u
+ \alpha\left|\operatorname{tr}(D_x^2u)\right|
- s(t,x)
=0,
```

with the manufactured exact solution

```math
u^*(t,x)=\sin(t+b+v^\mathsf{T}x),
\qquad
v=\frac{(1,2,\ldots,d)}{\lVert(1,2,\ldots,d)\rVert_2}.
```

Writing $\theta=t+b+v^\mathsf{T}x$ and using $\lVert v\rVert_2=1$, the source
and terminal condition are

```math
s(t,x)=\cos(\theta)-\frac12\sin(\theta)+\alpha|\sin(\theta)|,
\qquad
g(x)=\sin(T+b+v^\mathsf{T}x).
```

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

`solve.py` does not define numerical CLI defaults. Configuration comes from
three owning sources:

- solver and runtime values come from
  [`configs/default.yaml`](../configs/default.yaml);
- PDE geometry and coefficients come from `CustomPDESpec`;
- model initialization and checkpoint defaults come from `RunSpec`.

Only CLI options supplied explicitly override those values. Consequently, the
following command uses `configs/default.yaml` unchanged, including its current
CUDA, `float32`, grid, model, sampler, training, and validation settings. It
also uses the reference PDE defaults listed above.

```bash
CUSTOM_RUN=outputs/custom_pde/example

python scripts/custom_pde/solve.py --output "$CUSTOM_RUN"
python scripts/custom_pde/plot_diagnostics.py --run-dir "$CUSTOM_RUN"
python scripts/custom_pde/plot_solution_slice.py --run-dir "$CUSTOM_RUN"
```

You can override the relevant solver values explicitly:

```bash
CPU_RUN=outputs/custom_pde/cpu_example

python scripts/custom_pde/solve.py \
  --output "$CPU_RUN" \
  --device cpu \
  --dtype float64 \
  --grid-steps 4 \
  --train-steps 2 \
  --global-batch-size 4 \
  --device-batch-size 2 \
  --validation-paths 8 \
  --validation-device-batch-size 2 \
  --validation-frequency 1 \
  --checkpoint-frequency 1 \
  --hidden-layers 1 \
  --width 8
```

PDE flags such as `--dimension`, `--terminal-time`,
`--trace-abs-coefficient`, and `--phase-offset` override `CustomPDESpec`. If
only `--dimension` changes, `x0` becomes a zero vector of that dimension; an
explicit `--x0` must contain exactly `--dimension` values. Use `--help` for the
complete override list.

### Choose A Workload

`--workload` selects one of the paper-style model and terminal-treatment
presets below. All four workloads solve the same custom PDE; they change only
the solution parameterization and treatment of the terminal condition.

| Workload | Model | Terminal treatment |
|---|---|---|
| `tl_exact` | Independent spatial networks on the time grid | Substitute the exact terminal value |
| `st_plain_exact` | One unconstrained space-time network | Substitute the exact terminal value only in the last residual |
| `st_network` | One unconstrained space-time network | Predict the terminal value and penalize terminal value and gradient errors |
| `st_hard` | One hard-terminal space-time network | Enforce the terminal condition through the ansatz |

For example:

```bash
python scripts/custom_pde/solve.py \
  --output outputs/custom_pde/st_hard \
  --workload st_hard
```

The workload is applied atomically after loading `configs/default.yaml` and
before explicit CLI overrides such as `--hidden-layers` and `--width`.
`st_network` uses `lambda_E=lambda_G=1`; these are reference weights rather
than universal choices for PDEs with differently scaled terminal data. When
`--workload` is omitted, no preset is applied and the model and loss settings
come directly from `configs/default.yaml`.

### Plot Training Diagnostics

Run the diagnostics plotter after `solve.py` has completed:

```bash
python scripts/custom_pde/plot_diagnostics.py \
  --run-dir "$CUSTOM_RUN"
```

`--run-dir` is the persistent output directory passed to `solve.py`, not its
`figures/` subdirectory. The plotter reads `history.jsonl`, `config.json`,
`problem.json`, and `final_metrics.json`; it does not load a checkpoint or run
new model evaluations. By default it writes both PNG and PDF files under
`$CUSTOM_RUN/figures/`:

| Output | Contents |
|---|---|
| `loss_curves` | Per-step training loss and periodic/final validation losses |
| `error_curves` | Available validation `RelRMSE` values for the solution and its derivatives |
| `runtime_curves` | Step time, training throughput, and CUDA peak allocated memory in MiB when recorded |
| `plot_manifest.json` | Input hashes, record counts, plotted error fields, and generated filenames |

`error_curves` is omitted when the history contains no exact-solution relative
errors, for example when solving a custom problem without an oracle. The CUDA
memory panel is omitted for CPU runs or when peak-memory logging was disabled.
The loss and runtime figures are still generated from the available training
records.

Use `--output-dir` to choose another destination. Repeat `--format` to select
one or both supported formats; supplying it once generates only that format:

```bash
python scripts/custom_pde/plot_diagnostics.py \
  --run-dir "$CUSTOM_RUN" \
  --output-dir outputs/custom_pde/diagnostics \
  --format png
```

The command prints the complete plot manifest as JSON to standard output.

### Plot A Solution Slice

The slice plotter loads `final_checkpoint.pt` by default and compares the model
with the exact solution along a one-dimensional spatial line. It writes PNG
and PDF figures plus `solution_slice.csv` under `$CUSTOM_RUN/figures/`. A
space-time model is plotted at
$t=0,T/2,T$; a time-layer model uses its first and middle grid layers plus the
exact terminal condition. Its default line is

```math
x(s)=x_0+s\frac{v}{\lVert v\rVert_2},\qquad -2\leq s\leq2.
```

For example, select another slice range and set of times with:

```bash
python scripts/custom_pde/plot_solution_slice.py \
  --run-dir "$CUSTOM_RUN" \
  --span -1 1 \
  --time 0 \
  --time 1
```

`--checkpoint` can select a periodic checkpoint when the solve used
`--checkpoint-frequency`; otherwise the plotter loads `final_checkpoint.pt`.
For a time-layer model, every explicit `--time` must be a grid time or the
terminal time.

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

# A Deep Second-Order Stochastic Residual Method for Fully Nonlinear Parabolic PDEs

This repository contains the D2SRM implementation, frozen configurations,
compact results, and plotting code for the three numerical experiments in the
paper:

1. parameterization and terminal treatment;
2. Hessian coupling;
3. temporal refinement.

The public experiment names follow the paper. They replace the historical
internal group numbering, in which Experiments 2 and 3 were reversed.

## Install

Use Python 3.12 to create a virtual environment named `D2SRM`, then install the
dependencies from the repository root:

```bash
python3.12 -m venv --prompt D2SRM .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To update an existing environment after the dependency list changes, activate
it and repeat the final install command.

This is a source-run repository rather than an installable Python package. Run
the commands below from the repository root so that the local `neural_j`
package is importable. `requirements.txt` pins the direct Python dependencies
used for release verification. The reported runs used Python 3.12.3, PyTorch
2.11.0+cu128, matplotlib 3.10.8, PyYAML 6.0.1, and pytest 9.1.1.

Training requires an NVIDIA driver compatible with the CUDA 12.8 PyTorch wheel.
The CUDA driver and other system libraries remain platform-specific. The
reported runs used one NVIDIA GeForce RTX 4070 SUPER. Training configs use CUDA,
float32, and no AMP; the code does not silently fall back to CPU.

## Solve Another PDE

The solver accepts user-defined `ParabolicPDE` objects for the equation class
treated in the paper,

$$
\partial_t u + \frac12\Delta u
+ f(t,x,u,\nabla u,D_x^2u)=0,
\qquad u(T,x)=g(x).
$$

`BrownianSampler` remains fixed by design. A PDE declares whether its
nonlinearity needs only the Hessian trace, its diagonal, or the full Hessian;
the backend preserves the efficient trace and diagonal paths and materializes
the exact full Hessian only when requested. Exact solutions are optional and
are supplied separately through `SolutionOracle`.

See [PDE_INTERFACE.md](PDE_INTERFACE.md) for the interface, tensor contracts,
complete dense-Hessian example, checkpoint identity rules, and the boundary
between general PDE runs and the frozen paper experiment suite.

## Rebuild The Paper Figures

The committed result files are sufficient to reproduce all five numerical
figures without checkpoints or path banks:

```bash
python scripts/plot_results.py
```

Generate only selected figures by repeating `--figure` as needed. Available
values are `terminal`, `hessian`, `temporal-mean`, `temporal-groups`, and
`temporal-late`:

```bash
python scripts/plot_results.py --figure terminal
python scripts/plot_results.py --figure terminal --figure hessian
```

The figures are written to `results/paper/figures/`. The 23 selected-run
records are in `results/paper/metrics.csv`; validation and late-training curves
are in `results/paper/validation_curves.csv`. Source hashes, the original
runtime environment, and temporal-refinement fits are recorded in
`results/paper/provenance.json`.

### Archived Formal-Run Records

`results/paper/runs/` contains one portable JSON bundle for each of the 23
formal workloads. Each bundle preserves the launch and merged configurations,
final training metrics, checkpoint-candidate metrics, checkpoint selection,
regular held-out test, full-Hessian held-out test, history summary, and timing
record. It also includes the launch manifest, merged run manifest, run spec, and
frozen case. `results/paper/runs/manifest.json` maps the public workload names
back to the historical source names and hashes every bundle and every included
source artifact.

Machine-specific paths inside the archived JSON are stored relative to the
historical suite root, and the machine-unique GPU UUID is redacted. Checkpoint
tensors, multi-GiB path banks, verbose logs, and per-step history content are
not committed. Each source `history.jsonl` has an explicit path and SHA-256
record in its bundle; checkpoint and path-bank identities remain in the
included run artifacts. Plot-relevant history is preserved in
`validation_curves.csv`.

The import is deterministic and also checks the archived values against every
applicable field in `metrics.csv`. A maintainer with the historical suite can
rebuild the bundles into a new empty directory with:

```bash
python scripts/import_paper_runs.py \
  --source-suite /path/to/d100_three_group_20260713 \
  --output imported-paper-runs
```

### Historical Source Boundary

The cleaned public implementation is the supported code path, but it is not
claimed to be byte-identical to every dirty worktree used during the formal
runs. `results/paper/provenance.json` records the base commits, dirty-diff
SHA-256 values, and per-file implementation hashes captured by the historical
suite.

`results/paper/source/verified_historical_implementation.patch` is a create-only
patch containing the five bottom-level implementation files whose recorded
hashes can be matched exactly, plus the exact historical runner used for the
temporal-refinement rerun. It is archival and is never imported by this package.
Apply it only to an empty directory when inspecting the historical snapshot:

```bash
mkdir historical-implementation
cd historical-implementation
git init
git apply ../results/paper/source/verified_historical_implementation.patch
```

The original dirty runner source for the initial suite and the later
alpha=0.025 replacement could not be recovered; only their recorded SHA-256
identities remain. Their frozen configurations, cases, run specs, manifests,
metrics, and result hashes are included in the portable bundles. This boundary
is explicit so the archived evidence is not mistaken for a complete source
snapshot.

### Result Column Conventions

The committed metrics preserve both validation-loss values that exist in the
original run artifacts. `fresh_final_validation_loss` is the final validation
value emitted by the training run on freshly sampled validation paths; it is
the value shown in the paper tables. `fixed_bank_final_validation_loss` is the
final-step checkpoint evaluated on the frozen 2048-path validation bank used
for post-training checkpoint selection. The latter matches the fixed-bank
protocol described in the paper. These columns answer different questions and
should not be substituted for one another.

`paper_reported_train_time_minutes` preserves the values printed in the paper.
The historical timing scope was not uniform: the Experiment 1 and 2 values are
training-subprocess wall times even though the original table note described
optimizer-step time, while the Experiment 3 values are sums of recorded
optimizer-step durations. Use `optimizer_step_time_minutes` for a consistently
defined optimizer-step total across all experiments, and
`training_wall_time_minutes` for subprocess wall time. Treat the paper-reported
column as an archival field, not as a controlled cross-experiment timing
benchmark.

## Run A Smoke Experiment

Each paper experiment has its own entry point. The commands below run one small
representative workload from each smoke suite:

```bash
python scripts/run_experiment_1.py prepare \
  --config configs/smoke/experiment_1.yaml \
  --output outputs/smoke/experiment_1
python scripts/run_experiment_1.py run \
  --suite outputs/smoke/experiment_1 \
  --workload st_hard \
  --device-batch-size 2 \
  --validation-device-batch-size 2 \
  --full-hessian-device-batch-size 2

python scripts/run_experiment_2.py prepare \
  --config configs/smoke/experiment_2.yaml \
  --output outputs/smoke/experiment_2
python scripts/run_experiment_2.py run \
  --suite outputs/smoke/experiment_2 \
  --workload alpha_inside \
  --device-batch-size 2

python scripts/run_experiment_3.py prepare \
  --config configs/smoke/experiment_3.yaml \
  --output outputs/smoke/experiment_3
python scripts/run_experiment_3.py run \
  --suite outputs/smoke/experiment_3 \
  --workload n4_r1 \
  --device-batch-size 2
```

Every run performs training, fixed-bank checkpoint selection, a held-out test,
and a row-streaming full-Hessian test. For a fresh prepare or run, destination
directories must be new or empty.

## Run The Paper Configurations

Prepare each suite. This freezes the cases and deterministically generates the
coupled validation and test path banks:

```bash
python scripts/run_experiment_1.py prepare --output outputs/experiment_1
python scripts/run_experiment_2.py prepare --output outputs/experiment_2
python scripts/run_experiment_3.py prepare --output outputs/experiment_3
```

Inspect the workload matrix:

```bash
python scripts/run_experiment_1.py list --suite outputs/experiment_1
python scripts/run_experiment_2.py list --suite outputs/experiment_2
python scripts/run_experiment_3.py list --suite outputs/experiment_3
```

The paper configs deliberately set both device-batch fields to `null`. Choose
them on the target GPU, then pass them explicitly. For example:

```bash
python scripts/run_experiment_1.py run \
  --suite outputs/experiment_1 \
  --workload st_hard \
  --device-batch-size B_TRAIN \
  --validation-device-batch-size B_VALIDATION \
  --full-hessian-device-batch-size B_FULL_HESSIAN
```

If a run is interrupted, repeat the same command with `--resume`. The runner
continues incomplete training from its latest checkpoint and reuses completed
training, selection, and test phases:

```bash
python scripts/run_experiment_1.py run \
  --suite outputs/experiment_1 \
  --workload st_hard \
  --device-batch-size B_TRAIN \
  --validation-device-batch-size B_VALIDATION \
  --full-hessian-device-batch-size B_FULL_HESSIAN \
  --resume
```

If only the full-Hessian evaluation runs out of memory, invoke that command
again with `--resume` and a smaller
`--full-hessian-device-batch-size`. Keep the training and validation batches
unchanged; their completed artifacts are reused, so training, checkpoint
selection, and the regular held-out test are not repeated.

Omit `--workload` to run every workload in that prepared suite with the same
explicit batches. Experiment 1 has 4 workloads, Experiment 2 has 4, and
Experiment 3 has 15. The complete study is expensive; the temporal-refinement
path banks also require several GiB of disk space.

## Estimate Device Memory

Device batch changes peak memory and throughput, while global batch defines the
Monte Carlo objective and optimizer update. Do not change global batch to match
memory. Measure a candidate on the actual software and GPU environment:

```bash
python scripts/estimate_memory.py \
  --suite outputs/experiment_1 \
  --workload st_hard \
  --device-batch-size 8 \
  --validation-device-batch-size 8 \
  --target-device-batch-size 16 \
  --output outputs/experiment_1/st_hard_memory_estimate.json
```

The tool executes two real optimizer steps and one validation pass. It reports
measured CUDA peaks and, when requested, a proportional projection to another
batch. It does not edit configs, select a batch, impose a memory budget, or
declare the projection safe. Fixed model, optimizer, CUDA workspace, and
allocator costs make linear scaling approximate.

After a workload has completed training and checkpoint selection, measure a
full-Hessian candidate separately:

```bash
python scripts/estimate_memory.py \
  --stage full-hessian \
  --suite outputs/experiment_1 \
  --workload st_hard \
  --device-batch-size 2 \
  --target-device-batch-size 4 \
  --output outputs/experiment_1/st_hard_full_hessian_memory_estimate.json
```

This evaluates one real full-Hessian microbatch from the frozen test bank. It
does not perform or certify the complete held-out test. Confirm every chosen
train, validation, and full-Hessian batch on the target machine before a long
run.

## Collect New Results

After all three suites have completed, create portable summary CSVs:

```bash
python scripts/collect_results.py \
  --suite outputs/experiment_1 \
  --suite outputs/experiment_2 \
  --suite outputs/experiment_3 \
  --output results/reproduction

python scripts/plot_results.py \
  --data-dir results/reproduction \
  --output-dir results/reproduction/figures
```

The collector writes a reduced, plot-compatible summary for newly completed
runs. Its CSV schema intentionally omits archival hashes, timing fields, and
other paper-specific provenance, so it is not schema- or byte-identical to the
committed `results/paper/metrics.csv`. Use the committed files for the reported
paper values and the collected files to plot a new reproduction.

Full path banks and checkpoints are intentionally not committed. The frozen
paper cases are in `configs/cases/`, compact formal-run records are in
`results/paper/runs/`, and all source configs use relative paths.

## Tests

```bash
python -m pytest
```

GPU tests are skipped when CUDA is unavailable. See `CODE_OVERVIEW.md` for the
implementation structure and numerical details.

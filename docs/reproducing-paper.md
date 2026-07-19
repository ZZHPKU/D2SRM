# Reproducing the Paper Experiments

This guide reruns the 23 formal workloads from their frozen cases and
configurations. Complete the repository setup in
[Environment And Smoke Test](../README.md#environment-and-smoke-test) first and
run every command below from the repository root.

The full study is substantially more expensive than the smoke test. Experiment
3 also generates coupled path banks that require several GiB of disk space.

| Experiment | Comparison | Workloads |
|---|---|---:|
| 1 | Parameterization and terminal treatment | 4 |
| 2 | Hessian coupling strength | 4 |
| 3 | Temporal refinement over five grids and three replicates | 15 |

## 1. Prepare the Frozen Suites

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

## 2. Choose Device Microbatches

The global training and validation batches are part of the paper experiment
and must not be reduced to fit GPU memory. `--device-batch-size` is the number
of training paths in one device microbatch;
`--validation-device-batch-size` is the corresponding validation value. They
only split the fixed global batches and do not change the mathematical batch.

If GPU memory permits, use the largest values that have been measured
successfully, up to the corresponding training or validation global batch.
Larger device batches mean fewer microbatches and normally better throughput.
The two values need not be equal; validation often permits a larger value
because it does not execute a backward pass or optimizer step. The
full-Hessian diagnostic has a separate `--full-hessian-device-batch-size`.

### Optional CUDA Memory Estimator

`estimate_memory.py` is optional. It executes two optimizer steps and one
validation pass for the supplied candidate, but does not start the formal run
or write checkpoints. Start from 1 on an unfamiliar GPU; otherwise test a
reasonable candidate directly. For example:

```bash
python scripts/g_brownian/estimate_memory.py \
  --suite "$PAPER_OUTPUT/experiment_1" \
  --workload st_hard \
  --device-batch-size 4 \
  --validation-device-batch-size 8 \
  --output "$PAPER_OUTPUT/experiment_1/st_hard_memory_estimate.json"
```

An illustrative excerpt of the resulting JSON is:

```json
{
  "candidate": {
    "train_device_batch_size": 4,
    "validation_device_batch_size": 8
  },
  "train": {
    "warmup_peak_allocated_bytes": 3435973837,
    "measured_peak_allocated_bytes": 3221225472,
    "measured_peak_reserved_bytes": 3758096384,
    "step_seconds": 0.42
  },
  "validation": {
    "measured_peak_allocated_bytes": 2147483648,
    "measured_peak_reserved_bytes": 2684354560,
    "seconds": 0.18
  }
}
```

Memory values are bytes, not MiB or GiB. Divide by $1024^3$ to obtain GiB. In
this example, the measured training peak is 3.0 GiB and its reserved peak is
3.5 GiB; validation uses 2.0 GiB allocated and 2.5 GiB reserved. On an otherwise
idle 24 GiB GPU, these values leave ample room, so the next actual measurement
might use training batch 8 and validation batch 16. Continue increasing and
remeasuring until either the global batch is reached or the allocated/reserved
peaks no longer leave sufficient headroom. Use the largest candidate that was
actually measured successfully; the estimator performs no extrapolation.

The measurement excludes CUDA context memory, other processes, and driver
allocations, so do not size a run to the exact physical-memory limit. Measure
structurally different workloads separately, especially the time-layer model
in Experiment 1 and the largest grid in Experiment 3.

## 3. Run All Workloads

Set the following example values only after validating them on the target GPU:

```bash
TRAIN_BATCH=8
VALIDATION_BATCH=8
FULL_HESSIAN_BATCH=2
```

During each workload, the runner prints throttled training loss and every
periodic/final validation loss to standard error. Exact relative errors are
included when available; `history.jsonl` retains the complete per-step metrics.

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

## 4. Resume Interrupted Work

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
  --output "$PAPER_OUTPUT/experiment_1/st_hard_full_hessian_memory_estimate.json"
```

For `--stage full-hessian`, the estimator's `--device-batch-size` is the
candidate that would later be supplied to the runner as
`--full-hessian-device-batch-size`. This stage is also optional, and every
reported candidate is measured explicitly.

## 5. Collect Results and Generate Figures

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

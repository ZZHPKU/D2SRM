from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch

from neural_j.benchmark.case_store import save_case
from neural_j.config.load import experiment_config_from_mapping
from neural_j.config.schema import ExperimentConfig
from neural_j.config.validate import runtime_log_fields, validate_config
from neural_j.trainer.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    load_checkpoint_payload,
)
from neural_j.trainer.compatibility import assert_resume_compatible
from neural_j.trainer.history import (
    HistoryWriter,
    read_history,
    validate_history_prefix,
    write_history,
)
from neural_j.trainer.logging import ListLogger, MetricLogger
from neural_j.trainer.lr_schedule import (
    canonical_lr_schedule,
    lr_for_step,
    set_optimizer_lr_for_step,
)
from neural_j.trainer.rng import restore_training_rng_state
from neural_j.trainer.run_spec import RunSpec, run_spec_from_mapping, validate_run_spec
from neural_j.trainer import experiment as experiment_module
from neural_j.problem.base import problem_fingerprint


FULL_HESSIAN_FINAL_FIELDS = (
    "val/RMSE_hessian_full",
    "val/RelRMSE_hessian_full",
    "val/Gamma0_error",
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_model(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _checkpoint_path(output_dir: Path, *, step: int, final: bool) -> Path:
    if final:
        return output_dir / "final_checkpoint.pt"
    return output_dir / "checkpoints" / f"checkpoint_step_{step:08d}.pt"


def _metrics_from_record(record: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in record.items()
        if key not in {"event", "step", "record_index"}
    }


def _last_event_metrics(
    records: list[dict[str, object]], event: str
) -> dict[str, object]:
    for record in reversed(records):
        if record.get("event") == event:
            return _metrics_from_record(record)
    return {}


def _parent_history_path(payload: Mapping[str, object], checkpoint_path: Path) -> Path:
    run_spec_raw = payload.get("run_spec")
    if isinstance(run_spec_raw, Mapping):
        output_dir = run_spec_raw.get("output_dir")
        if isinstance(output_dir, str) and output_dir:
            candidate = Path(output_dir).expanduser() / "history.jsonl"
            if candidate.is_file():
                return candidate.resolve()
    for candidate in (
        checkpoint_path.parent / "history.jsonl",
        checkpoint_path.parent.parent / "history.jsonl",
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("cannot locate the parent history.jsonl")


def _checkpoint_prefix_records(
    *,
    payload: Mapping[str, object],
    checkpoint_path: Path,
) -> tuple[Path, list[dict[str, object]]]:
    history_path = _parent_history_path(payload, checkpoint_path)
    history_meta = payload.get("history")
    validate_history_prefix(history_path, history_meta)
    if not isinstance(history_meta, Mapping):
        raise TypeError("checkpoint history metadata must be a mapping")
    count = int(history_meta["record_count"])
    records = read_history(history_path)
    prefix = records[:count]
    if len(records) > count and records[count].get("event") == "checkpoint":
        prefix.append(records[count])
    return history_path, prefix


def _prepare_output(
    cfg: ExperimentConfig,
    spec: RunSpec,
    *,
    parent_payload: Mapping[str, object] | None,
    parent_checkpoint: Path | None,
) -> tuple[Path | None, HistoryWriter]:
    output_dir = Path(spec.output_dir).expanduser().resolve() if spec.output_dir else None
    if output_dir is None:
        if spec.mode != "fresh":
            raise ValueError("resume requires a persistent output_dir")
        return None, HistoryWriter(None)

    history_path = output_dir / "history.jsonl"
    if spec.mode == "fresh":
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("output_dir must be empty for fresh runs")
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        if not output_dir.is_dir():
            raise FileNotFoundError("resume output_dir does not exist")

    if spec.mode == "fresh":
        writer = HistoryWriter(history_path)
    else:
        if parent_payload is None or parent_checkpoint is None:
            raise RuntimeError("parent checkpoint state was not prepared")
        parent_history, prefix = _checkpoint_prefix_records(
            payload=parent_payload,
            checkpoint_path=parent_checkpoint,
        )
        existing = read_history(parent_history)
        if existing != prefix:
            archive = output_dir / (
                f"history.orphaned_after_step_{parent_payload['completed_step']}.jsonl"
            )
            shutil.copy2(parent_history, archive)
            write_history(parent_history, prefix)
        if parent_history != history_path:
            raise ValueError("resume output_dir does not own the parent history")
        writer = HistoryWriter(history_path, append=True)

    _write_json(output_dir / "config.json", cfg.to_dict())
    _write_json(output_dir / "run_spec.json", spec.to_dict())
    return output_dir, writer


def _persist_case(output_dir: Path | None, benchmark) -> None:
    if output_dir is None or not hasattr(benchmark, "case"):
        return
    case = getattr(benchmark, "canonical_case", benchmark.case)
    save_case(case, output_dir / "case.json")


def _persist_problem_identity(output_dir: Path | None, pde) -> None:
    problem_id = getattr(pde, "problem_id", None)
    if output_dir is None or problem_id in {None, "g_brownian"}:
        return
    _write_json(
        output_dir / "problem.json",
        {
            "schema_version": 1,
            "problem_id": problem_id,
            "problem_fingerprint": problem_fingerprint(pde),
            "d": int(pde.d),
            "T": float(pde.T),
            "x0": [float(value) for value in pde.x0.detach().cpu().tolist()],
            "derivative_requirements": {
                "gradient": pde.derivative_requirements.gradient,
                "hessian": pde.derivative_requirements.hessian.value,
            },
        },
    )


def _log_event(
    writer: HistoryWriter,
    logger: MetricLogger,
    *,
    event: str,
    step: int,
    fields: Mapping[str, object],
) -> dict[str, object]:
    record = writer.append(event=event, step=step, fields=fields)
    logger.log(
        step,
        {
            key: value
            for key, value in record.items()
            if key != "step"
        },
    )
    return record


def _checkpoint_reasons(
    cfg: ExperimentConfig,
    spec: RunSpec,
    *,
    step: int,
) -> list[str]:
    reasons: list[str] = []
    if spec.checkpoint_frequency is not None and step % spec.checkpoint_frequency == 0:
        reasons.append("periodic")
    boundary_starts = {change.start_step for change in canonical_lr_schedule(cfg.train)[1:]}
    if step + 1 in boundary_starts:
        reasons.append("lr_boundary")
    if step == cfg.train.steps:
        reasons.append("final")
    return reasons


def _save_execution_checkpoint(
    *,
    output_dir: Path,
    writer: HistoryWriter,
    cfg: ExperimentConfig,
    spec: RunSpec,
    components: Mapping[str, object],
    step: int,
    metrics: Mapping[str, object],
    periodic_due: bool,
    periodic_completed: bool,
    reasons: list[str],
) -> Path:
    final = "final" in reasons
    path = _checkpoint_path(output_dir, step=step, final=final)
    path.parent.mkdir(parents=True, exist_ok=True)
    event_point = {
        "name": "post_step_pre_final",
        "train_completed": step > 0,
        "periodic_validation_due": periodic_due,
        "periodic_validation_completed": periodic_completed,
        "final_validation_completed": False,
    }
    experiment_module.save_checkpoint(
        path,
        model=components["model"],
        optimizer=components["optimizer"],
        cfg=cfg,
        step=step,
        metrics=dict(metrics),
        sampler=components["sampler"],
        run_spec=spec,
        history=writer.prefix_metadata(),
        event_point=event_point,
        checkpoint_reasons=reasons,
        pde=components.get("pde"),
    )
    _log_event(
        writer,
        components["logger"],
        event="checkpoint",
        step=step,
        fields={
            "runtime/checkpoint_path": str(path),
            "runtime/checkpoint_sha256": _sha256_file(path),
            "runtime/checkpoint_reasons": reasons,
            "runtime/checkpoint_event_point": event_point["name"],
        },
    )
    return path


def execute_training_run(
    cfg: ExperimentConfig,
    spec: RunSpec,
    *,
    logger: MetricLogger | None = None,
    pde=None,
    oracle=experiment_module._AUTO_ORACLE,
) -> tuple[object, list[dict[str, object]]]:
    validate_run_spec(spec)
    if spec.mode == "fresh" and spec.output_dir is not None:
        requested_output = Path(spec.output_dir).expanduser()
        if requested_output.exists() and any(requested_output.iterdir()):
            raise ValueError("output_dir must be empty for fresh runs")
    validate_config(cfg, pde=pde) if pde is not None else validate_config(cfg)
    logger = logger or ListLogger()
    parent_payload: dict[str, object] | None = None
    parent_checkpoint: Path | None = None
    saved_cfg: ExperimentConfig | None = None
    saved_spec: RunSpec | None = None
    completed_step = 0

    if spec.mode == "resume":
        parent_checkpoint = Path(str(spec.parent_checkpoint)).expanduser().resolve()
        parent_payload = load_checkpoint_payload(
            parent_checkpoint,
            map_location="cpu",
        )
        if parent_payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("resume requires a schema-v3 checkpoint")
        if parent_payload.get("resume_fidelity") != "exact":
            raise ValueError("resume requires resume_fidelity='exact'")
        saved_cfg = experiment_config_from_mapping(parent_payload["cfg"])
        saved_spec = run_spec_from_mapping(parent_payload["run_spec"])
        completed_step = int(parent_payload["completed_step"])
        assert_resume_compatible(
            saved_cfg,
            cfg,
            saved_run_spec=saved_spec,
            target_run_spec=spec,
        )

    output_dir, writer = _prepare_output(
        cfg,
        spec,
        parent_payload=parent_payload,
        parent_checkpoint=parent_checkpoint,
    )

    _seed_model(spec.model_init_seed)
    component_kwargs = {}
    if pde is not None:
        component_kwargs["pde"] = pde
    if oracle is not experiment_module._AUTO_ORACLE:
        component_kwargs["oracle"] = oracle
    components = experiment_module.build_training_components(cfg, **component_kwargs)
    components["logger"] = logger
    runtime_pde = components.get("pde", components.get("benchmark"))
    runtime_oracle = components.get("oracle", runtime_pde)
    _persist_case(output_dir, runtime_pde)
    _persist_problem_identity(output_dir, runtime_pde)

    if parent_payload is not None and parent_checkpoint is not None:
        load_checkpoint(
            parent_checkpoint,
            model=components["model"],
            optimizer=components["optimizer"],
            cfg=cfg,
            map_location=components["device"],
            pde=runtime_pde,
        )
        restore_training_rng_state(
            parent_payload["rng_state"],
            sampler=components["sampler"],
        )
        _log_event(
            writer,
            logger,
            event=spec.mode,
            step=completed_step,
            fields={
                "runtime/parent_checkpoint": str(parent_checkpoint),
                "runtime/parent_checkpoint_sha256": _sha256_file(parent_checkpoint),
                "runtime/resume_fidelity": "exact",
            },
        )
    else:
        if "pde" in components:
            base_metrics = runtime_log_fields(
                cfg,
                components["device"],
                pde=runtime_pde,
            )
        else:
            base_metrics = runtime_log_fields(cfg, components["device"])
        if hasattr(runtime_pde, "case"):
            base_metrics.update(runtime_pde.case.to_log_dict())
        base_metrics["runtime/model_init_seed"] = spec.model_init_seed
        base_metrics["runtime/lr_schedule"] = [
            {"start_step": change.start_step, "lr": change.lr}
            for change in canonical_lr_schedule(cfg.train)
        ]
        _log_event(writer, logger, event="run_start", step=0, fields=base_metrics)

    last_train_metrics = _last_event_metrics(writer.records, "train")
    latest_checkpoint: Path | None = parent_checkpoint
    for step in range(completed_step + 1, cfg.train.steps + 1):
        expected_lr = lr_for_step(cfg.train, step)
        if step > 1 and expected_lr != lr_for_step(cfg.train, step - 1):
            _log_event(
                writer,
                logger,
                event="lr_change",
                step=step,
                fields={
                    "train/lr_before": lr_for_step(cfg.train, step - 1),
                    "train/lr_after": expected_lr,
                },
            )
        applied_lr = set_optimizer_lr_for_step(
            components["optimizer"], cfg.train, step
        )
        train_metrics = experiment_module.train_step(
            cfg=cfg,
            model=components["model"],
            pde=runtime_pde,
            sampler=components["sampler"],
            backend=components["backend"],
            optimizer=components["optimizer"],
        )
        train_metrics.setdefault("train/lr", applied_lr)
        if train_metrics.get("train/lr") != applied_lr:
            raise RuntimeError("train record learning rate differs from the global schedule")
        last_train_metrics = dict(train_metrics)
        _log_event(writer, logger, event="train", step=step, fields=train_metrics)

        periodic_due = cfg.validation.frequency > 0 and step % cfg.validation.frequency == 0
        periodic_metrics: dict[str, object] | None = None
        if periodic_due:
            periodic_metrics = experiment_module.validate(
                cfg=cfg,
                model=components["model"],
                pde=runtime_pde,
                oracle=runtime_oracle,
                sampler=components["sampler"],
                backend=components["backend"],
                kind="periodic",
            )
            _log_event(
                writer,
                logger,
                event="validation",
                step=step,
                fields=periodic_metrics,
            )

        reasons = _checkpoint_reasons(cfg, spec, step=step)
        if output_dir is not None and reasons:
            checkpoint_metrics = (
                experiment_module._merge_final_metrics(train_metrics, periodic_metrics)
                if periodic_metrics is not None
                else dict(train_metrics)
            )
            latest_checkpoint = _save_execution_checkpoint(
                output_dir=output_dir,
                writer=writer,
                cfg=cfg,
                spec=spec,
                components=components,
                step=step,
                metrics=checkpoint_metrics,
                periodic_due=periodic_due,
                periodic_completed=periodic_metrics is not None,
                reasons=reasons,
            )

    if output_dir is not None and cfg.train.steps == 0 and latest_checkpoint is None:
        latest_checkpoint = _save_execution_checkpoint(
            output_dir=output_dir,
            writer=writer,
            cfg=cfg,
            spec=spec,
            components=components,
            step=0,
            metrics={},
            periodic_due=False,
            periodic_completed=False,
            reasons=["final"],
        )

    final_metrics = experiment_module.validate(
        cfg=cfg,
        model=components["model"],
        pde=runtime_pde,
        oracle=runtime_oracle,
        sampler=components["sampler"],
        backend=components["backend"],
        kind="final",
    )
    if cfg.validation.include_full_hessian_final:
        missing = [field for field in FULL_HESSIAN_FINAL_FIELDS if field not in final_metrics]
        if missing:
            raise RuntimeError(
                "final full-Hessian validation is missing: " + ", ".join(missing)
            )
    _log_event(
        writer,
        logger,
        event="validation",
        step=cfg.train.steps,
        fields=final_metrics,
    )
    combined_metrics = experiment_module._merge_final_metrics(
        last_train_metrics, final_metrics
    )
    setattr(components["model"], "_last_metrics", combined_metrics)

    if output_dir is not None:
        _write_json(output_dir / "final_metrics.json", combined_metrics)
        from neural_j.trainer.export_history import export_training_history

        export_summary = export_training_history(
            cfg=cfg,
            history_path=output_dir / "history.jsonl",
            output_dir=output_dir,
        )
        _write_json(
            output_dir / "run_manifest.json",
            {
                "schema_version": 1,
                "config": cfg.to_dict(),
                "run_spec": spec.to_dict(),
                "completed_step": cfg.train.steps,
                "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
                "history": writer.prefix_metadata(),
                "history_export": export_summary,
                "final_full_hessian_fields": {
                    field: final_metrics.get(field) for field in FULL_HESSIAN_FINAL_FIELDS
                },
            },
        )
    return components["model"], copy.deepcopy(writer.records)


__all__ = ["FULL_HESSIAN_FINAL_FIELDS", "execute_training_run"]

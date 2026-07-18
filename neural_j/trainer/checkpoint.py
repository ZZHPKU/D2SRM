from __future__ import annotations

import copy
import hashlib
import os
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

from neural_j.benchmark.case_store import generate_g_brownian_case, load_case
from neural_j.config.load import experiment_config_from_mapping
from neural_j.config.schema import ExperimentConfig
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.mlp import CenteredSoftplus, canonical_activation_name
from neural_j.model.space_time import SpaceTimeModel
from neural_j.problem.base import problem_fingerprint
from neural_j.trainer.lr_schedule import (
    canonical_lr_schedule,
    lr_for_step,
    optimizer_learning_rate,
)
from neural_j.trainer.rng import capture_training_rng_state


MODEL_SIGNATURE_VERSION = 1
OPTIMIZER_SIGNATURE_VERSION = 1
BENCHMARK_SIGNATURE_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 3


def load_checkpoint_payload(
    path: str | Path,
    *,
    map_location=None,
) -> dict[str, object]:
    """Load a tensor-and-primitive checkpoint without arbitrary pickle globals."""
    payload = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    return dict(payload)


def _activation_module_name(module: nn.Module) -> str:
    if isinstance(module, CenteredSoftplus):
        if module.beta != 1.0:
            raise ValueError("only centered Softplus beta=1 is supported")
        return "centered_softplus"
    if isinstance(module, nn.Tanh):
        return "tanh"
    if isinstance(module, nn.SiLU):
        return "silu"
    if isinstance(module, nn.ELU):
        if module.alpha != 1.0:
            raise ValueError("only ELU alpha=1 is supported")
        return "elu"
    if isinstance(module, nn.ReLU):
        return "relu"
    raise TypeError(f"unsupported activation module: {type(module)!r}")


def _scalar_mlp_identity(
    model: SpaceTimeModel,
) -> tuple[int, int, str, list[list[int]]]:
    sequential = getattr(getattr(model, "net", None), "net", None)
    if not isinstance(sequential, nn.Sequential):
        raise TypeError("space-time model must expose a ScalarMLP as model.net")
    modules = list(sequential)
    linears = [module for module in modules if isinstance(module, nn.Linear)]
    if not linears:
        raise ValueError("space-time ScalarMLP must contain a linear output layer")
    topology = [
        [int(layer.in_features), int(layer.out_features)] for layer in linears
    ]
    hidden_layers = len(linears) - 1
    activations = [module for module in modules if not isinstance(module, nn.Linear)]
    if len(activations) != hidden_layers:
        raise ValueError("space-time ScalarMLP must have one activation per hidden layer")
    width = int(getattr(model, "width", -1))
    activation = canonical_activation_name(getattr(model, "activation_name", ""))
    if width <= 0:
        raise ValueError("space-time model must expose a positive construction width")
    if hidden_layers > 0 and int(linears[0].out_features) != width:
        raise ValueError("space-time construction width differs from actual topology")
    if any(int(layer.out_features) != width for layer in linears[:-1]):
        raise ValueError("space-time hidden layers must use one canonical width")
    activation_names = {_activation_module_name(module) for module in activations}
    if activation_names and activation_names != {activation}:
        raise ValueError("space-time hidden layers must use one activation identity")
    return hidden_layers, width, activation, topology


def _batched_time_identity(
    model: BatchedTimeLayerModel,
) -> tuple[int, int, str, list[list[int]]]:
    weights = list(model.weights)
    biases = list(model.biases)
    if not weights or len(weights) != len(biases):
        raise ValueError("batched time-layer model has an invalid stacked topology")
    topology: list[list[int]] = []
    for weight, bias in zip(weights, biases):
        if weight.ndim != 3 or bias.ndim != 2:
            raise ValueError("batched time-layer weights and biases have invalid ranks")
        if weight.shape[:2] != bias.shape:
            raise ValueError("batched time-layer weights and biases have incompatible shapes")
        topology.append([int(weight.shape[2]), int(weight.shape[1])])
    hidden_layers = len(weights) - 1
    width = int(model.width)
    if hidden_layers > 0 and int(weights[0].shape[1]) != width:
        raise ValueError("batched time construction width differs from actual topology")
    if any(int(weight.shape[1]) != width for weight in weights[:-1]):
        raise ValueError("batched time hidden layers must use one canonical width")
    return hidden_layers, width, _activation_module_name(model.activation), topology


def _tensor_fingerprint(tensor: Tensor, *, domain: bytes) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(domain)
    dtype = str(value.dtype).encode("ascii")
    digest.update(struct.pack("!I", len(dtype)))
    digest.update(dtype)
    digest.update(struct.pack("!I", value.ndim))
    for size in value.shape:
        digest.update(struct.pack("!Q", int(size)))
    digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _hard_terminal_metadata(model: SpaceTimeModel) -> tuple[float, str]:
    terminal = getattr(model, "terminal_condition", None)
    if terminal is None:
        raise TypeError("hard-terminal model must expose terminal_condition metadata")
    terminal_d = getattr(terminal, "d", None)
    if terminal_d is None or int(terminal_d) != int(model.d):
        raise ValueError("hard-terminal model and terminal condition dimensions differ")
    terminal_T = getattr(terminal, "T", None)
    if terminal_T is None:
        raise TypeError("hard-terminal condition must expose T")
    model_T = getattr(model, "T", terminal_T)
    if float(model_T) != float(terminal_T):
        raise ValueError("hard-terminal model and terminal condition T differ")
    fingerprint = getattr(
        terminal,
        "problem_fingerprint",
        getattr(terminal, "case_fingerprint", None),
    )
    if not isinstance(fingerprint, str) or not fingerprint:
        raise TypeError("hard-terminal condition must expose a case fingerprint")
    model_fingerprint = getattr(
        model,
        "problem_fingerprint",
        getattr(model, "case_fingerprint", fingerprint),
    )
    if model_fingerprint != fingerprint:
        raise ValueError(
            "hard-terminal model and terminal condition case fingerprints differ"
        )
    return float(terminal_T), fingerprint


def _model_signature(model) -> dict[str, object]:
    if isinstance(model, BatchedTimeLayerModel):
        hidden_layers, width, activation, topology = _batched_time_identity(model)
        signature: dict[str, object] = {
            "version": MODEL_SIGNATURE_VERSION,
            "model_mode": "time_layers",
            "ansatz": "plain",
            "d": int(model.d),
            "hidden_layers": hidden_layers,
            "hidden_topology": topology,
            "width": width,
            "activation": activation,
            "N": int(model.N),
            "time_layer_layout": "batched",
            "initial_layer_mode": str(model.initial_layer_mode),
        }
        if model.initial_layer_mode == "fixed_jet":
            x0 = getattr(model, "x0", None)
            if not torch.is_tensor(x0):
                raise TypeError("fixed-jet model must expose x0")
            signature["x0_fingerprint"] = _tensor_fingerprint(
                x0,
                domain=b"neural-j-fixed-jet-x0-v1\0",
            )
        return signature

    if isinstance(model, SpaceTimeModel):
        hidden_layers, width, activation, topology = _scalar_mlp_identity(model)
        ansatz = str(getattr(model, "ansatz", "plain"))
        if ansatz not in {"plain", "hard_terminal"}:
            raise ValueError(f"unsupported space-time ansatz identity: {ansatz!r}")
        signature = {
            "version": MODEL_SIGNATURE_VERSION,
            "model_mode": "space_time",
            "ansatz": ansatz,
            "d": int(model.d),
            "hidden_layers": hidden_layers,
            "hidden_topology": topology,
            "width": width,
            "activation": activation,
        }
        if ansatz == "hard_terminal":
            terminal_T, fingerprint = _hard_terminal_metadata(model)
            signature.update(
                {
                    "terminal_T": terminal_T,
                    "case_fingerprint": fingerprint,
                }
            )
        return signature
    raise TypeError(f"unsupported model type for checkpoint identity: {type(model)!r}")


def _configured_topology(
    *, input_dim: int, hidden_layers: int, width: int
) -> list[list[int]]:
    if hidden_layers == 0:
        return [[int(input_dim), 1]]
    result = [[int(input_dim), int(width)]]
    result.extend([[int(width), int(width)] for _ in range(hidden_layers - 1)])
    result.append([int(width), 1])
    return result


def _configured_x0(cfg: ExperimentConfig) -> Tensor:
    dtype = torch.float32 if cfg.runtime.dtype == "float32" else torch.float64
    if isinstance(cfg.pde.x0, list):
        if len(cfg.pde.x0) != cfg.pde.d:
            raise ValueError("pde.x0 list length must equal pde.d")
        return torch.tensor(cfg.pde.x0, dtype=dtype)
    return torch.full((cfg.pde.d,), float(cfg.pde.x0), dtype=dtype)


def _configured_case_fingerprint(cfg: ExperimentConfig) -> str:
    if cfg.pde.benchmark != "g_brownian":
        raise ValueError("hard-terminal checkpoint identity requires g_brownian")
    if cfg.pde.case_file is None:
        case = generate_g_brownian_case(
            d=cfg.pde.d,
            num_modes=cfg.pde.num_modes,
            seed=cfg.pde.case_seed,
            phase_min_abs_sin=cfg.pde.phase_min_abs_sin,
            diagonal_abs_coefficient=cfg.pde.diagonal_abs_coefficient,
            dtype=torch.float64,
        )
    else:
        case = load_case(cfg.pde.case_file, dtype=torch.float64)
        if case.diagonal_abs_coefficient != cfg.pde.diagonal_abs_coefficient:
            raise ValueError(
                "checkpoint config diagonal_abs_coefficient does not match case file"
            )
    return case.fingerprint


def _benchmark_signature(
    cfg: ExperimentConfig,
    *,
    pde=None,
) -> dict[str, object]:
    if pde is not None and getattr(pde, "problem_id", None) != "g_brownian":
        return {
            "version": BENCHMARK_SIGNATURE_VERSION,
            "benchmark": str(pde.problem_id),
            "d": int(pde.d),
            "T": float(pde.T),
            "x0": [float(value) for value in pde.x0.detach().cpu().tolist()],
            "problem_fingerprint": problem_fingerprint(pde),
            "driver_gradient": bool(pde.derivative_requirements.gradient),
            "driver_hessian_channel": pde.derivative_requirements.hessian.value,
        }
    if cfg.pde.benchmark != "g_brownian":
        raise ValueError(f"unsupported checkpoint benchmark: {cfg.pde.benchmark!r}")
    x0 = (
        [float(value) for value in cfg.pde.x0]
        if isinstance(cfg.pde.x0, list)
        else float(cfg.pde.x0)
    )
    return {
        "version": BENCHMARK_SIGNATURE_VERSION,
        "benchmark": cfg.pde.benchmark,
        "d": int(cfg.pde.d),
        "T": float(cfg.pde.T),
        "x0": x0,
        "case_fingerprint": _configured_case_fingerprint(cfg),
        "diagonal_abs_coefficient": float(
            cfg.pde.diagonal_abs_coefficient
        ),
    }


def _expected_model_signature(
    cfg: ExperimentConfig,
    *,
    pde=None,
) -> dict[str, object]:
    hidden_layers = int(cfg.model.hidden_layers)
    width = int(cfg.model.width)
    activation = canonical_activation_name(cfg.model.activation)
    ansatz = str(getattr(cfg.model, "space_time_ansatz", "plain"))
    common: dict[str, object] = {
        "version": MODEL_SIGNATURE_VERSION,
        "model_mode": str(cfg.model.mode),
        "ansatz": ansatz,
        "d": int(cfg.pde.d),
        "hidden_layers": hidden_layers,
        "width": width,
        "activation": activation,
    }
    if cfg.model.mode == "space_time":
        common["hidden_topology"] = _configured_topology(
            input_dim=cfg.pde.d + 1,
            hidden_layers=hidden_layers,
            width=cfg.model.width,
        )
        if ansatz == "hard_terminal":
            common.update(
                {
                    "terminal_T": float(cfg.pde.T),
                    "case_fingerprint": (
                        problem_fingerprint(pde)
                        if pde is not None
                        else _configured_case_fingerprint(cfg)
                    ),
                }
            )
        elif ansatz != "plain":
            raise ValueError(f"unsupported configured space-time ansatz: {ansatz!r}")
        return common
    if cfg.model.mode == "time_layers":
        if ansatz != "plain":
            raise ValueError("time_layers checkpoint identity requires ansatz='plain'")
        common.update(
            {
                "hidden_topology": _configured_topology(
                    input_dim=cfg.pde.d,
                    hidden_layers=hidden_layers,
                    width=cfg.model.width,
                ),
                "N": int(cfg.grid.N),
                "time_layer_layout": str(cfg.model.time_layer_layout),
                "initial_layer_mode": str(cfg.model.initial_layer_mode),
            }
        )
        if cfg.model.initial_layer_mode == "fixed_jet":
            common["x0_fingerprint"] = _tensor_fingerprint(
                _configured_x0(cfg),
                domain=b"neural-j-fixed-jet-x0-v1\0",
            )
        return common
    raise ValueError(f"unsupported configured model mode: {cfg.model.mode!r}")


def _cfg_mapping(cfg) -> dict[str, object]:
    raw = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg
    if not isinstance(raw, Mapping):
        raise TypeError("checkpoint cfg must be an ExperimentConfig or mapping")
    return copy.deepcopy(dict(raw))


def _parse_config(raw) -> ExperimentConfig:
    if not isinstance(raw, Mapping):
        raise TypeError("checkpoint cfg must be a mapping")
    return experiment_config_from_mapping(copy.deepcopy(dict(raw)))


def _assert_matching_signature(
    actual: Mapping[str, object],
    expected: Mapping[str, object],
    *,
    name: str,
) -> None:
    actual_version = actual.get("version")
    expected_version = expected.get("version")
    if (
        type(actual_version) is not int
        or type(expected_version) is not int
        or actual_version != expected_version
    ):
        raise ValueError(
            f"{name} signature version mismatch: {actual_version!r} != {expected_version!r}"
        )
    actual_semantics = {key: value for key, value in actual.items() if key != "version"}
    expected_semantics = {
        key: value for key, value in expected.items() if key != "version"
    }
    if actual_semantics != expected_semantics:
        differing = sorted(
            key
            for key in actual_semantics.keys() | expected_semantics.keys()
            if actual_semantics.get(key) != expected_semantics.get(key)
        )
        raise ValueError(f"{name} identity mismatch in: {', '.join(differing)}")


def _optimizer_type(optimizer) -> str:
    if type(optimizer) is torch.optim.Adam:
        return "adam"
    if type(optimizer) is torch.optim.SGD:
        return "sgd"
    raise TypeError(f"unsupported optimizer type: {type(optimizer)!r}")


def _model_parameter_metadata(model) -> tuple[list[tuple[str, Tensor]], dict[int, str]]:
    named = list(model.named_parameters())
    if not named:
        raise ValueError("checkpoint model must expose at least one parameter")
    by_identity = {id(parameter): name for name, parameter in named}
    if len(by_identity) != len(named):
        raise ValueError("checkpoint model contains duplicate parameter identities")
    return named, by_identity


def _optimizer_signature(optimizer, model) -> dict[str, object]:
    named, by_identity = _model_parameter_metadata(model)
    shapes = {name: list(parameter.shape) for name, parameter in named}
    seen: list[str] = []
    groups: list[dict[str, object]] = []
    for group in optimizer.param_groups:
        parameters = []
        for parameter in group.get("params", []):
            name = by_identity.get(id(parameter))
            if name is None:
                raise ValueError("optimizer contains a parameter not owned by the model")
            parameters.append({"name": name, "shape": shapes[name]})
            seen.append(name)
        groups.append({"parameters": parameters})
    expected_names = [name for name, _ in named]
    if len(seen) != len(set(seen)):
        raise ValueError("optimizer contains duplicate model parameters")
    if set(seen) != set(expected_names):
        raise ValueError("optimizer must contain every model parameter exactly once")
    return {
        "version": OPTIMIZER_SIGNATURE_VERSION,
        "optimizer_type": _optimizer_type(optimizer),
        "param_groups": groups,
    }


def _validate_optimizer_state_topology(
    state_dict: Mapping[str, object], signature: Mapping[str, object]
) -> None:
    state_groups = state_dict.get("param_groups")
    signature_groups = signature.get("param_groups")
    if not isinstance(state_groups, list) or not isinstance(signature_groups, list):
        raise ValueError("optimizer checkpoint must contain param-group topology")
    if len(state_groups) != len(signature_groups):
        raise ValueError("optimizer state and signature param-group counts differ")
    parameter_ids: list[int] = []
    for state_group, signature_group in zip(state_groups, signature_groups):
        if not isinstance(state_group, Mapping) or not isinstance(signature_group, Mapping):
            raise ValueError("optimizer param groups must be mappings")
        ids = state_group.get("params")
        parameters = signature_group.get("parameters")
        if not isinstance(ids, list) or not isinstance(parameters, list):
            raise ValueError("optimizer param groups must contain parameter lists")
        if len(ids) != len(parameters):
            raise ValueError("optimizer state and signature group sizes differ")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in ids):
            raise ValueError("optimizer state parameter ids must be integers")
        parameter_ids.extend(ids)
    if len(parameter_ids) != len(set(parameter_ids)):
        raise ValueError("optimizer state contains duplicate parameter ids")
    if sorted(parameter_ids) != list(range(len(parameter_ids))):
        raise ValueError("optimizer state parameter ids must form a canonical range")
    optimizer_state = state_dict.get("state")
    if not isinstance(optimizer_state, Mapping):
        raise ValueError("optimizer checkpoint state must be a mapping")
    if any(parameter_id not in set(parameter_ids) for parameter_id in optimizer_state):
        raise ValueError("optimizer state contains an unknown parameter id")


def _validate_model_state(model, saved_state) -> None:
    if not isinstance(saved_state, Mapping):
        raise TypeError("checkpoint model state must be a mapping")
    destination = model.state_dict()
    if set(saved_state) != set(destination):
        missing = sorted(set(destination) - set(saved_state))
        unexpected = sorted(set(saved_state) - set(destination))
        raise ValueError(
            f"checkpoint state keys differ; missing={missing}, unexpected={unexpected}"
        )
    for key, expected in destination.items():
        value = saved_state[key]
        if not torch.is_tensor(value) or value.shape != expected.shape:
            shape = None if not torch.is_tensor(value) else tuple(value.shape)
            raise ValueError(
                f"checkpoint state tensor {key!r} has shape {shape}, "
                f"expected {tuple(expected.shape)}"
            )


def _atomic_torch_save(payload: dict[str, object], path: Path) -> None:
    path = path.expanduser()
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_exact_event_point(
    value: object,
    *,
    cfg: ExperimentConfig,
    completed_step: int,
) -> None:
    if not isinstance(value, Mapping):
        raise TypeError("exact checkpoint event_point must be a mapping")
    periodic_due = (
        completed_step > 0
        and cfg.validation.frequency > 0
        and completed_step % cfg.validation.frequency == 0
    )
    expected = {
        "name": "post_step_pre_final",
        "train_completed": completed_step > 0,
        "periodic_validation_due": periodic_due,
        "periodic_validation_completed": periodic_due,
        "final_validation_completed": False,
    }
    if dict(value) != expected:
        raise ValueError(
            "exact checkpoint event_point differs from the canonical "
            "post-step/pre-final boundary"
        )


def save_checkpoint(
    path: str | Path,
    *,
    model,
    optimizer,
    cfg,
    step: int,
    metrics: dict,
    sampler=None,
    run_spec=None,
    history: Mapping[str, object] | None = None,
    event_point: Mapping[str, object] | None = None,
    checkpoint_reasons: tuple[str, ...] | list[str] = (),
    pde=None,
) -> None:
    cfg_mapping = _cfg_mapping(cfg)
    parsed_cfg = _parse_config(cfg_mapping)
    actual_model_signature = _model_signature(model)
    expected_model_signature = _expected_model_signature(parsed_cfg, pde=pde)
    benchmark_signature = _benchmark_signature(parsed_cfg, pde=pde)
    _assert_matching_signature(
        actual_model_signature,
        expected_model_signature,
        name="save-side model",
    )

    actual_optimizer_signature = None
    optimizer_state = None
    if optimizer is not None:
        actual_optimizer_signature = _optimizer_signature(optimizer, model)
        if actual_optimizer_signature["optimizer_type"] != parsed_cfg.train.optimizer:
            raise ValueError("save-side optimizer type does not match cfg.train.optimizer")
        optimizer_state = optimizer.state_dict()
        _validate_optimizer_state_topology(
            optimizer_state,
            actual_optimizer_signature,
        )

    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint step must be a non-negative integer")
    if step > parsed_cfg.train.steps:
        raise ValueError("checkpoint step cannot exceed cfg.train.steps")
    schedule = [
        {"start_step": change.start_step, "lr": change.lr}
        for change in canonical_lr_schedule(parsed_cfg.train)
    ]
    expected_lr = lr_for_step(parsed_cfg.train, max(1, step))
    current_lr = (
        optimizer_learning_rate(optimizer) if optimizer is not None else expected_lr
    )
    if current_lr != expected_lr:
        raise ValueError(
            f"save-side optimizer lr {current_lr} does not match schedule {expected_lr} "
            f"at completed step {step}"
        )

    run_spec_mapping = (
        run_spec.to_dict() if hasattr(run_spec, "to_dict") else copy.deepcopy(run_spec)
    )
    complete_execution_state = all(
        value is not None
        for value in (
            optimizer_state,
            sampler,
            run_spec_mapping,
            history,
            event_point,
        )
    )
    rng_state = capture_training_rng_state(sampler) if sampler is not None else None
    default_event_point = {
        "name": "post_step_pre_final",
        "train_completed": step > 0,
        "periodic_validation_due": False,
        "periodic_validation_completed": False,
        "final_validation_completed": False,
    }
    payload: dict[str, object] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer_state,
        "cfg": cfg_mapping,
        "step": int(step),
        "completed_step": int(step),
        "metrics": dict(metrics),
        "model_signature": actual_model_signature,
        "optimizer_signature": actual_optimizer_signature,
        "benchmark_signature": benchmark_signature,
        "canonical_lr_schedule": schedule,
        "current_lr": current_lr,
        "rng_state": rng_state,
        "history": copy.deepcopy(dict(history)) if history is not None else None,
        "event_point": copy.deepcopy(
            dict(event_point) if event_point is not None else default_event_point
        ),
        "checkpoint_reasons": [str(reason) for reason in checkpoint_reasons],
        "run_spec": run_spec_mapping,
        "resume_fidelity": "exact" if complete_execution_state else "evaluation_only",
    }
    _atomic_torch_save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    *,
    model,
    cfg,
    optimizer=None,
    map_location=None,
    pde=None,
) -> dict:
    payload = load_checkpoint_payload(path, map_location=map_location)
    if payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "unsupported checkpoint_schema_version: "
            f"{payload.get('checkpoint_schema_version')!r}"
        )
    required_execution_keys = {
        "completed_step",
        "canonical_lr_schedule",
        "current_lr",
        "rng_state",
        "history",
        "event_point",
        "checkpoint_reasons",
        "run_spec",
        "resume_fidelity",
        "model_signature",
        "benchmark_signature",
    }
    missing = sorted(required_execution_keys - set(payload))
    if missing:
        raise ValueError(
            "checkpoint is missing current execution state: " + ", ".join(missing)
        )
    parsed_cfg = _parse_config(payload.get("cfg"))
    destination_cfg = _parse_config(_cfg_mapping(cfg))
    verification_cfg = copy.deepcopy(parsed_cfg)
    if destination_cfg.pde.case_file is not None:
        verification_cfg.pde.case_file = destination_cfg.pde.case_file
        verification_cfg.pde.case_seed = None
        verification_cfg.pde.num_modes = None
        verification_cfg.pde.phase_min_abs_sin = None
    completed_step = payload["completed_step"]
    if (
        isinstance(completed_step, bool)
        or not isinstance(completed_step, int)
        or completed_step < 0
        or completed_step > parsed_cfg.train.steps
        or completed_step != payload.get("step")
    ):
        raise ValueError("completed_step is invalid or differs from step")
    expected_schedule = [
        {"start_step": change.start_step, "lr": change.lr}
        for change in canonical_lr_schedule(parsed_cfg.train)
    ]
    if payload["canonical_lr_schedule"] != expected_schedule:
        raise ValueError("checkpoint LR schedule differs from checkpoint cfg")
    expected_current_lr = lr_for_step(parsed_cfg.train, max(1, completed_step))
    if payload["current_lr"] != expected_current_lr:
        raise ValueError("checkpoint current_lr differs from its canonical schedule")
    fidelity = payload["resume_fidelity"]
    if fidelity not in {"exact", "evaluation_only"}:
        raise ValueError("unsupported checkpoint resume_fidelity")
    reasons = payload["checkpoint_reasons"]
    if not isinstance(reasons, list) or any(
        not isinstance(reason, str) for reason in reasons
    ):
        raise TypeError("checkpoint_reasons must be a list of strings")
    if fidelity == "exact":
        if any(
            not isinstance(payload[key], Mapping)
            for key in ("optimizer", "rng_state", "history", "run_spec")
        ):
            raise ValueError("exact checkpoint is missing restorable execution state")
        _validate_exact_event_point(
            payload["event_point"],
            cfg=parsed_cfg,
            completed_step=completed_step,
        )

    destination_model_signature = _model_signature(model)
    _assert_matching_signature(
        destination_model_signature,
        _expected_model_signature(destination_cfg, pde=pde),
        name="destination model/config",
    )

    saved_benchmark_signature = payload.get("benchmark_signature")
    if not isinstance(saved_benchmark_signature, Mapping):
        raise TypeError("checkpoint benchmark_signature must be a mapping")
    _assert_matching_signature(
        saved_benchmark_signature,
        _benchmark_signature(verification_cfg, pde=pde),
        name="checkpoint benchmark/config",
    )
    _assert_matching_signature(
        saved_benchmark_signature,
        _benchmark_signature(destination_cfg, pde=pde),
        name="destination benchmark",
    )

    saved_model_signature = payload["model_signature"]
    if not isinstance(saved_model_signature, Mapping):
        raise TypeError("checkpoint model_signature must be a mapping")
    _assert_matching_signature(
        saved_model_signature,
        _expected_model_signature(verification_cfg, pde=pde),
        name="checkpoint model/config",
    )
    _assert_matching_signature(
        saved_model_signature,
        destination_model_signature,
        name="destination model",
    )

    saved_optimizer_state = payload.get("optimizer")
    if isinstance(saved_optimizer_state, Mapping):
        groups = saved_optimizer_state.get("param_groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("checkpoint optimizer state has no parameter groups")
        saved_lrs = {float(group.get("lr")) for group in groups if isinstance(group, Mapping)}
        if saved_lrs != {float(payload["current_lr"])}:
            raise ValueError("checkpoint optimizer LR differs from current_lr")
    if optimizer is not None:
        if not isinstance(saved_optimizer_state, Mapping):
            raise ValueError("checkpoint does not contain a restorable optimizer state")
        destination_optimizer_signature = _optimizer_signature(optimizer, model)
        saved_optimizer_signature = payload.get("optimizer_signature")
        if not isinstance(saved_optimizer_signature, Mapping):
            raise TypeError("checkpoint optimizer_signature must be a mapping")
        if saved_optimizer_signature.get("optimizer_type") != parsed_cfg.train.optimizer:
            raise ValueError("checkpoint optimizer type does not match checkpoint cfg")
        _validate_optimizer_state_topology(
            saved_optimizer_state,
            saved_optimizer_signature,
        )
        if destination_optimizer_signature.get("optimizer_type") != destination_cfg.train.optimizer:
            raise ValueError(
                "destination optimizer type does not match destination cfg"
            )
        _assert_matching_signature(
            saved_optimizer_signature,
            destination_optimizer_signature,
            name="destination optimizer",
        )

    _validate_model_state(model, payload.get("model"))
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(saved_optimizer_state)
    return payload


__all__ = [
    "BENCHMARK_SIGNATURE_VERSION",
    "CHECKPOINT_SCHEMA_VERSION",
    "MODEL_SIGNATURE_VERSION",
    "OPTIMIZER_SIGNATURE_VERSION",
    "load_checkpoint",
    "load_checkpoint_payload",
    "save_checkpoint",
]

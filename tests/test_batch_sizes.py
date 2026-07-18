import pytest
import torch

from neural_j.sampler.config import (
    effective_train_batch_sizes,
    effective_val_batch_sizes,
    microbatch_sizes,
)
from neural_j.trainer.config import SolverConfig
from neural_j.trainer.experiment import validate_solver_config
from neural_j.trainer.logging import runtime_log_fields
from tests.config_factory import make_config


def cpu_config() -> SolverConfig:
    cfg = make_config()
    cfg.runtime.device = "cpu"
    return cfg


def test_effective_batch_sizes_use_global_defaults_when_device_is_none():
    cfg = cpu_config()
    cfg.sampler.global_batch_size = 10
    cfg.sampler.device_batch_size = None
    cfg.sampler.val_global_batch_size = 13
    cfg.sampler.val_device_batch_size = None

    assert effective_train_batch_sizes(cfg.sampler) == (10, 10)
    assert effective_val_batch_sizes(cfg.sampler) == (13, 13)


def test_effective_batch_sizes_cap_requested_device_size_at_global_size():
    cfg = cpu_config()
    cfg.sampler.global_batch_size = 10
    cfg.sampler.device_batch_size = 20
    cfg.sampler.val_global_batch_size = 13
    cfg.sampler.val_device_batch_size = 4

    assert effective_train_batch_sizes(cfg.sampler) == (10, 10)
    assert effective_val_batch_sizes(cfg.sampler) == (13, 4)


@pytest.mark.parametrize(
    ("field", "value", "helper"),
    [
        ("global_batch_size", 0, effective_train_batch_sizes),
        ("global_batch_size", -1, effective_train_batch_sizes),
        ("device_batch_size", 0, effective_train_batch_sizes),
        ("device_batch_size", -1, effective_train_batch_sizes),
        ("val_global_batch_size", 0, effective_val_batch_sizes),
        ("val_global_batch_size", -1, effective_val_batch_sizes),
        ("val_device_batch_size", 0, effective_val_batch_sizes),
        ("val_device_batch_size", -1, effective_val_batch_sizes),
    ],
)
def test_effective_batch_sizes_reject_nonpositive_values(field, value, helper):
    cfg = cpu_config()
    setattr(cfg.sampler, field, value)

    with pytest.raises(ValueError, match="positive"):
        helper(cfg.sampler)
    with pytest.raises(ValueError, match="positive"):
        validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("global_size", "device_size", "expected"),
    [
        (10, 4, [4, 4, 2]),
        (8, 4, [4, 4]),
        (3, 8, [3]),
        (1, 1, [1]),
    ],
)
def test_microbatch_sizes_cover_global_batch_exactly(global_size, device_size, expected):
    sizes = microbatch_sizes(global_size, device_size)

    assert sizes == expected
    assert sum(sizes) == global_size


@pytest.mark.parametrize(("global_size", "device_size"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_microbatch_sizes_reject_nonpositive_values(global_size, device_size):
    with pytest.raises(ValueError, match="positive"):
        microbatch_sizes(global_size, device_size)


def test_runtime_log_uses_effective_new_batch_fields_and_drops_old_fields():
    cfg = cpu_config()
    cfg.sampler.global_batch_size = 10
    cfg.sampler.device_batch_size = 20
    cfg.sampler.val_global_batch_size = 13
    cfg.sampler.val_device_batch_size = 4
    fields = runtime_log_fields(cfg, torch.device("cpu"))

    assert fields["config/global_batch_size"] == 10
    assert fields["config/device_batch_size"] == 10
    assert fields["config/val_global_batch_size"] == 13
    assert fields["config/val_device_batch_size"] == 4
    assert fields["config/validation_frequency"] == cfg.validation.frequency
    assert fields["config/include_full_hessian_final"] is False
    assert fields["config/time_block_size"] is None
    assert fields["config/time_layer_layout"] == "batched"
    assert fields["config/initial_layer_mode"] == "fixed_jet"
    assert "config/B" not in fields
    assert "config/B_val" not in fields
    assert "config/batch_chunk" not in fields
    assert "config/streaming_backward" not in fields

from copy import deepcopy
from pathlib import Path

import pytest

from neural_j.config.load import (
    experiment_config_from_mapping,
    load_experiment_config,
)
from neural_j.config.schema import ExperimentConfig


DEFAULT_CONFIG_PATH = Path(__file__).parents[1] / "neural_j" / "config" / "defaults.yaml"


def default_mapping() -> dict[str, object]:
    return ExperimentConfig().to_dict()


def test_default_yaml_loads_strictly_without_environment_validation():
    cfg = load_experiment_config(DEFAULT_CONFIG_PATH)

    assert cfg.runtime.device == "cuda"
    assert cfg.runtime.dtype == "float32"
    assert cfg.sampler.global_batch_size == 64
    assert cfg.sampler.device_batch_size is None
    assert cfg.sampler.val_global_batch_size == 1024
    assert cfg.sampler.val_device_batch_size is None
    assert cfg.model.time_layer_layout == "batched"
    assert cfg.model.initial_layer_mode == "fixed_jet"
    assert cfg.model.space_time_ansatz == "plain"
    assert cfg.derivative.time_block_size is None
    assert cfg.validation.frequency == 100
    assert cfg.validation.include_full_hessian_final is False
    assert cfg.train.lr_schedule == []
    assert cfg.pde.diagonal_abs_coefficient == 0.25
    assert cfg.unsafe.allow_elu is False
    assert cfg.unsafe.allow_relu is False


@pytest.mark.parametrize("section", list(default_mapping()))
def test_missing_root_sections_are_rejected_with_complete_paths(section):
    raw = default_mapping()
    del raw[section]

    with pytest.raises(
        ValueError,
        match=rf"missing required configuration field: {section}\b",
    ):
        experiment_config_from_mapping(raw)


def test_direct_dataclass_construction_still_uses_schema_defaults():
    assert ExperimentConfig().validation.frequency == 100
    assert ExperimentConfig().runtime.dtype == "float32"
    assert ExperimentConfig().model.space_time_ansatz == "plain"
    assert ExperimentConfig().train.lr_schedule == []


@pytest.mark.parametrize(
    ("section", "field"),
    [
        (section, field)
        for section, section_values in default_mapping().items()
        for field in section_values
    ],
)
def test_missing_nested_fields_are_rejected_with_complete_paths(section, field):
    raw = default_mapping()
    del raw[section][field]
    complete_path = f"{section}.{field}"
    escaped_path = complete_path.replace(".", r"\.")

    with pytest.raises(
        ValueError,
        match=rf"missing required configuration field: {escaped_path}",
    ):
        experiment_config_from_mapping(raw)


@pytest.mark.parametrize(
    "section",
    [
        "pde",
        "grid",
        "sampler",
        "model",
        "derivative",
        "loss",
        "train",
        "validation",
        "runtime",
        "unsafe",
    ],
)
def test_unknown_nested_keys_report_the_complete_path(section):
    raw = default_mapping()
    raw[section]["unexpected"] = 1

    with pytest.raises(ValueError, match=rf"\b{section}\.unexpected\b"):
        experiment_config_from_mapping(raw)


def test_unknown_root_key_is_rejected():
    raw = default_mapping()
    raw["unexpected"] = {}

    with pytest.raises(ValueError, match=r"\bunexpected\b"):
        experiment_config_from_mapping(raw)


def test_all_unknown_keys_in_a_section_are_reported_with_complete_paths():
    raw = default_mapping()
    raw["sampler"]["batch_size"] = 4
    raw["sampler"]["other"] = 5

    with pytest.raises(ValueError) as exc_info:
        experiment_config_from_mapping(raw)

    message = str(exc_info.value)
    assert "sampler.batch_size" in message
    assert "sampler.other" in message


def test_root_and_section_values_must_be_mappings():
    with pytest.raises(TypeError, match=r"<root>.*mapping.*list"):
        experiment_config_from_mapping([])

    raw = default_mapping()
    raw["sampler"] = []
    with pytest.raises(TypeError, match=r"sampler.*mapping.*list"):
        experiment_config_from_mapping(raw)


@pytest.mark.parametrize(
    ("path", "value", "expected_path"),
    [
        (("pde", "d"), True, "pde.d"),
        (("pde", "T"), "1.0", "pde.T"),
        (("pde", "diagonal_abs_coefficient"), True, "pde.diagonal_abs_coefficient"),
        (("pde", "x0"), [0.0, "bad"], r"pde.x0\[1\]"),
        (("sampler", "device_batch_size"), True, "sampler.device_batch_size"),
        (("model", "mode"), "other", "model.mode"),
        (("model", "space_time_ansatz"), "other", "model.space_time_ansatz"),
        (("validation", "include_full_hessian_final"), 1, "validation.include_full_hessian_final"),
        (("runtime", "device"), 1, "runtime.device"),
        (("unsafe", "allow_elu"), 1, "unsafe.allow_elu"),
    ],
)
def test_scalar_and_collection_type_errors_report_complete_paths(path, value, expected_path):
    raw = default_mapping()
    raw[path[0]][path[1]] = value

    with pytest.raises(TypeError, match=expected_path):
        experiment_config_from_mapping(raw)


def test_integer_yaml_numbers_are_accepted_for_float_fields_and_normalized():
    raw = deepcopy(default_mapping())
    raw["pde"]["T"] = 1
    raw["pde"]["diagonal_abs_coefficient"] = 0
    raw["loss"]["lambda_E"] = 0

    cfg = experiment_config_from_mapping(raw)

    assert cfg.pde.T == 1.0
    assert type(cfg.pde.T) is float
    assert cfg.pde.diagonal_abs_coefficient == 0.0
    assert type(cfg.pde.diagonal_abs_coefficient) is float
    assert cfg.loss.lambda_E == 0.0
    assert type(cfg.loss.lambda_E) is float


@pytest.mark.parametrize("field", ["case_seed", "num_modes", "phase_min_abs_sin"])
def test_case_generation_fields_accept_null_at_strict_loading_boundary(field):
    raw = default_mapping()
    raw["pde"][field] = None

    cfg = experiment_config_from_mapping(raw)

    assert getattr(cfg.pde, field) is None


@pytest.mark.parametrize("value", ["directional_projection", "full_gradient"])
def test_driver_z_channel_strictly_accepts_only_none(value):
    raw = default_mapping()
    raw["derivative"]["driver_z_channel"] = value

    with pytest.raises(TypeError, match="derivative.driver_z_channel"):
        experiment_config_from_mapping(raw)

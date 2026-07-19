from copy import deepcopy
import importlib.util
import pytest
import yaml

from d2srm.trainer.config import (
    SolverConfig,
    load_global_config,
    load_solver_config,
    solver_config_from_mapping,
)
from tests.config_factory import DEFAULT_CONFIG_PATH, make_config


def default_mapping() -> dict[str, object]:
    return make_config().to_dict()


def test_global_default_yaml_loads_without_selecting_a_pde():
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = load_global_config(DEFAULT_CONFIG_PATH)

    assert "pde" not in raw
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
    assert cfg.pde is None
    assert cfg.unsafe.allow_elu is False
    assert cfg.unsafe.allow_relu is False


def test_complete_solver_loader_requires_an_explicit_pde_section():
    with pytest.raises(
        ValueError,
        match="missing required configuration field: pde",
    ):
        load_solver_config(DEFAULT_CONFIG_PATH)


def test_removed_packages_and_modules_have_no_compatibility_imports():
    assert importlib.util.find_spec("neural_j") is None
    assert importlib.util.find_spec("d2srm.config") is None
    assert importlib.util.find_spec("d2srm.experiment") is None
    assert importlib.util.find_spec("d2srm._config_io") is None
    assert importlib.util.find_spec("d2srm.time_normalization") is None


@pytest.mark.parametrize("section", list(default_mapping()))
def test_missing_root_sections_are_rejected_with_complete_paths(section):
    raw = default_mapping()
    del raw[section]

    with pytest.raises(
        ValueError,
        match=rf"missing required configuration field: {section}\b",
    ):
        solver_config_from_mapping(raw)


def test_dataclass_construction_does_not_define_a_second_default_source():
    with pytest.raises(TypeError, match="required positional argument"):
        SolverConfig()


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
        solver_config_from_mapping(raw)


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
        solver_config_from_mapping(raw)


def test_unknown_root_key_is_rejected():
    raw = default_mapping()
    raw["unexpected"] = {}

    with pytest.raises(ValueError, match=r"\bunexpected\b"):
        solver_config_from_mapping(raw)


def test_all_unknown_keys_in_a_section_are_reported_with_complete_paths():
    raw = default_mapping()
    raw["sampler"]["batch_size"] = 4
    raw["sampler"]["other"] = 5

    with pytest.raises(ValueError) as exc_info:
        solver_config_from_mapping(raw)

    message = str(exc_info.value)
    assert "sampler.batch_size" in message
    assert "sampler.other" in message


def test_root_and_section_values_must_be_mappings():
    with pytest.raises(TypeError, match=r"<root>.*mapping.*list"):
        solver_config_from_mapping([])

    raw = default_mapping()
    raw["sampler"] = []
    with pytest.raises(TypeError, match=r"sampler.*mapping.*list"):
        solver_config_from_mapping(raw)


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
        solver_config_from_mapping(raw)


def test_integer_yaml_numbers_are_accepted_for_float_fields_and_normalized():
    raw = deepcopy(default_mapping())
    raw["pde"]["T"] = 1
    raw["pde"]["diagonal_abs_coefficient"] = 0
    raw["loss"]["lambda_E"] = 0

    cfg = solver_config_from_mapping(raw)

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

    cfg = solver_config_from_mapping(raw)

    assert getattr(cfg.pde, field) is None


@pytest.mark.parametrize(
    "field",
    ["driver_z_channel", "driver_hessian_channel", "loss_trace_channel"],
)
def test_removed_driver_selector_fields_are_rejected(field):
    raw = default_mapping()
    raw["derivative"][field] = "obsolete"

    with pytest.raises(ValueError, match=rf"derivative\.{field}"):
        solver_config_from_mapping(raw)

import pytest
import torch

from d2srm.trainer.config import SolverConfig
from d2srm.trainer.config import resolve_device
from d2srm.trainer.experiment import validate_solver_config
from d2srm.trainer.logging import runtime_log_fields
from d2srm.pde.g_brownian.config import build_g_brownian_pde
from tests.config_factory import make_config
from d2srm.derivative_backend.outputs import DerivativeBundle
from d2srm.residual.terminal_mode import terminal_loss
from d2srm.pde.g_brownian import GBrownianPDE, GBrownianSolutionOracle
from d2srm.model.space_time import SpaceTimeModel
from d2srm.sampler.brownian import BrownianSampler


def cpu_config(**overrides):
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.pde.d = 3
    cfg.grid.N = 2
    cfg.sampler.global_batch_size = 4
    cfg.sampler.val_global_batch_size = 4
    for key, value in overrides.items():
        target = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)
    return cfg


def test_runtime_device_contract_default_cuda_and_cpu_override(monkeypatch):
    cfg = make_config()
    assert cfg.runtime.device == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    validate_solver_config(cfg)
    assert resolve_device(cfg.runtime) == torch.device("cuda:2")

    cfg.runtime.device = "cpu"
    validate_solver_config(cfg)
    assert resolve_device(cfg.runtime).type == "cpu"


def test_cuda_request_fails_fast_when_cuda_is_unavailable(monkeypatch):
    cfg = make_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match=r"torch\.cuda\.is_available"):
        resolve_device(cfg.runtime)
    with pytest.raises(ValueError, match=r"torch\.cuda\.is_available"):
        validate_solver_config(cfg)


@pytest.mark.parametrize("frequency", [0, 1, 100])
def test_validation_frequency_accepts_zero_and_positive_values(frequency):
    cfg = cpu_config()
    cfg.validation.frequency = frequency
    validate_solver_config(cfg)


def test_validation_frequency_rejects_negative_values():
    cfg = cpu_config()
    cfg.validation.frequency = -1

    with pytest.raises(ValueError, match="validation.frequency"):
        validate_solver_config(cfg)


def test_time_block_and_model_layout_fields_are_validated():
    cfg = cpu_config()
    cfg.derivative.time_block_size = 0
    with pytest.raises(ValueError, match="time_block_size"):
        validate_solver_config(cfg)

    cfg = cpu_config()
    cfg.model.time_layer_layout = "module_list"
    with pytest.raises(ValueError, match="time_layer_layout"):
        validate_solver_config(cfg)

    cfg = cpu_config()
    cfg.model.initial_layer_mode = "bad"
    with pytest.raises(ValueError, match="initial_layer_mode"):
        validate_solver_config(cfg)


def test_derivative_backend_is_validated():
    cfg = cpu_config()
    cfg.derivative.backend = "bad_backend"
    with pytest.raises(ValueError, match="backend"):
        validate_solver_config(cfg)


def test_amp_is_unconditionally_rejected():
    cfg = cpu_config()
    cfg.runtime.amp = True

    with pytest.raises(ValueError, match=r"runtime\.amp=true is not supported"):
        validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("activation", "canonical"),
    [
        ("centered_softplus", "centered_softplus"),
        ("csp", "centered_softplus"),
        ("softplus", "centered_softplus"),
        ("silu", "silu"),
        ("swish", "silu"),
        ("tanh", "tanh"),
    ],
)
def test_activation_validation_accepts_supported_names_and_aliases(
    activation, canonical
):
    cfg = cpu_config()
    cfg.model.activation = activation

    validate_solver_config(cfg)

    assert runtime_log_fields(cfg, torch.device("cpu"))["config/activation"] == canonical


def test_invalid_activation_fails_before_device_resolution(monkeypatch):
    cfg = make_config()
    cfg.model.activation = "not-an-activation"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="Unsupported activation"):
        validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("activation", "gate"),
    [("elu", "allow_elu"), ("relu", "allow_relu")],
)
def test_nonsmooth_activation_requires_explicit_unsafe_gate(activation, gate):
    cfg = cpu_config()
    cfg.model.activation = activation

    with pytest.raises(ValueError, match=rf"(?i){activation}"):
        validate_solver_config(cfg)

    setattr(cfg.unsafe, gate, True)
    validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("case_seed", None, "pde.case_seed"),
        ("num_modes", None, "pde.num_modes"),
        ("num_modes", 0, "pde.num_modes"),
        ("num_modes", -1, "pde.num_modes"),
        ("phase_min_abs_sin", None, "pde.phase_min_abs_sin"),
        ("phase_min_abs_sin", -0.1, "pde.phase_min_abs_sin"),
        ("phase_min_abs_sin", 1.0, "pde.phase_min_abs_sin"),
        ("phase_min_abs_sin", float("nan"), "pde.phase_min_abs_sin"),
        ("phase_min_abs_sin", float("inf"), "pde.phase_min_abs_sin"),
    ],
)
def test_generated_case_contract_rejects_missing_or_invalid_fields(
    field, value, message
):
    cfg = cpu_config()
    setattr(cfg.pde, field, value)

    with pytest.raises(ValueError, match=message):
        validate_solver_config(cfg)


def test_generated_case_contract_accepts_zero_phase_threshold():
    cfg = cpu_config()
    cfg.pde.phase_min_abs_sin = 0.0

    validate_solver_config(cfg)


def test_case_file_contract_requires_all_generation_fields_to_be_null():
    cfg = cpu_config()
    cfg.pde.case_file = "case.json"

    with pytest.raises(ValueError, match="case generation fields must be null") as exc_info:
        validate_solver_config(cfg)
    assert "pde.case_seed" in str(exc_info.value)
    assert "pde.num_modes" in str(exc_info.value)
    assert "pde.phase_min_abs_sin" in str(exc_info.value)

    cfg.pde.case_seed = None
    cfg.pde.num_modes = None
    cfg.pde.phase_min_abs_sin = None
    validate_solver_config(cfg)


@pytest.mark.parametrize("value", [0.0, 0.25, 0.5 - 1e-12])
def test_diagonal_abs_coefficient_accepts_valid_range(value):
    cfg = cpu_config()
    cfg.pde.diagonal_abs_coefficient = value

    validate_solver_config(cfg)


@pytest.mark.parametrize(
    "value",
    [True, "0.25", -1e-12, 0.5, float("nan"), float("inf"), -float("inf")],
)
def test_diagonal_abs_coefficient_rejects_invalid_values_before_device_resolution(
    value, monkeypatch
):
    cfg = make_config()
    cfg.pde.diagonal_abs_coefficient = value
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="pde.diagonal_abs_coefficient"):
        validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pde.T", float("nan")),
        ("pde.T", float("inf")),
        ("pde.x0", float("nan")),
        ("pde.x0", [0.0, float("inf"), 0.0]),
        ("train.grad_clip", float("nan")),
        ("train.grad_clip", float("inf")),
    ],
)
def test_continuous_config_fields_reject_non_finite_values(field, value):
    cfg = cpu_config()
    target = cfg
    parts = field.split(".")
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)

    with pytest.raises(ValueError, match=field.replace(".", r"\.")):
        validate_solver_config(cfg)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["lambda_E", "lambda_G"])
def test_network_terminal_weights_reject_non_finite_values(field, value):
    cfg = cpu_config()
    cfg.model.mode = "space_time"
    cfg.loss.terminal_mode = "network_terminal"
    cfg.loss.lambda_E = 1.0
    cfg.loss.lambda_G = 1.0
    setattr(cfg.loss, field, value)

    with pytest.raises(ValueError, match=rf"loss\.{field}"):
        validate_solver_config(cfg)


def test_runtime_metadata_records_new_config_contract():
    cfg = cpu_config()
    cfg.model.activation = "swish"
    cfg.runtime.log_peak_memory = False
    pde = build_g_brownian_pde(
        cfg.pde,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    fields = runtime_log_fields(cfg, torch.device("cpu"), pde=pde)

    assert "config/driver_z_channel" not in fields
    assert "config/driver_hessian_channel" not in fields
    assert fields["config/effective_derivative_hessian_channel"] == "diagonal"
    assert fields["config/log_peak_memory"] is False
    assert fields["config/activation"] == "silu"
    assert fields["config/unsafe_allow_elu"] is False
    assert fields["config/unsafe_allow_relu"] is False
    assert fields["config/case_phase_min_abs_sin"] == 0.1
    assert fields["config/diagonal_abs_coefficient"] == 0.25


def test_terminal_mode_validation_contracts():
    cfg = cpu_config()
    cfg.model.mode = "time_layers"
    cfg.loss.terminal_mode = "network_terminal"
    cfg.loss.lambda_E = 1.0
    cfg.loss.lambda_G = 1.0
    with pytest.raises(ValueError):
        validate_solver_config(cfg)

    cfg = cpu_config()
    cfg.model.mode = "space_time"
    cfg.loss.terminal_mode = "network_terminal"
    cfg.loss.lambda_E = 1.0
    cfg.loss.lambda_G = 0.0
    with pytest.raises(ValueError):
        validate_solver_config(cfg)

    cfg.loss.lambda_G = 1.0
    validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("model_mode", "ansatz", "terminal_mode", "lambda_E", "lambda_G"),
    [
        ("time_layers", "plain", "exact_terminal", 0.0, 0.0),
        ("space_time", "plain", "exact_terminal", 0.0, 0.0),
        ("space_time", "plain", "network_terminal", 1.0, 2.0),
        ("space_time", "hard_terminal", "exact_terminal", 0.0, 0.0),
    ],
)
def test_model_ansatz_terminal_contract_accepts_only_supported_rows(
    model_mode,
    ansatz,
    terminal_mode,
    lambda_E,
    lambda_G,
):
    cfg = cpu_config()
    cfg.model.mode = model_mode
    cfg.model.space_time_ansatz = ansatz
    cfg.loss.terminal_mode = terminal_mode
    cfg.loss.lambda_E = lambda_E
    cfg.loss.lambda_G = lambda_G

    validate_solver_config(cfg)


@pytest.mark.parametrize(
    ("model_mode", "ansatz", "terminal_mode", "lambda_E", "lambda_G"),
    [
        ("time_layers", "hard_terminal", "exact_terminal", 0.0, 0.0),
        ("space_time", "hard_terminal", "network_terminal", 1.0, 1.0),
        ("space_time", "plain", "network_terminal", 0.0, 1.0),
        ("space_time", "plain", "exact_terminal", 1.0, 0.0),
        ("space_time", "invalid", "exact_terminal", 0.0, 0.0),
    ],
)
def test_model_ansatz_terminal_contract_rejects_other_rows(
    model_mode,
    ansatz,
    terminal_mode,
    lambda_E,
    lambda_G,
):
    cfg = cpu_config()
    cfg.model.mode = model_mode
    cfg.model.space_time_ansatz = ansatz
    cfg.loss.terminal_mode = terminal_mode
    cfg.loss.lambda_E = lambda_E
    cfg.loss.lambda_G = lambda_G

    with pytest.raises(ValueError):
        validate_solver_config(cfg)


def test_g_brownian_nonlinearity_uses_sum_abs_diag_not_abs_trace(monkeypatch):
    diag = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64)
    bundle = DerivativeBundle(
        y=torch.zeros(1, dtype=torch.float64),
        grad_x=None,
        d1_delta=None,
        d2_delta=None,
        diag_hessian=diag,
        trace=diag.sum(dim=-1),
    )
    x = torch.zeros(1, 3, dtype=torch.float64)
    pde = build_g_brownian_pde(
        cpu_config().pde,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    monkeypatch.setattr(
        pde,
        "source",
        lambda t, points: points.new_zeros(points.shape[0]),
    )
    value = pde.nonlinearity(0.0, x, bundle.y, bundle)
    assert torch.allclose(value, torch.tensor([1.5], dtype=torch.float64))
    assert not torch.allclose(value, torch.tensor([0.5], dtype=torch.float64))


def test_g_brownian_case_seed_is_invariant_to_runtime_dtype():
    cfg = cpu_config()
    benchmark64 = build_g_brownian_pde(
        cfg.pde,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    benchmark32 = build_g_brownian_pde(
        cfg.pde,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert benchmark32.x0.dtype == torch.float32
    assert benchmark32.case.w.dtype == torch.float32
    assert torch.equal(benchmark32.case.w, benchmark64.case.w.float())
    assert torch.equal(benchmark32.case.b, benchmark64.case.b.float())
    assert torch.equal(benchmark32.case.v, benchmark64.case.v.float())


def test_g_brownian_source_reuses_one_phase_evaluation(monkeypatch):
    cfg = cpu_config()
    benchmark = build_g_brownian_pde(
        cfg.pde,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    x = torch.randn(5, cfg.pde.d, dtype=torch.float64)
    t = torch.linspace(0.0, cfg.pde.T, x.shape[0], dtype=torch.float64)
    oracle = GBrownianSolutionOracle(benchmark)
    expected = (
        oracle.exact_dt_u(t, x)
        + 0.5 * oracle.exact_laplacian_u(t, x)
        + 0.25 * oracle.exact_hessian_diag(t, x).abs().sum(dim=-1)
    )
    original_phase = benchmark._phase
    phase_calls = 0

    def recording_phase(t_value, x_value):
        nonlocal phase_calls
        phase_calls += 1
        return original_phase(t_value, x_value)

    monkeypatch.setattr(benchmark, "_phase", recording_phase)
    actual = benchmark.source(t, x)

    torch.testing.assert_close(actual, expected)
    assert phase_calls == 1


def test_network_terminal_loss_has_parameter_gradients():
    dtype = torch.float64
    cfg = cpu_config()
    cfg.model.mode = "space_time"
    cfg.loss.terminal_mode = "network_terminal"
    cfg.loss.lambda_E = 1.0
    cfg.loss.lambda_G = 1.0
    validate_solver_config(cfg)
    benchmark = build_g_brownian_pde(cfg.pde, device=torch.device("cpu"), dtype=dtype)
    sampler = BrownianSampler(
        x0=benchmark.x0,
        T=cfg.pde.T,
        N=cfg.grid.N,
        train_device_batch_size=cfg.sampler.global_batch_size,
        val_device_batch_size=cfg.sampler.val_global_batch_size,
        train_seed=cfg.sampler.train_seed,
        val_seed=cfg.sampler.val_seed,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    model = SpaceTimeModel(d=cfg.pde.d, hidden_layers=1, width=5).to(dtype=dtype)
    batch = sampler.sample_train_batch()
    value_only = terminal_loss(
        model=model,
        pde=benchmark,
        batch=batch,
        terminal_mode="network_terminal",
        lambda_E=1.0,
        lambda_G=0.0,
        training=True,
    )
    value_only.loss.backward()
    assert value_only.value_mse.item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    model.zero_grad(set_to_none=True)
    grad_only = terminal_loss(
        model=model,
        pde=benchmark,
        batch=batch,
        terminal_mode="network_terminal",
        lambda_E=0.0,
        lambda_G=1.0,
        training=True,
    )
    grad_only.loss.backward()
    assert grad_only.grad_mse.item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

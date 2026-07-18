from __future__ import annotations

import copy

import pytest
import torch

from neural_j.pde.g_brownian.case import generate_g_brownian_case
from neural_j.pde.g_brownian import GBrownianPDE
from neural_j.trainer.config import SolverConfig
from neural_j.model.config import build_model
from neural_j.pde.config import build_pde
from tests.config_factory import make_config
from neural_j.model.mlp import canonical_activation_name
from neural_j.model.space_time import (
    HardTerminalSpaceTimeModel,
    SpaceTimeModel,
)
from neural_j.utilities.time_input import broadcast_time_vector


def make_benchmark(
    *,
    d: int = 3,
    T: float = 1.5,
    dtype: torch.dtype = torch.float64,
) -> GBrownianPDE:
    case = generate_g_brownian_case(
        d=d,
        num_modes=2,
        seed=117,
        dtype=dtype,
    )
    return GBrownianPDE(
        d=d,
        T=T,
        x0=torch.zeros(d, dtype=dtype),
        case=case,
    )


def make_hard_model(
    benchmark: GBrownianPDE,
    *,
    hidden_layers: int = 1,
    width: int = 4,
) -> HardTerminalSpaceTimeModel:
    free_network = SpaceTimeModel(
        d=benchmark.d,
        hidden_layers=hidden_layers,
        width=width,
    ).to(device=benchmark.x0.device, dtype=benchmark.x0.dtype)
    return HardTerminalSpaceTimeModel(
        free_network=free_network,
        T=benchmark.T,
        terminal_condition=benchmark.terminal_condition(),
    )


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("centered_softplus", "centered_softplus"),
        ("CSP", "centered_softplus"),
        ("softplus", "centered_softplus"),
        ("silu", "silu"),
        ("SWISH", "silu"),
        ("tanh", "tanh"),
    ],
)
def test_activation_aliases_have_stable_canonical_identity(alias, canonical):
    assert canonical_activation_name(alias) == canonical


def test_plain_space_time_refactor_preserves_fixed_seed_output_state_and_gradients():
    torch.manual_seed(314159)
    model = SpaceTimeModel(
        d=2,
        hidden_layers=1,
        width=3,
        activation="centered_softplus",
    ).to(dtype=torch.float64)
    x = torch.tensor(
        [[0.2, -0.4], [1.1, 0.3], [-0.7, 0.8]],
        dtype=torch.float64,
    )
    t = torch.tensor([0.0, 0.25, 0.9], dtype=torch.float64)

    actual = model.value_at(t, x)
    torch.testing.assert_close(actual, model.network_value_at(t, x), rtol=0, atol=0)
    torch.testing.assert_close(
        actual,
        torch.tensor(
            [0.39945749182818047, 0.46120926620009545, 0.5525837636269831],
            dtype=torch.float64,
        ),
        rtol=1e-14,
        atol=1e-14,
    )
    assert list(model.state_dict()) == [
        "net.net.0.weight",
        "net.net.0.bias",
        "net.net.2.weight",
        "net.net.2.bias",
    ]

    weights = torch.tensor([0.5, -1.25, 2.0], dtype=torch.float64)
    (actual * weights).sum().backward()
    expected_gradients = [
        [-0.11764414484399031, 0.40697821481094326, -0.043202975513793845,
         0.18998320327502072, -0.3267192930561762, 0.1356549360297147,
         -0.24010222000824108, 0.3353163681860965, -0.17844214065416586],
        [-0.04615332737257405, 0.15968969187706786, -0.2400682898658724],
        [-0.8310361879083319, 0.263942048029769, 0.6113372788360606],
        [1.25],
    ]
    for parameter, expected in zip(model.parameters(), expected_gradients):
        torch.testing.assert_close(
            parameter.grad.reshape(-1),
            torch.tensor(expected, dtype=torch.float64),
            rtol=1e-13,
            atol=1e-13,
        )


@pytest.mark.parametrize(
    "time_value",
    [
        0.3,
        torch.tensor(0.3, dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
        torch.full((4,), 0.3, dtype=torch.float64),
        torch.full((4, 1), 0.3, dtype=torch.float64),
    ],
)
def test_hard_model_time_broadcasting_always_returns_batch_vector(time_value):
    benchmark = make_benchmark(d=3)
    model = make_hard_model(benchmark)
    x = torch.randn(4, 3, dtype=torch.float64)

    actual = model.value_at(time_value, x)
    expected = model.value_at(0.3, x)

    assert actual.shape == (4,)
    torch.testing.assert_close(actual, expected)


def test_time_input_broadcasting_detaches_time_and_rejects_invalid_shapes():
    x = torch.zeros(4, 3, dtype=torch.float64)
    t = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64, requires_grad=True)

    normalized = broadcast_time_vector(t, x, detach=True)

    assert normalized.shape == (4,)
    assert not normalized.requires_grad
    assert normalized.grad_fn is None
    for invalid in (
        torch.zeros(2, dtype=torch.float64),
        torch.zeros(1, 1, dtype=torch.float64),
        torch.zeros(4, 2, dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="Cannot broadcast"):
            broadcast_time_vector(invalid, x, detach=True)


def test_hard_model_matches_network_at_zero_and_terminal_at_T():
    benchmark = make_benchmark(d=3, T=1.7)
    model = make_hard_model(benchmark)
    x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)

    torch.testing.assert_close(
        model.value_at(0.0, x),
        model.network_value_at(0.0, x),
        rtol=0,
        atol=0,
    )
    terminal = model.terminal_condition.terminal_value(x)
    torch.testing.assert_close(model.value_at(benchmark.T, x), terminal)

    terminal_gradient = torch.autograd.grad(terminal.sum(), x, create_graph=True)[0]
    terminal_trace = sum(
        torch.autograd.grad(
            terminal_gradient[:, coordinate].sum(),
            x,
            retain_graph=True,
        )[0][:, coordinate]
        for coordinate in range(benchmark.d)
    )
    hard_gradient = torch.autograd.grad(
        model.value_at(benchmark.T, x).sum(), x, create_graph=True
    )[0]
    hard_trace = sum(
        torch.autograd.grad(
            hard_gradient[:, coordinate].sum(),
            x,
            retain_graph=True,
        )[0][:, coordinate]
        for coordinate in range(benchmark.d)
    )
    torch.testing.assert_close(hard_gradient, terminal_gradient)
    torch.testing.assert_close(hard_trace, terminal_trace)


def test_hard_model_rejects_invalid_T_and_provider_metadata():
    benchmark = make_benchmark(d=3, T=1.5)
    free = SpaceTimeModel(d=3, hidden_layers=1, width=4).to(dtype=torch.float64)

    with pytest.raises(ValueError, match="T must be positive"):
        HardTerminalSpaceTimeModel(
            free_network=copy.deepcopy(free),
            T=0.0,
            terminal_condition=benchmark.terminal_condition(),
        )
    with pytest.raises(ValueError, match="T must match"):
        HardTerminalSpaceTimeModel(
            free_network=copy.deepcopy(free),
            T=1.0,
            terminal_condition=benchmark.terminal_condition(),
        )

    other_dimension = make_benchmark(d=2, T=1.5)
    with pytest.raises(ValueError, match="d must match"):
        HardTerminalSpaceTimeModel(
            free_network=copy.deepcopy(free),
            T=1.5,
            terminal_condition=other_dimension.terminal_condition(),
        )

    mismatched_dtype = benchmark.terminal_condition().to(dtype=torch.float32)
    with pytest.raises(ValueError, match="device and dtype"):
        HardTerminalSpaceTimeModel(
            free_network=copy.deepcopy(free),
            T=1.5,
            terminal_condition=mismatched_dtype,
        )


def test_hard_provider_buffers_migrate_without_entering_state_dict():
    benchmark = make_benchmark(d=3)
    model = make_hard_model(benchmark)
    fingerprint = model.case_fingerprint

    assert list(model.state_dict()) == [
        "net.net.0.weight",
        "net.net.0.bias",
        "net.net.2.weight",
        "net.net.2.bias",
    ]
    assert model.terminal_condition.state_dict() == {}

    model.to(dtype=torch.float32)

    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(buffer.dtype == torch.float32 for buffer in model.terminal_condition.buffers())
    assert model.case_fingerprint == fingerprint
    assert model.terminal_condition.case_fingerprint == fingerprint


def test_hard_provider_rejects_in_place_case_buffer_mutation():
    benchmark = make_benchmark(d=3)
    model = make_hard_model(benchmark)
    x = torch.randn(2, 3, dtype=torch.float64)

    with torch.no_grad():
        model.terminal_condition.w.add_(1.0)

    with pytest.raises(RuntimeError, match="case buffer 'w' was mutated in place"):
        model.value_at(0.5, x)


def test_registry_hard_model_uses_plain_cpu_initialization_before_binding_provider():
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float64"
    cfg.pde.d = 3
    cfg.pde.T = 1.25
    cfg.model.mode = "space_time"
    cfg.model.hidden_layers = 2
    cfg.model.width = 5
    cfg.model.space_time_ansatz = "hard_terminal"
    benchmark = build_pde(
        cfg.pde,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    torch.manual_seed(991)
    hard = build_model(cfg.model, pde=benchmark, grid_steps=cfg.grid.N)
    cfg.model.space_time_ansatz = "plain"
    torch.manual_seed(991)
    plain = build_model(
        cfg.model,
        pde=benchmark,
        grid_steps=cfg.grid.N,
    ).to(dtype=torch.float64)

    assert isinstance(hard, HardTerminalSpaceTimeModel)
    assert hard.case_fingerprint == benchmark.case_fingerprint
    assert hard.terminal_condition.case_fingerprint == benchmark.case_fingerprint
    assert hard.activation_name == plain.activation_name == "centered_softplus"
    assert hard.state_dict().keys() == plain.state_dict().keys()
    for name, value in plain.state_dict().items():
        torch.testing.assert_close(hard.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_registry_hard_model_binds_cuda_float32_provider_after_cpu_initialization():
    cfg = make_config()
    cfg.pde.d = 2
    cfg.model.mode = "space_time"
    cfg.model.space_time_ansatz = "hard_terminal"
    benchmark = build_pde(
        cfg.pde,
        device=torch.device("cuda"),
        dtype=torch.float32,
    )

    model = build_model(cfg.model, pde=benchmark, grid_steps=cfg.grid.N)

    assert next(model.parameters()).device.type == "cuda"
    assert next(model.parameters()).dtype == torch.float32
    assert all(buffer.device.type == "cuda" for buffer in model.terminal_condition.buffers())
    assert model.case_fingerprint == benchmark.case_fingerprint

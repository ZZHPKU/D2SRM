from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError

import pytest
import torch

from neural_j.pde.g_brownian.case import (
    CASE_SCHEMA_VERSION,
    GBrownianCase,
    generate_g_brownian_case,
    load_case,
    save_case,
)
from neural_j.pde.g_brownian import GBrownianPDE, GBrownianSolutionOracle
from neural_j.pde.g_brownian.derivatives import g_brownian_mode_coefficients
from neural_j.pde.g_brownian.config import GBrownianConfig, build_g_brownian_pde
from neural_j.derivative_backend.outputs import DerivativeBundle


def _benchmark(
    *,
    d: int = 3,
    T: float = 1.25,
    diagonal_abs_coefficient: float = 0.25,
) -> GBrownianPDE:
    case = generate_g_brownian_case(
        d=d,
        num_modes=2,
        seed=19,
        diagonal_abs_coefficient=diagonal_abs_coefficient,
    )
    return GBrownianPDE(
        d=d,
        T=T,
        x0=torch.zeros(d, dtype=torch.float64),
        case=case,
    )


def test_case_fingerprint_is_stable_sensitive_and_device_independent():
    case = generate_g_brownian_case(d=3, num_modes=2, seed=23)
    clone = GBrownianCase(
        w=case.w.clone(),
        b=case.b.clone(),
        v=case.v.clone(),
        diagonal_abs_coefficient=case.diagonal_abs_coefficient,
    )
    changed = GBrownianCase(
        w=case.w.clone(),
        b=case.b.clone(),
        v=case.v.clone(),
    )
    changed.v[0] += 1.0
    changed = GBrownianCase(w=changed.w, b=changed.b, v=changed.v)
    changed_coefficient = GBrownianCase(
        w=case.w.clone(),
        b=case.b.clone(),
        v=case.v.clone(),
        diagonal_abs_coefficient=0.125,
    )

    assert len(case.fingerprint) == 64
    assert clone.fingerprint == case.fingerprint
    assert changed.fingerprint != case.fingerprint
    assert changed_coefficient.fingerprint != case.fingerprint
    assert case.to(device=torch.device("cpu"), dtype=case.w.dtype).fingerprint == case.fingerprint
    assert case.to_log_dict()["case/diagonal_abs_coefficient"] == 0.25


def test_case_coefficient_is_immutable_and_zero_has_one_identity():
    positive_zero = generate_g_brownian_case(
        d=3,
        num_modes=2,
        seed=23,
        diagonal_abs_coefficient=0.0,
    )
    negative_zero = generate_g_brownian_case(
        d=3,
        num_modes=2,
        seed=23,
        diagonal_abs_coefficient=-0.0,
    )

    assert positive_zero.fingerprint == negative_zero.fingerprint
    assert math.copysign(1.0, negative_zero.diagonal_abs_coefficient) == 1.0
    with pytest.raises(FrozenInstanceError):
        negative_zero.diagonal_abs_coefficient = 0.125


def test_versioned_case_round_trip_and_rejects_unversioned_input(tmp_path):
    case = generate_g_brownian_case(
        d=3,
        num_modes=2,
        seed=29,
        diagonal_abs_coefficient=0.125,
    )
    path = tmp_path / "case.json"
    save_case(case, path)

    serialized = json.loads(path.read_text(encoding="utf-8"))
    assert serialized["schema_version"] == CASE_SCHEMA_VERSION
    assert serialized["diagonal_abs_coefficient"] == 0.125
    restored = load_case(path)
    assert restored.fingerprint == case.fingerprint
    assert restored.diagonal_abs_coefficient == 0.125
    torch.testing.assert_close(restored.w, case.w)
    torch.testing.assert_close(restored.b, case.b)
    torch.testing.assert_close(restored.v, case.v)

    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps({key: serialized[key] for key in ("w", "b", "v")}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing schema_version"):
        load_case(legacy_path)


@pytest.mark.parametrize("diagonal_abs_coefficient", [0.25, 0.125])
def test_mode_coefficients_and_all_prepared_channels_match_direct_formulas(
    diagonal_abs_coefficient,
):
    benchmark = _benchmark(
        d=4,
        diagonal_abs_coefficient=diagonal_abs_coefficient,
    )
    oracle = GBrownianSolutionOracle(benchmark)
    P, d = 3, benchmark.d
    x = torch.randn(P, d, dtype=torch.float64)
    t = torch.linspace(0.1, 0.9, P, dtype=torch.float64)
    delta = torch.randn(P, d, dtype=torch.float64)
    case = benchmark.case
    phase = t[:, None] + case.b[None, :] + x @ case.w.T
    expected_a = case.v[None, :] * torch.cos(phase)
    expected_c = -case.v[None, :] * torch.sin(phase)

    coefficients = g_brownian_mode_coefficients(
        t=t,
        x=x,
        w=case.w,
        b=case.b,
        v=case.v,
    )
    torch.testing.assert_close(coefficients.a, expected_a)
    torch.testing.assert_close(coefficients.c, expected_c)

    prepared = oracle.prepare_exact_derivatives(t, x)
    projection = delta @ case.w.T
    expected_diag = expected_c @ case.w.square()
    row_ids = torch.tensor([3, 0], dtype=torch.long)
    torch.testing.assert_close(prepared.value(), -expected_c.sum(dim=-1))
    torch.testing.assert_close(prepared.gradient(), expected_a @ case.w)
    torch.testing.assert_close(
        prepared.directional_gradient(delta),
        (expected_a * projection).sum(dim=-1),
    )
    torch.testing.assert_close(
        prepared.quadratic_directional_hessian(delta),
        (expected_c * projection.square()).sum(dim=-1),
    )
    torch.testing.assert_close(prepared.hessian_diagonal(), expected_diag)
    torch.testing.assert_close(prepared.trace(), expected_diag.sum(dim=-1))
    torch.testing.assert_close(
        prepared.hessian_rows(row_ids),
        prepared.full_hessian()[:, row_ids, :],
    )
    torch.testing.assert_close(prepared.dt(), expected_a.sum(dim=-1))
    torch.testing.assert_close(prepared.laplacian(), expected_diag.sum(dim=-1))
    torch.testing.assert_close(
        prepared.source(),
        prepared.dt()
        + 0.5 * expected_diag.sum(dim=-1)
        + diagonal_abs_coefficient * expected_diag.abs().sum(dim=-1),
    )

    differentiable_t = t.detach().requires_grad_(True)
    differentiable = g_brownian_mode_coefficients(
        t=differentiable_t,
        x=x,
        w=case.w,
        b=case.b,
        v=case.v,
    )
    torch.autograd.grad(differentiable.a.sum(), differentiable_t)


@pytest.mark.parametrize("diagonal_abs_coefficient", [0.25, 0.125])
def test_manufactured_solution_satisfies_matching_pde(
    diagonal_abs_coefficient,
):
    benchmark = _benchmark(
        d=4,
        diagonal_abs_coefficient=diagonal_abs_coefficient,
    )
    oracle = GBrownianSolutionOracle(benchmark)
    x = torch.randn(5, benchmark.d, dtype=torch.float64)
    t = torch.linspace(0.0, benchmark.T, x.shape[0], dtype=torch.float64)
    prepared = oracle.prepare_exact_derivatives(t, x)
    diagonal = prepared.hessian_diagonal()
    derivatives = DerivativeBundle(
        y=prepared.value(),
        grad_x=prepared.gradient(),
        d1_delta=None,
        d2_delta=None,
        diag_hessian=diagonal,
        trace=prepared.laplacian(),
    )
    nonlinearity = benchmark.nonlinearity(
        t,
        x,
        derivatives.y,
        derivatives,
    )

    torch.testing.assert_close(
        prepared.dt() + 0.5 * prepared.laplacian() + nonlinearity,
        torch.zeros_like(nonlinearity),
    )


def test_benchmark_rejects_a_coefficient_different_from_its_case():
    case = generate_g_brownian_case(
        d=3,
        num_modes=2,
        seed=31,
        diagonal_abs_coefficient=0.125,
    )
    with pytest.raises(ValueError, match="does not match the frozen case"):
        GBrownianPDE(
            d=3,
            T=1.0,
            x0=torch.zeros(3, dtype=torch.float64),
            case=case,
            diagonal_abs_coefficient=0.25,
        )


def test_registry_builder_rejects_case_file_coefficient_mismatch(tmp_path):
    case_path = tmp_path / "case.json"
    save_case(
        generate_g_brownian_case(
            d=3,
            num_modes=2,
            seed=37,
            diagonal_abs_coefficient=0.125,
        ),
        case_path,
    )
    cfg = GBrownianConfig(
        problem_id="g_brownian",
        d=3,
        T=1.0,
        x0=0.0,
        case_file=str(case_path),
        case_seed=None,
        num_modes=None,
        phase_min_abs_sin=None,
        diagonal_abs_coefficient=0.25,
    )

    with pytest.raises(ValueError, match="does not match the frozen case"):
        build_g_brownian_pde(
            cfg,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )


def test_exact_wrappers_keep_x_graph_but_detach_time_and_terminal_prepare_is_analytic():
    benchmark = _benchmark(d=2)
    oracle = GBrownianSolutionOracle(benchmark)
    x = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    t = torch.linspace(0.0, 1.0, 4, dtype=torch.float64, requires_grad=True)
    value = oracle.exact_u(t, x)
    grad_x = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(grad_x[:, 0].sum(), x)[0]

    assert value.shape == (4,)
    assert grad_x.shape == x.shape
    assert second.shape == x.shape
    assert t.grad is None
    assert not hasattr(benchmark, "exact_u")

    terminal = benchmark.terminal_condition()
    terminal_prepared = terminal.prepare_terminal_derivatives(x)
    assert not terminal_prepared.coefficients.a.requires_grad
    assert not terminal_prepared.coefficients.c.requires_grad


def test_terminal_provider_matches_exact_terminal_and_remains_twice_differentiable():
    benchmark = _benchmark(d=3)
    oracle = GBrownianSolutionOracle(benchmark)
    terminal = benchmark.terminal_condition()
    x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    value = terminal.terminal_value(x)
    expected = oracle.exact_u(benchmark.T, x)
    grad = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
    diagonal = []
    for index in range(benchmark.d):
        row = torch.autograd.grad(grad[:, index].sum(), x, retain_graph=True)[0]
        diagonal.append(row[:, index])

    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(grad, oracle.exact_grad_u(benchmark.T, x))
    torch.testing.assert_close(
        torch.stack(diagonal, dim=-1),
        oracle.exact_hessian_diag(benchmark.T, x),
    )
    assert terminal.state_dict() == {}
    assert terminal.case_fingerprint == benchmark.case_fingerprint

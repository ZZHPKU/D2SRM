from __future__ import annotations

import torch

from neural_j.pde.g_brownian.case import generate_g_brownian_case
from neural_j.pde.g_brownian import GBrownianPDE, GBrownianSolutionOracle
from neural_j.evaluator.full_hessian import (
    ExactHessianRowProvider,
    FullHessianAccumulator,
    HardTerminalSpaceTimeHessianRowProvider,
    SpaceTimeHessianRowProvider,
    accumulate_full_hessian_for_batch,
    prediction_hessian_row_provider,
)
from neural_j.model.space_time import HardTerminalSpaceTimeModel, SpaceTimeModel
from neural_j.sampler.brownian import BrownianSampler


def _objects(*, d: int = 3, N: int = 2, B: int = 2):
    dtype = torch.float64
    case = generate_g_brownian_case(d=d, num_modes=2, seed=31)
    benchmark = GBrownianPDE(
        d=d,
        T=1.0,
        x0=torch.zeros(d, dtype=dtype),
        case=case,
    )
    free = SpaceTimeModel(
        d=d,
        hidden_layers=1,
        width=4,
    ).to(dtype=dtype)
    model = HardTerminalSpaceTimeModel(
        free_network=free,
        T=benchmark.T,
        terminal_condition=benchmark.terminal_condition(),
    )
    sampler = BrownianSampler(
        x0=benchmark.x0,
        T=benchmark.T,
        N=N,
        train_device_batch_size=B,
        val_device_batch_size=B,
        train_seed=41,
        val_seed=42,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    return model, benchmark, sampler.sample_val_batch()


def _points(batch):
    P = batch.N * batch.batch_size
    layer_ids = (
        torch.arange(batch.N, dtype=torch.long)[:, None]
        .expand(batch.N, batch.batch_size)
        .reshape(P)
    )
    t_points = (
        batch.t[: batch.N, None]
        .expand(batch.N, batch.batch_size)
        .reshape(P)
    )
    x_points = batch.X[:, : batch.N].movedim(0, 1).reshape(P, batch.d)
    return layer_ids, t_points, x_points


def test_hard_factory_precedes_plain_space_time_and_prepared_rows_match_direct_autograd():
    model, _, batch = _objects(d=3, N=2, B=2)
    provider = prediction_hessian_row_provider(model)
    assert isinstance(provider, HardTerminalSpaceTimeHessianRowProvider)
    layer_ids, t_points, x_points = _points(batch)
    prepared = provider.prepare_points(
        point_layer_ids=layer_ids,
        t_points=t_points,
        x_points=x_points,
    )
    direct = SpaceTimeHessianRowProvider(model)

    for row_id in range(batch.d):
        expected = direct.row_for_points(
            point_layer_ids=layer_ids,
            t_points=t_points,
            x_points=x_points,
            row_id=row_id,
        )
        torch.testing.assert_close(prepared.row(row_id), expected)


def test_full_hessian_batch_prepares_prediction_terminal_and_exact_once(monkeypatch):
    model, benchmark, batch = _objects(d=3, N=2, B=2)
    oracle = GBrownianSolutionOracle(benchmark)
    calls = {"terminal": 0, "exact": 0}
    terminal_prepare = model.terminal_condition.prepare_terminal_derivatives
    exact_prepare = oracle.prepare_exact_derivatives

    def recording_terminal(x):
        calls["terminal"] += 1
        return terminal_prepare(x)

    def recording_exact(t, x):
        calls["exact"] += 1
        return exact_prepare(t, x)

    monkeypatch.setattr(
        model.terminal_condition,
        "prepare_terminal_derivatives",
        recording_terminal,
    )
    monkeypatch.setattr(oracle, "prepare_exact_derivatives", recording_exact)

    accumulator = FullHessianAccumulator()
    accumulate_full_hessian_for_batch(
        model=model,
        pde=benchmark,
        oracle=oracle,
        batch=batch,
        accumulator=accumulator,
    )

    assert calls == {"terminal": 1, "exact": 1}
    assert accumulator.count_points == batch.batch_size * batch.N
    assert torch.isfinite(accumulator.hess_full_sq)


def test_injected_builtin_provider_owner_mismatch_fails_before_prepare(monkeypatch):
    model, benchmark, batch = _objects(d=2, N=1, B=2)
    other_model, other_benchmark, _ = _objects(d=2, N=1, B=2)
    prediction = HardTerminalSpaceTimeHessianRowProvider(other_model)
    exact = ExactHessianRowProvider(GBrownianSolutionOracle(other_benchmark))
    monkeypatch.setattr(
        prediction,
        "prepare_points",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("must not prepare")),
    )

    with torch.no_grad():
        try:
            accumulate_full_hessian_for_batch(
                model=model,
                pde=benchmark,
                oracle=GBrownianSolutionOracle(benchmark),
                batch=batch,
                accumulator=FullHessianAccumulator(),
                prediction_provider=prediction,
            )
        except ValueError as exc:
            assert "different model" in str(exc)
        else:
            raise AssertionError("mismatched prediction owner was accepted")

    try:
        accumulate_full_hessian_for_batch(
            model=model,
            pde=benchmark,
            oracle=GBrownianSolutionOracle(benchmark),
            batch=batch,
            accumulator=FullHessianAccumulator(),
            exact_provider=exact,
        )
    except ValueError as exc:
        assert "different oracle" in str(exc)
    else:
        raise AssertionError("mismatched exact owner was accepted")

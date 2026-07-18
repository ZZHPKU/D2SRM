from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

import neural_j.evaluator.validation as validation_module
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle
from neural_j.evaluator.metrics import left_endpoint_error_tensors
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import SpaceTimeModel
from neural_j.residual.time_block import TimeBlockResidualResult
from neural_j.sampler.batch import BrownianBatch


class ZeroBenchmark:
    def __init__(self, d: int, T: float = 1.0) -> None:
        self.d = d
        self.T = T
        self.x0 = torch.zeros(d, dtype=torch.float64)

    def exact_u(self, t, x):
        del t
        return x.new_zeros(x.shape[0])

    def exact_grad_u(self, t, x):
        del t
        return torch.zeros_like(x)

    def exact_hessian_diag(self, t, x):
        del t
        return torch.zeros_like(x)

    def terminal(self, x):
        return x.new_zeros(x.shape[0])

    def terminal_grad(self, x):
        return torch.zeros_like(x)


class ZeroSpaceTimeModel(SpaceTimeModel):
    def __init__(self, d: int) -> None:
        nn.Module.__init__(self)
        self.d = d
        self.anchor = nn.Parameter(torch.tensor(0.25, dtype=torch.float64))

    def value_at(self, t, x):
        del t
        return x[:, 0] * 0.0 + self.anchor * 0.0


def validation_config(*, device_batch_size: int) -> SolverConfig:
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.pde.d = 3
    cfg.pde.T = 1.0
    cfg.grid.N = 2
    cfg.model.mode = "space_time"
    cfg.sampler.val_global_batch_size = 10
    cfg.sampler.val_device_batch_size = device_batch_size
    cfg.validation.include_full_hessian_final = False
    return cfg


def brownian_batch(*, B: int = 10, N: int = 2, d: int = 3) -> BrownianBatch:
    X = torch.zeros(B, N + 1, d, dtype=torch.float64)
    path_ids = torch.arange(B, dtype=torch.float64).reshape(B, 1, 1)
    time_ids = torch.arange(N + 1, dtype=torch.float64).reshape(1, N + 1, 1)
    X[..., :1] = path_ids + time_ids
    return BrownianBatch(
        dW=torch.zeros(B, N, d, dtype=torch.float64),
        X=X,
        t=torch.linspace(0.0, 1.0, N + 1, dtype=torch.float64),
        h=1.0 / N,
        batch_size=B,
        N=N,
        d=d,
        seed_info={"split": "fixed"},
    )


def install_constant_residual(monkeypatch) -> list[bool]:
    grad_enabled: list[bool] = []

    def fake_residual_time_block(*, i_start, i_end, batch, **kwargs):
        del kwargs
        grad_enabled.append(torch.is_grad_enabled())
        residual_ids = torch.arange(i_start, i_end, dtype=torch.long, device=batch.X.device)
        L = i_end - i_start
        B = batch.batch_size
        d = batch.d
        derivatives = TimeBlockDerivativeBundle(
            y=batch.X.new_ones((L, B)),
            grad_x=batch.X.new_full((L, B, d), 2.0),
            d1_delta=batch.X.new_zeros((L, B)),
            d2_delta=batch.X.new_zeros((L, B)),
            diag_hessian=batch.X.new_full((L, B, d), 3.0),
            trace=batch.X.new_full((L, B), 3.0 * d),
        )
        return TimeBlockResidualResult(
            residual_ids=residual_ids,
            derivatives=derivatives,
            y_next=batch.X.new_zeros((L, B)),
            f_hat=batch.X.new_zeros((L, B)),
            rho=batch.X.new_full((L, B), 2.0),
        )

    monkeypatch.setattr(validation_module, "residual_time_block", fake_residual_time_block)
    return grad_enabled


def run_fixed_validation(cfg, model, benchmark, batch, *, kind="periodic"):
    return validation_module.validate(
        cfg=cfg,
        model=model,
        pde=benchmark,
        oracle=benchmark,
        sampler=object(),
        backend=object(),
        kind=kind,
        batch=batch,
    )


def test_fixed_microbatch_aggregation_matches_single_batch_and_uses_global_counts(
    monkeypatch,
):
    grad_enabled = install_constant_residual(monkeypatch)
    batch = brownian_batch()
    benchmark = ZeroBenchmark(d=batch.d)
    model = ZeroSpaceTimeModel(d=batch.d)
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    split_cfg = validation_config(device_batch_size=4)
    split_metrics = run_fixed_validation(split_cfg, model, benchmark, batch)
    single_cfg = copy.deepcopy(split_cfg)
    single_cfg.sampler.val_device_batch_size = 10
    single_metrics = run_fixed_validation(single_cfg, model, benchmark, batch)

    split_val = {key: value for key, value in split_metrics.items() if key.startswith("val/")}
    single_val = {key: value for key, value in single_metrics.items() if key.startswith("val/")}
    assert split_val.keys() == single_val.keys()
    for key in split_val:
        assert split_val[key] == pytest.approx(single_val[key]), key

    point_count = split_cfg.sampler.val_global_batch_size * split_cfg.grid.N
    rho_square_sum = 4.0 * point_count
    assert split_metrics["val/process_loss"] == pytest.approx(
        rho_square_sum / (split_cfg.sampler.val_global_batch_size * batch.h)
    )
    assert split_metrics["val/J_hat"] == pytest.approx(
        batch.h * rho_square_sum / split_cfg.sampler.val_global_batch_size
    )
    assert split_metrics["val/RMSE_u"] == pytest.approx(1.0)
    assert split_metrics["val/RMSE_grad"] == pytest.approx(2.0 * batch.d**0.5)
    assert split_metrics["val/RMSE_hessian_diag"] == pytest.approx(3.0 * batch.d**0.5)
    assert split_metrics["val/z0_error"] == pytest.approx(2.0 * batch.d**0.5)
    assert split_metrics["val/Gamma0_diag_error"] == pytest.approx(3.0 * batch.d**0.5)

    assert grad_enabled and all(grad_enabled)
    for before, after in zip(parameters_before, model.parameters()):
        assert torch.equal(before, after.detach())


def test_fixed_validation_moves_only_one_device_microbatch_at_a_time(monkeypatch):
    install_constant_residual(monkeypatch)
    batch = brownian_batch()
    moved_sizes: list[int] = []
    original_to = BrownianBatch.to

    def recording_to(self, **kwargs):
        moved_sizes.append(self.batch_size)
        return original_to(self, **kwargs)

    monkeypatch.setattr(BrownianBatch, "to", recording_to)
    run_fixed_validation(
        validation_config(device_batch_size=4),
        ZeroSpaceTimeModel(d=batch.d),
        ZeroBenchmark(d=batch.d),
        batch,
    )

    assert moved_sizes == [4, 4, 2]


class RecordingValidationSampler:
    def __init__(self, batch: BrownianBatch) -> None:
        self.batch = batch
        self.sizes: list[int] = []
        self.offset = 0

    def sample_val_batch(self, batch_size=None):
        self.sizes.append(batch_size)
        result = self.batch.slice(self.offset, self.offset + batch_size)
        self.offset += batch_size
        return result


def test_validation_sampler_receives_actual_tail_microbatch_sizes(monkeypatch):
    install_constant_residual(monkeypatch)
    cfg = validation_config(device_batch_size=4)
    batch = brownian_batch()
    sampler = RecordingValidationSampler(batch)
    pde = ZeroBenchmark(d=batch.d)

    metrics = validation_module.validate(
        cfg=cfg,
        model=ZeroSpaceTimeModel(d=batch.d),
        pde=pde,
        oracle=pde,
        sampler=sampler,
        backend=object(),
        kind="periodic",
    )

    assert sampler.sizes == [4, 4, 2]
    assert sampler.offset == 10
    assert metrics["runtime/validation_paths"] == 10
    assert metrics["runtime/validation_microbatches"] == 3
    assert metrics["runtime/validation_device_batch_size_effective"] == 4
    assert metrics["runtime/terminal_derivatives_seconds"] == 0.0


def assert_no_full_hessian_metrics(metrics):
    assert "val/RMSE_hessian_full" not in metrics
    assert "val/RelRMSE_hessian_full" not in metrics
    assert "val/Gamma0_error" not in metrics
    assert "runtime/validation_full_hessian_seconds" not in metrics


def test_validation_kind_gates_full_hessian_provider_and_metrics(monkeypatch):
    install_constant_residual(monkeypatch)
    cfg = validation_config(device_batch_size=10)
    cfg.validation.include_full_hessian_final = True
    batch = brownian_batch()
    model = ZeroSpaceTimeModel(d=batch.d)
    benchmark = ZeroBenchmark(d=batch.d)

    def forbidden_provider(model):
        raise AssertionError("full-Hessian provider must not be constructed")

    monkeypatch.setattr(validation_module, "prediction_hessian_row_provider", forbidden_provider)
    periodic = run_fixed_validation(cfg, model, benchmark, batch, kind="periodic")
    assert periodic["runtime/validation_kind"] == "periodic"
    assert_no_full_hessian_metrics(periodic)

    cfg.validation.include_full_hessian_final = False
    final = run_fixed_validation(cfg, model, benchmark, batch, kind="final")
    assert final["runtime/validation_kind"] == "final"
    assert_no_full_hessian_metrics(final)

    with pytest.raises(ValueError, match="unsupported validation kind"):
        run_fixed_validation(cfg, model, benchmark, batch, kind="unknown")


def test_validation_skips_memory_metrics_when_disabled_for_periodic_and_full_hessian(
    monkeypatch,
):
    install_constant_residual(monkeypatch)
    cfg = validation_config(device_batch_size=10)
    cfg.runtime.log_peak_memory = False
    batch = brownian_batch()
    model = ZeroSpaceTimeModel(d=batch.d)
    benchmark = ZeroBenchmark(d=batch.d)

    periodic = run_fixed_validation(cfg, model, benchmark, batch, kind="periodic")
    assert not any(key.startswith("memory/") for key in periodic)

    cfg.validation.include_full_hessian_final = True
    monkeypatch.setattr(
        validation_module,
        "prediction_hessian_row_provider",
        lambda model: object(),
    )

    def fake_accumulate(*, batch, accumulator, **kwargs):
        del kwargs
        zero = batch.X.new_zeros(())
        accumulator.add_batch(
            error_sq=zero,
            reference_sq=zero,
            point_count=batch.batch_size * batch.N,
        )
        return accumulator

    monkeypatch.setattr(
        validation_module,
        "accumulate_full_hessian_for_batch",
        fake_accumulate,
    )
    final = run_fixed_validation(cfg, model, benchmark, batch, kind="final")

    assert not any(key.startswith("memory/") for key in final)
    assert "runtime/validation_full_hessian_seconds" in final
    assert "runtime/validation_full_hessian_peak_allocated_bytes" not in final


def block_zero(*, B: int, d: int) -> TimeBlockResidualResult:
    derivatives = TimeBlockDerivativeBundle(
        y=torch.ones(1, B, dtype=torch.float64),
        grad_x=torch.full((1, B, d), 2.0, dtype=torch.float64),
        d1_delta=torch.zeros(1, B, dtype=torch.float64),
        d2_delta=torch.zeros(1, B, dtype=torch.float64),
        diag_hessian=torch.full((1, B, d), 3.0, dtype=torch.float64),
        trace=torch.full((1, B), 3.0 * d, dtype=torch.float64),
    )
    return TimeBlockResidualResult(
        residual_ids=torch.tensor([0], dtype=torch.long),
        derivatives=derivatives,
        y_next=torch.zeros(1, B, dtype=torch.float64),
        f_hat=torch.zeros(1, B, dtype=torch.float64),
        rho=torch.zeros(1, B, dtype=torch.float64),
    )


def test_left_endpoint_metrics_cover_fixed_network_and_space_time_without_periodic_full_error():
    B, d = 2, 2
    batch = brownian_batch(B=B, N=1, d=d)
    benchmark = ZeroBenchmark(d=d)
    block0 = block_zero(B=B, d=d)
    models = [
        BatchedTimeLayerModel(
            d=d,
            N=1,
            hidden_layers=0,
            width=2,
            initial_layer_mode="fixed_jet",
            x0=torch.zeros(d, dtype=torch.float64),
        ),
        BatchedTimeLayerModel(
            d=d,
            N=1,
            hidden_layers=0,
            width=2,
            initial_layer_mode="network",
        ).to(dtype=torch.float64),
        ZeroSpaceTimeModel(d=d),
    ]

    for model in models:
        metrics = left_endpoint_error_tensors(
            model=model,
            pde=benchmark,
            oracle=benchmark,
            batch=batch,
            block0=block0,
            full_hessian_row_provider=None,
        )
        assert set(metrics) == {
            "val/y0_error",
            "val/z0_error",
            "val/Gamma0_diag_error",
        }
        assert all(torch.is_tensor(value) for value in metrics.values())
        assert "val/Gamma0_error" not in metrics

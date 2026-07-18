from __future__ import annotations

import torch
from torch import nn

import neural_j.pde as pde_api
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.pde.g_brownian import GBrownianPDE
from neural_j.pde.examples.full_hessian import (
    FullHessianExampleOracle,
    FullHessianExamplePDE,
)
from neural_j.evaluator.checkpoint_selection import (
    select_checkpoint_by_validation_loss,
    verify_selection_artifact,
)
from neural_j.evaluator.validation import validate
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import SpaceTimeModel
from neural_j.pde import (
    DerivativeRequirements,
    HessianChannel,
)
from neural_j.residual.time_block import residual_time_block
from neural_j.trainer.checkpoint import load_checkpoint
from neural_j.trainer.experiment import build_training_components, run_training
from neural_j.trainer.run_spec import RunSpec


class QuadraticSpaceTime(SpaceTimeModel):
    def __init__(self, matrix: torch.Tensor) -> None:
        nn.Module.__init__(self)
        self.d = int(matrix.shape[0])
        self.scale = nn.Parameter(torch.ones((), dtype=matrix.dtype))
        self.register_buffer("matrix", matrix)

    def value_at(self, t, x):
        del t
        return 0.5 * self.scale * ((x @ self.matrix) * x).sum(dim=-1)


class TraceOnlyPDE:
    problem_id = "trace_only_test"
    derivative_requirements = DerivativeRequirements(
        hessian=HessianChannel.TRACE
    )

    def __init__(self, *, d: int, T: float, dtype: torch.dtype) -> None:
        self.d = d
        self.T = T
        self.x0 = torch.zeros(d, dtype=dtype)

    def fingerprint(self) -> str:
        return f"trace-only-d{self.d}-T{self.T}"

    def terminal(self, x):
        return x.square().sum(dim=-1)

    def terminal_grad(self, x):
        return 2.0 * x

    def nonlinearity(self, t, x, y, derivatives):
        del t, y
        if derivatives.trace is None:
            raise RuntimeError("trace channel is required")
        if derivatives.diag_hessian is not None or derivatives.full_hessian is not None:
            raise RuntimeError("trace-only PDE received an oversized Hessian channel")
        return x.new_zeros(x.shape[0]) * derivatives.trace


def test_pde_root_exports_contracts_only():
    assert not hasattr(pde_api, "FullHessianExamplePDE")
    assert not hasattr(pde_api, "GBrownianPDE")


def small_config(*, d: int, T: float, dtype: str = "float64") -> SolverConfig:
    cfg = make_config()
    cfg.pde = None
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = dtype
    cfg.runtime.log_peak_memory = False
    cfg.grid.N = 2
    cfg.sampler.global_batch_size = 2
    cfg.sampler.device_batch_size = 2
    cfg.sampler.val_global_batch_size = 2
    cfg.sampler.val_device_batch_size = 2
    cfg.model.mode = "space_time"
    cfg.model.hidden_layers = 1
    cfg.model.width = 4
    cfg.train.steps = 1
    cfg.validation.frequency = 0
    return cfg


def test_space_time_backend_keeps_trace_diagonal_and_full_paths_distinct():
    matrix = torch.tensor([[2.0, 0.75], [0.75, -1.0]], dtype=torch.float64)
    model = QuadraticSpaceTime(matrix)
    x = torch.randn(2, 3, 2, dtype=torch.float64)
    delta = torch.randn_like(x)
    layer_ids = torch.tensor([0, 1], dtype=torch.long)
    t = torch.tensor([0.0, 0.5], dtype=torch.float64)

    trace = FuncDerivativeBackend(
        requirements=DerivativeRequirements(hessian=HessianChannel.TRACE)
    ).evaluate_time_block(model, layer_ids, t, x, delta)
    assert trace.diag_hessian is None
    assert trace.full_hessian is None
    torch.testing.assert_close(
        trace.trace,
        torch.full((2, 3), torch.trace(matrix), dtype=torch.float64),
    )

    diagonal = FuncDerivativeBackend(
        requirements=DerivativeRequirements(hessian=HessianChannel.DIAGONAL)
    ).evaluate_time_block(model, layer_ids, t, x, delta)
    assert diagonal.full_hessian is None
    torch.testing.assert_close(
        diagonal.diag_hessian,
        torch.diagonal(matrix).reshape(1, 1, 2).expand(2, 3, 2),
    )

    full = FuncDerivativeBackend(
        coordinate_chunk=1,
        requirements=DerivativeRequirements(hessian=HessianChannel.FULL),
    ).evaluate_time_block(model, layer_ids, t, x, delta)
    torch.testing.assert_close(
        full.full_hessian,
        matrix.reshape(1, 1, 2, 2).expand(2, 3, 2, 2),
    )
    torch.testing.assert_close(full.diag_hessian, diagonal.diag_hessian)
    torch.testing.assert_close(full.trace, trace.trace)


def test_batched_time_layer_full_hessian_matches_torch_func():
    torch.manual_seed(17)
    model = BatchedTimeLayerModel(
        d=2,
        N=2,
        hidden_layers=1,
        width=3,
        activation="tanh",
        initial_layer_mode="network",
    ).to(dtype=torch.float64)
    x = torch.randn(2, 2, 2, dtype=torch.float64)
    delta = torch.randn_like(x)
    layer_ids = torch.tensor([0, 1], dtype=torch.long)
    result = FuncDerivativeBackend(
        coordinate_chunk=1,
        requirements=DerivativeRequirements(hessian=HessianChannel.FULL),
    ).evaluate_time_block(
        model,
        layer_ids,
        torch.tensor([0.0, 0.5], dtype=torch.float64),
        x,
        delta,
    )
    expected = torch.stack(
        [
            torch.stack(
                [
                    torch.func.hessian(
                        lambda point: model.value_at(layer, point.unsqueeze(0))[0]
                    )(x[layer, sample])
                    for sample in range(x.shape[1])
                ]
            )
            for layer in range(x.shape[0])
        ]
    )
    torch.testing.assert_close(result.full_hessian, expected)


def test_full_hessian_example_builds_full_backend_and_optional_oracle():
    cfg = small_config(d=3, T=0.5)
    pde = FullHessianExamplePDE(
        d=3,
        T=0.5,
        x0=torch.zeros(3, dtype=torch.float64),
    )
    oracle = FullHessianExampleOracle(pde)
    components = build_training_components(cfg, pde=pde, oracle=oracle)
    assert components["pde"] is pde
    assert components["oracle"] is oracle
    assert components["backend"].requirements.hessian is HessianChannel.FULL

    batch = components["sampler"].sample_val_batch()
    result = residual_time_block(
        i_start=0,
        i_end=batch.N,
        batch=batch,
        model=components["model"],
        pde=pde,
        backend=components["backend"],
        terminal_mode=cfg.loss.terminal_mode,
        training=False,
    )
    assert result.derivatives.full_hessian.shape == (
        batch.N,
        batch.batch_size,
        batch.d,
        batch.d,
    )
    metrics = validate(
        cfg=cfg,
        model=components["model"],
        pde=pde,
        oracle=oracle,
        sampler=components["sampler"],
        backend=components["backend"],
        kind="periodic",
        batch=batch,
    )
    assert "val/RMSE_u" in metrics
    assert "val/RMSE_hessian_diag" in metrics


def test_generic_hard_terminal_uses_autodiff_fallback_for_full_hessian():
    cfg = small_config(d=2, T=0.5)
    cfg.model.space_time_ansatz = "hard_terminal"
    pde = FullHessianExamplePDE(
        d=2,
        T=0.5,
        x0=torch.zeros(2, dtype=torch.float64),
    )
    components = build_training_components(
        cfg,
        pde=pde,
        oracle=FullHessianExampleOracle(pde),
    )
    batch = components["sampler"].sample_val_batch()
    result = residual_time_block(
        i_start=0,
        i_end=batch.N,
        batch=batch,
        model=components["model"],
        pde=pde,
        backend=components["backend"],
        terminal_mode=cfg.loss.terminal_mode,
        training=False,
    )
    assert result.derivatives.full_hessian is not None
    terminal_points = batch.X[:, -1, :]
    torch.testing.assert_close(
        components["model"].value_at(pde.T, terminal_points),
        pde.terminal(terminal_points),
    )


def test_custom_trace_only_problem_runs_without_oracle_and_checkpoints(tmp_path):
    cfg = small_config(d=2, T=0.25)
    pde = TraceOnlyPDE(d=2, T=0.25, dtype=torch.float64)
    model, records = run_training(
        cfg,
        pde=pde,
        oracle=None,
        output_dir=tmp_path,
    )
    final = model._last_metrics
    assert "val/total_loss" in final
    assert not any(key.startswith("val/RMSE") for key in final)
    assert (tmp_path / "problem.json").is_file()
    checkpoint = tmp_path / "final_checkpoint.pt"
    assert checkpoint.is_file()

    components = build_training_components(cfg, pde=pde, oracle=None)
    payload = load_checkpoint(
        checkpoint,
        model=components["model"],
        cfg=cfg,
        pde=pde,
        map_location="cpu",
    )
    assert payload["problem_signature"]["problem_id"] == pde.problem_id
    assert any(record.get("event") == "validation" for record in records)


def test_custom_problem_checkpoint_selection_uses_residual_without_oracle(tmp_path):
    cfg = small_config(d=2, T=0.25)
    pde = TraceOnlyPDE(d=2, T=0.25, dtype=torch.float64)
    run_dir = tmp_path / "run"
    run_training(
        cfg,
        pde=pde,
        oracle=None,
        run_spec=RunSpec(
            checkpoint_frequency=1,
            output_dir=str(run_dir),
        ),
    )
    selection = select_checkpoint_by_validation_loss(
        run_dir,
        output_dir=tmp_path / "selection",
        checkpoint_frequency=1,
        expected_candidate_count=1,
        expected_validation_paths=2,
        pde=pde,
        oracle=None,
    )
    assert selection["selected_checkpoint"]["step"] == 1
    assert "val/total_loss" in selection["selected_checkpoint"]
    verified, _, checkpoint = verify_selection_artifact(
        tmp_path / "selection" / "selection.json",
        run_dir=run_dir,
    )
    assert verified == selection
    assert checkpoint.name == "final_checkpoint.pt"

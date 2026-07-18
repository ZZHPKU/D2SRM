import pytest
import torch
from torch import nn

from neural_j.pde.g_brownian.case import generate_g_brownian_case
from neural_j.pde.g_brownian import GBrownianPDE, GBrownianSolutionOracle
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.evaluator.full_hessian import (
    BatchedTimeLayerHessianRowProvider,
    ExactHessianRowProvider,
    FullHessianAccumulator,
    SpaceTimeHessianRowProvider,
    accumulate_full_hessian_for_batch,
    symmetric_row_pair_schedule,
)
from neural_j.evaluator.validation import validate
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import SpaceTimeModel
from neural_j.sampler.batch import BrownianBatch
from neural_j.trainer.experiment import build_training_components


def _symmetric_matrix(d: int, seed: int) -> torch.Tensor:
    raw = torch.randn(d, d, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    return 0.5 * (raw + raw.T)


class QuadraticSpaceTime(SpaceTimeModel):
    def __init__(self, matrix: torch.Tensor) -> None:
        nn.Module.__init__(self)
        self.d = matrix.shape[0]
        self.register_buffer("matrix", matrix)

    def value_at(self, t, x):
        del t
        return 0.5 * ((x @ self.matrix) * x).sum(dim=-1)


class DummyBatchedTimeLayer(nn.Module):
    def __init__(
        self,
        matrices: torch.Tensor,
        *,
        initial_layer_mode: str,
        A0: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d = matrices.shape[-1]
        self.initial_layer_mode = initial_layer_mode
        self.N = matrices.shape[0] + (1 if initial_layer_mode == "fixed_jet" else 0)
        self.register_buffer("matrices", matrices)
        if A0 is not None:
            self.register_buffer("A0", A0)

    def value_for_parameter_index(self, parameter_index, x_one):
        parameter_axis = torch.arange(self.matrices.shape[0], device=self.matrices.device)
        selector = (parameter_axis == parameter_index).to(dtype=self.matrices.dtype)
        matrix = torch.einsum("m,mij->ij", selector, self.matrices)
        return 0.5 * ((matrix @ x_one) * x_one).sum()

    def parameter_indices_for_layers(self, layer_ids):
        if self.initial_layer_mode == "fixed_jet":
            return layer_ids - 1
        return layer_ids

    def initial_params(self):
        if self.initial_layer_mode != "fixed_jet":
            raise RuntimeError("network mode has no fixed initial jet")
        return self.A0.new_zeros(()), self.A0.new_zeros(self.d), self.A0


class MatrixRowProvider:
    def __init__(self, matrix: torch.Tensor) -> None:
        self.matrix = matrix
        self.d = matrix.shape[0]
        self.calls: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def row_for_points(self, *, point_layer_ids, t_points, x_points, row_id):
        self.calls.append(
            (
                row_id,
                point_layer_ids.detach().clone(),
                t_points.detach().clone(),
                x_points.detach().clone(),
            )
        )
        return self.matrix[row_id].reshape(1, self.d).expand(x_points.shape[0], self.d)


class RowOnlyQuadraticBenchmark:
    def __init__(self, matrix: torch.Tensor) -> None:
        self.matrix = matrix
        self.d = matrix.shape[0]
        self.full_hessian_calls = 0
        self.row_calls: list[int] = []

    def exact_hessian_rows(self, t, x, row_ids):
        del t
        self.row_calls.extend(row_ids.detach().cpu().tolist())
        rows = self.matrix.index_select(0, row_ids)
        return rows.reshape(1, row_ids.numel(), self.d).expand(x.shape[0], -1, -1)

    def exact_hessian_u(self, t, x):
        del t, x
        self.full_hessian_calls += 1
        raise AssertionError("row-streaming production path must not request [P,d,d]")


def _brownian_batch(*, B: int, N: int, d: int) -> BrownianBatch:
    X = torch.zeros(B, N + 1, d, dtype=torch.float64)
    for b in range(B):
        for i in range(N + 1):
            X[b, i] = torch.arange(d, dtype=torch.float64) + 100.0 * i + 10.0 * b
    return BrownianBatch(
        dW=torch.zeros(B, N, d, dtype=torch.float64),
        X=X,
        t=torch.linspace(0.0, 1.0, N + 1, dtype=torch.float64),
        h=1.0 / N,
        batch_size=B,
        N=N,
        d=d,
        seed_info={},
    )


def test_g_brownian_exact_hessian_rows_match_full_materialization():
    d = 5
    case = generate_g_brownian_case(d=d, num_modes=3, seed=41, dtype=torch.float64)
    benchmark = GBrownianPDE(
        d=d,
        T=1.0,
        x0=torch.zeros(d, dtype=torch.float64),
        case=case,
    )
    oracle = GBrownianSolutionOracle(benchmark)
    x = torch.randn(7, d, dtype=torch.float64, generator=torch.Generator().manual_seed(42))
    t = torch.linspace(0.0, 0.8, x.shape[0], dtype=torch.float64)
    row_ids = torch.tensor([4, 0, 2], dtype=torch.long)

    actual = oracle.exact_hessian_rows(t, x, row_ids)
    expected = oracle.exact_hessian_u(t, x).index_select(1, row_ids)

    assert actual.shape == (x.shape[0], row_ids.numel(), d)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)


def test_g_brownian_exact_hessian_rows_reject_invalid_ids():
    d = 3
    benchmark = GBrownianPDE(
        d=d,
        T=1.0,
        x0=torch.zeros(d, dtype=torch.float64),
        case=generate_g_brownian_case(d=d, seed=43, dtype=torch.float64),
    )
    oracle = GBrownianSolutionOracle(benchmark)
    x = torch.zeros(2, d, dtype=torch.float64)
    with pytest.raises(ValueError, match="one-dimensional"):
        oracle.exact_hessian_rows(0.0, x, torch.zeros(1, 1, dtype=torch.long))
    with pytest.raises(TypeError, match="integer"):
        oracle.exact_hessian_rows(0.0, x, torch.tensor([0.0]))
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        oracle.exact_hessian_rows(0.0, x, torch.tensor([3]))


def test_space_time_prediction_provider_returns_only_requested_row():
    d = 4
    matrix = _symmetric_matrix(d, seed=44)
    model = QuadraticSpaceTime(matrix)
    provider = SpaceTimeHessianRowProvider(model)
    x = torch.randn(6, d, dtype=torch.float64, generator=torch.Generator().manual_seed(45))
    t = torch.linspace(0.0, 0.5, x.shape[0], dtype=torch.float64)
    layer_ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

    row = provider.row_for_points(
        point_layer_ids=layer_ids,
        t_points=t,
        x_points=x,
        row_id=2,
    )

    assert row.shape == (x.shape[0], d)
    assert torch.allclose(row, matrix[2].expand_as(row), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("initial_layer_mode", ["fixed_jet", "network"])
def test_batched_time_layer_provider_routes_mixed_repeated_layer_ids(initial_layer_mode):
    d = 3
    matrices = torch.stack([_symmetric_matrix(d, seed=50 + i) for i in range(3)])
    A0 = _symmetric_matrix(d, seed=59)
    model = DummyBatchedTimeLayer(
        matrices,
        initial_layer_mode=initial_layer_mode,
        A0=A0 if initial_layer_mode == "fixed_jet" else None,
    )
    provider = BatchedTimeLayerHessianRowProvider(model)
    if initial_layer_mode == "fixed_jet":
        layer_ids = torch.tensor([2, 0, 1, 3, 0, 2], dtype=torch.long)
        expected_matrices = torch.stack(
            [matrices[1], A0, matrices[0], matrices[2], A0, matrices[1]]
        )
    else:
        layer_ids = torch.tensor([2, 0, 1, 2, 0, 1], dtype=torch.long)
        expected_matrices = matrices.index_select(0, layer_ids)
    x = torch.randn(6, d, dtype=torch.float64, generator=torch.Generator().manual_seed(60))

    row = provider.row_for_points(
        point_layer_ids=layer_ids,
        t_points=torch.linspace(0.0, 0.5, 6, dtype=torch.float64),
        x_points=x,
        row_id=1,
    )

    assert row.shape == (6, d)
    assert torch.allclose(row, expected_matrices[:, 1, :], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("initial_layer_mode", ["fixed_jet", "network"])
def test_real_batched_time_layer_provider_matches_pointwise_full_hessian_reference(
    initial_layer_mode,
):
    d, N = 2, 3
    model = BatchedTimeLayerModel(
        d=d,
        N=N,
        hidden_layers=1,
        width=4,
        activation="tanh",
        initial_layer_mode=initial_layer_mode,
        x0=(
            torch.zeros(d, dtype=torch.float64)
            if initial_layer_mode == "fixed_jet"
            else None
        ),
    ).to(dtype=torch.float64)
    if initial_layer_mode == "fixed_jet":
        with torch.no_grad():
            model.raw_A0.copy_(_symmetric_matrix(d, seed=63))
    layer_ids = torch.tensor([2, 0, 1, 2, 0], dtype=torch.long)
    x = torch.randn(5, d, dtype=torch.float64, generator=torch.Generator().manual_seed(64))
    provider = BatchedTimeLayerHessianRowProvider(model)

    actual = provider.row_for_points(
        point_layer_ids=layer_ids,
        t_points=torch.linspace(0.0, 0.4, 5, dtype=torch.float64),
        x_points=x,
        row_id=1,
    )
    expected_rows = []
    for layer_id, x_one in zip(layer_ids.tolist(), x):
        def value_fn(x_arg, layer_id=layer_id):
            return model.value_at(layer_id, x_arg.unsqueeze(0)).reshape(())

        expected_rows.append(torch.func.hessian(value_fn)(x_one)[1])
    expected = torch.stack(expected_rows)

    assert torch.allclose(actual, expected, atol=1e-10, rtol=1e-9)


def test_fixed_jet_single_time_layer_provider_uses_only_initial_hessian():
    d = 2
    model = BatchedTimeLayerModel(
        d=d,
        N=1,
        hidden_layers=1,
        width=3,
        activation="tanh",
        initial_layer_mode="fixed_jet",
        x0=torch.zeros(d, dtype=torch.float64),
    )
    A0 = _symmetric_matrix(d, seed=65)
    with torch.no_grad():
        model.raw_A0.copy_(A0)
    x = torch.randn(4, d, dtype=torch.float64, generator=torch.Generator().manual_seed(66))

    row = BatchedTimeLayerHessianRowProvider(model).row_for_points(
        point_layer_ids=torch.zeros(4, dtype=torch.long),
        t_points=torch.zeros(4, dtype=torch.float64),
        x_points=x,
        row_id=0,
    )

    assert torch.allclose(row, A0[0].expand_as(row), atol=1e-12, rtol=1e-12)


def test_symmetric_row_pair_schedule_covers_even_and_odd_dimensions():
    assert symmetric_row_pair_schedule(1) == ((0,),)
    assert symmetric_row_pair_schedule(4) == ((0, 3), (1, 2))
    assert symmetric_row_pair_schedule(5) == ((0, 4), (1, 3), (2,))
    for d in (4, 5):
        rows = [row for pair in symmetric_row_pair_schedule(d) for row in pair]
        assert sorted(rows) == list(range(d))
        for pair in symmetric_row_pair_schedule(d):
            if len(pair) == 2:
                assert sum(d - row for row in pair) == d + 1
    with pytest.raises(ValueError, match="positive"):
        symmetric_row_pair_schedule(0)


@pytest.mark.parametrize("d", [4, 5])
def test_batch_accumulator_matches_full_frobenius_without_full_materialization(d):
    B, N = 2, 3
    pred_matrix = _symmetric_matrix(d, seed=70 + d)
    ref_matrix = _symmetric_matrix(d, seed=80 + d)
    prediction = MatrixRowProvider(pred_matrix)
    benchmark = RowOnlyQuadraticBenchmark(ref_matrix)
    batch = _brownian_batch(B=B, N=N, d=d)
    accumulator = FullHessianAccumulator()

    result = accumulate_full_hessian_for_batch(
        model=object(),
        pde=benchmark,
        oracle=benchmark,
        batch=batch,
        accumulator=accumulator,
        prediction_provider=prediction,
        exact_provider=ExactHessianRowProvider(benchmark),
    )

    point_count = B * N
    expected_error_sq = point_count * (pred_matrix - ref_matrix).pow(2).sum()
    expected_ref_sq = point_count * ref_matrix.pow(2).sum()
    assert result is accumulator
    assert accumulator.count_points == point_count
    assert accumulator.count_hess_full == point_count
    assert accumulator.batch_count == 1
    assert torch.allclose(accumulator.hess_full_sq, expected_error_sq, atol=1e-11, rtol=1e-11)
    assert torch.allclose(
        accumulator.hess_full_ref_sq, expected_ref_sq, atol=1e-11, rtol=1e-11
    )
    assert benchmark.full_hessian_calls == 0
    assert len(benchmark.row_calls) == d

    metrics = accumulator.metric_tensors()
    assert torch.allclose(
        metrics["val/RMSE_hessian_full"],
        torch.sqrt(expected_error_sq / point_count),
    )
    expected_relative = torch.sqrt(
        expected_error_sq / (expected_ref_sq + 1e-24 * point_count)
    )
    assert torch.allclose(metrics["val/RelRMSE_hessian_full"], expected_relative)
    assert torch.allclose(
        metrics["val/Gamma0_error"],
        torch.sqrt((pred_matrix - ref_matrix).pow(2).sum()),
    )


def test_gamma0_accumulator_uses_the_first_time_major_batch_points():
    B, N, d = 2, 3, 3
    batch = _brownian_batch(B=B, N=N, d=d)
    benchmark = RowOnlyQuadraticBenchmark(torch.zeros(d, d, dtype=torch.float64))

    class LayerDependentRows:
        def __init__(self):
            self.d = d

        def row_for_points(
            self, *, point_layer_ids, t_points, x_points, row_id
        ):
            del t_points, x_points
            basis_row = torch.eye(d, dtype=torch.float64)[row_id]
            scales = (point_layer_ids + 1).to(dtype=torch.float64)
            return scales[:, None] * basis_row[None, :]

    accumulator = FullHessianAccumulator()
    accumulate_full_hessian_for_batch(
        model=object(),
        pde=benchmark,
        oracle=benchmark,
        batch=batch,
        accumulator=accumulator,
        prediction_provider=LayerDependentRows(),
        exact_provider=ExactHessianRowProvider(benchmark),
    )

    assert accumulator.count_gamma0 == B
    assert torch.allclose(
        accumulator.metric_tensors()["val/Gamma0_error"],
        torch.sqrt(torch.tensor(float(d), dtype=torch.float64)),
    )


def test_batch_accumulator_uses_time_major_points_and_counts_once_per_batch():
    d, B, N = 3, 2, 3
    matrix = _symmetric_matrix(d, seed=91)
    prediction = MatrixRowProvider(matrix)
    benchmark = RowOnlyQuadraticBenchmark(matrix)
    batch = _brownian_batch(B=B, N=N, d=d)
    accumulator = FullHessianAccumulator()

    accumulate_full_hessian_for_batch(
        model=object(),
        pde=benchmark,
        oracle=benchmark,
        batch=batch,
        accumulator=accumulator,
        prediction_provider=prediction,
        exact_provider=ExactHessianRowProvider(benchmark),
    )

    expected_layer_ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    expected_t = batch.t[:N].reshape(N, 1).expand(N, B).reshape(-1)
    expected_x = batch.X[:, :N, :].movedim(0, 1).reshape(B * N, d)
    expected_row_order = [0, 2, 1]
    assert [call[0] for call in prediction.calls] == expected_row_order
    for _, layer_ids, t_points, x_points in prediction.calls:
        assert torch.equal(layer_ids, expected_layer_ids)
        assert torch.equal(t_points, expected_t)
        assert torch.equal(x_points, expected_x)
    assert accumulator.count_points == B * N
    assert accumulator.batch_count == 1
    assert torch.equal(accumulator.hess_full_sq, torch.zeros((), dtype=torch.float64))


def test_exact_provider_rejects_dense_full_hessian_fallback():
    d = 2

    class FullOnlyBenchmark:
        def __init__(self):
            self.d = d

        def exact_hessian_u(self, t, x):
            del t, x
            raise AssertionError("dense full-Hessian fallback must not be called")

    benchmark = FullOnlyBenchmark()
    kwargs = {
        "point_layer_ids": torch.tensor([0, 1], dtype=torch.long),
        "t_points": torch.tensor([0.0, 0.5], dtype=torch.float64),
        "x_points": torch.zeros(2, d, dtype=torch.float64),
        "row_id": 1,
    }
    with pytest.raises(TypeError, match="exact_hessian_rows"):
        ExactHessianRowProvider(benchmark).row_for_points(**kwargs)


@pytest.mark.parametrize(
    ("kind", "enabled", "expected"),
    [
        ("periodic", True, False),
        ("final", False, False),
        ("final", True, True),
        ("diagnostic", True, True),
    ],
)
def test_validation_kind_and_switch_gate_full_hessian(kind, enabled, expected):
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float64"
    cfg.pde.d = 2
    cfg.grid.N = 2
    cfg.sampler.global_batch_size = 2
    cfg.sampler.device_batch_size = 2
    cfg.sampler.val_global_batch_size = 3
    cfg.sampler.val_device_batch_size = 2
    cfg.model.mode = "space_time"
    cfg.model.hidden_layers = 1
    cfg.model.width = 3
    cfg.derivative.backend = "func"
    cfg.validation.include_full_hessian_final = enabled
    components = build_training_components(cfg)

    metrics = validate(
        cfg=cfg,
        model=components["model"],
        pde=components["pde"],
        oracle=components["oracle"],
        sampler=components["sampler"],
        backend=components["backend"],
        kind=kind,
    )

    assert ("val/RMSE_hessian_full" in metrics) is expected
    assert ("val/RelRMSE_hessian_full" in metrics) is expected
    assert ("runtime/validation_full_hessian_seconds" in metrics) is expected
    assert metrics["runtime/validation_kind"] == kind
    assert metrics["runtime/validation_microbatches"] == 2
    if expected:
        assert metrics["runtime/validation_full_hessian_paths"] == 3
        assert metrics["runtime/validation_full_hessian_path_time_points"] == 6

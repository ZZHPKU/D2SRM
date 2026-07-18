import torch
from torch import nn

from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.driver.base import DriverRequirements
from neural_j.model.space_time import SpaceTimeModel
from neural_j.residual.time_block import residual_time_block
from neural_j.sampler.batch import BrownianBatch


class QuadraticSpaceTime(SpaceTimeModel):
    def __init__(self, matrix):
        nn.Module.__init__(self)
        self.d = matrix.shape[0]
        self.register_buffer("matrix", matrix)

    def value_at(self, t, x):
        return 0.5 * ((x @ self.matrix) * x).sum(dim=-1)


class HeatCancelDriver:
    def __init__(self, trace):
        self.trace = float(trace)

    def required_channels(self):
        return DriverRequirements(need_diag=True, need_full_grad=False)

    def __call__(self, t, x, y, derivatives, benchmark):
        return x.new_full((x.shape[0],), -0.5 * self.trace)


class DummyBenchmark:
    d = 2
    T = 0.5
    x0 = torch.zeros(2, dtype=torch.float64)

    def terminal(self, x):
        raise AssertionError("network_terminal must not call benchmark.terminal")

    def source(self, t, x):
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)


def test_time_block_residual_sign_for_quadratic_heat_cancellation():
    dtype = torch.float64
    matrix = torch.tensor([[2.0, 0.7], [0.7, 3.0]], dtype=dtype)
    model = QuadraticSpaceTime(matrix)
    dW = torch.tensor([[[0.2, -0.1]], [[-0.3, 0.4]]], dtype=dtype)
    X = torch.zeros(2, 2, 2, dtype=dtype)
    X[:, 1, :] = dW[:, 0, :]
    batch = BrownianBatch(
        dW=dW,
        X=X,
        t=torch.tensor([0.0, 0.5], dtype=dtype),
        h=0.5,
        batch_size=2,
        N=1,
        d=2,
        seed_info={},
    )

    result = residual_time_block(
        i_start=0,
        i_end=1,
        batch=batch,
        model=model,
        benchmark=DummyBenchmark(),
        backend=FuncDerivativeBackend(),
        driver=HeatCancelDriver(torch.trace(matrix)),
        terminal_mode="network_terminal",
        training=False,
    )

    assert torch.allclose(result.rho, torch.zeros(1, 2, dtype=dtype), atol=1e-12)
    assert torch.allclose(result.derivatives.trace, torch.full((1, 2), 5.0, dtype=dtype))
    assert result.residual_ids.tolist() == [0]

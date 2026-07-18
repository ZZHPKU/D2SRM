import pytest
import torch
from torch import nn

from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.driver.base import DriverRequirements
from neural_j.model.space_time import SpaceTimeModel
from neural_j.residual.time_block import residual_time_block
from neural_j.sampler.batch import BrownianBatch


class ZeroDriver:
    def required_channels(self):
        return DriverRequirements(need_diag=True, need_full_grad=False)

    def __call__(self, t, x, y, derivatives, benchmark):
        return torch.zeros_like(y)


class RecordingBenchmark:
    d = 1
    T = 1.0
    x0 = torch.zeros(1, dtype=torch.float64)

    def __init__(self):
        self.terminal_calls = 0

    def terminal(self, x):
        self.terminal_calls += 1
        return x[:, 0] + 2.0

    def source(self, t, x):
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)


class TerminalOnlySpaceTime(SpaceTimeModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.d = 1
        self.terminal_parameter = nn.Parameter(torch.tensor(0.75, dtype=torch.float64))

    def value_at(self, t, x):
        if torch.is_tensor(t):
            t_value = t.to(device=x.device, dtype=x.dtype).detach()
            if t_value.ndim == 0:
                t_value = t_value.expand(x.shape[0])
        else:
            t_value = x.new_full((x.shape[0],), float(t))
        return t_value.reshape(-1) * self.terminal_parameter


def one_step_batch():
    dW = torch.tensor([[[0.2]], [[-0.1]]], dtype=torch.float64)
    X = torch.zeros(2, 2, 1, dtype=torch.float64)
    X[:, 1, :] = dW[:, 0, :]
    return BrownianBatch(
        dW=dW,
        X=X,
        t=torch.tensor([0.0, 1.0], dtype=torch.float64),
        h=1.0,
        batch_size=2,
        N=1,
        d=1,
        seed_info={},
    )


def test_exact_terminal_calls_only_benchmark_terminal():
    model = TerminalOnlySpaceTime()
    benchmark = RecordingBenchmark()
    result = residual_time_block(
        i_start=0,
        i_end=1,
        batch=one_step_batch(),
        model=model,
        benchmark=benchmark,
        backend=FuncDerivativeBackend(),
        driver=ZeroDriver(),
        terminal_mode="exact_terminal",
        training=True,
    )

    assert benchmark.terminal_calls == 1
    assert torch.allclose(result.y_next, one_step_batch().X[:, -1, 0].reshape(1, -1) + 2.0)
    gradient = torch.autograd.grad(
        result.rho.sum(), model.terminal_parameter, allow_unused=True
    )[0]
    assert gradient is None or torch.allclose(gradient, torch.zeros_like(model.terminal_parameter))


def test_network_terminal_keeps_terminal_parameter_gradient_and_skips_benchmark():
    model = TerminalOnlySpaceTime()
    benchmark = RecordingBenchmark()
    result = residual_time_block(
        i_start=0,
        i_end=1,
        batch=one_step_batch(),
        model=model,
        benchmark=benchmark,
        backend=FuncDerivativeBackend(),
        driver=ZeroDriver(),
        terminal_mode="network_terminal",
        training=True,
    )

    assert benchmark.terminal_calls == 0
    assert torch.allclose(result.y_next, model.terminal_parameter.expand(1, 2))
    gradient = torch.autograd.grad(result.rho.sum(), model.terminal_parameter)[0]
    assert torch.allclose(gradient, torch.tensor(2.0, dtype=torch.float64))


def test_unknown_terminal_mode_fails_before_residual_is_returned():
    with pytest.raises(ValueError, match="unsupported terminal_mode"):
        residual_time_block(
            i_start=0,
            i_end=1,
            batch=one_step_batch(),
            model=TerminalOnlySpaceTime(),
            benchmark=RecordingBenchmark(),
            backend=FuncDerivativeBackend(),
            driver=ZeroDriver(),
            terminal_mode="unknown",
            training=False,
        )

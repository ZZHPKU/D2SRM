import pytest
import torch
from torch import nn

from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.model.space_time import SpaceTimeModel


class TimeScaledQuadratic(SpaceTimeModel):
    def __init__(self, d):
        nn.Module.__init__(self)
        self.d = d
        self.scale = nn.Parameter(torch.tensor(1.25, dtype=torch.float64))

    def value_at(self, t, x):
        if torch.is_tensor(t):
            t_tensor = t.to(device=x.device, dtype=x.dtype)
            if t_tensor.ndim == 0:
                t_tensor = t_tensor.expand(x.shape[0])
        else:
            t_tensor = x.new_full((x.shape[0],), float(t))
        return self.scale * t_tensor.reshape(-1) * 0.5 * x.pow(2).sum(dim=-1)


def test_space_time_block_uses_per_point_detached_time_and_only_differentiates_x():
    dtype = torch.float64
    model = TimeScaledQuadratic(d=2)
    layer_ids = torch.tensor([0, 3], dtype=torch.long)
    t_block = torch.tensor([0.2, 0.7], dtype=dtype, requires_grad=True)
    x_block = torch.tensor(
        [
            [[1.0, -2.0], [0.5, 0.25]],
            [[-1.0, 0.4], [2.0, -0.5]],
        ],
        dtype=dtype,
    )
    delta = torch.tensor(
        [
            [[0.1, 0.3], [-0.2, 0.4]],
            [[0.5, -0.1], [0.25, 0.2]],
        ],
        dtype=dtype,
    )
    bundle = FuncDerivativeBackend().evaluate_time_block(
        model,
        layer_ids,
        t_block,
        x_block,
        delta,
        training=True,
    )
    t_points = t_block.detach().reshape(2, 1)
    expected_grad = model.scale.detach() * t_points.unsqueeze(-1) * x_block
    expected_diag = model.scale.detach() * t_points.unsqueeze(-1).expand_as(x_block)
    expected_d1 = (expected_grad * delta).sum(dim=-1)
    expected_d2 = model.scale.detach() * t_points * delta.pow(2).sum(dim=-1)

    assert bundle.y.shape == (2, 2)
    assert torch.allclose(bundle.grad_x, expected_grad)
    assert torch.allclose(bundle.diag_hessian, expected_diag)
    assert torch.allclose(bundle.d1_delta, expected_d1)
    assert torch.allclose(bundle.d2_delta, expected_d2)
    assert torch.allclose(bundle.trace, expected_diag.sum(dim=-1))
    loss = bundle.y.sum() + bundle.diag_hessian.sum()
    loss.backward()
    assert model.scale.grad is not None and model.scale.grad.abs() > 0
    assert t_block.grad is None

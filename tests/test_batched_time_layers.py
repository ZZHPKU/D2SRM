import pytest
import torch

from neural_j.model.batched_time_layers import BatchedTimeLayerModel


def test_fixed_jet_values_support_unsorted_and_repeated_layer_ids():
    dtype = torch.float64
    x0 = torch.tensor([0.25, -0.5], dtype=dtype)
    model = BatchedTimeLayerModel(
        d=2,
        N=4,
        hidden_layers=1,
        width=3,
        initial_layer_mode="fixed_jet",
        x0=x0,
    )
    with torch.no_grad():
        model.y0.copy_(torch.tensor(0.7, dtype=dtype))
        model.z0.copy_(torch.tensor([1.2, -0.3], dtype=dtype))
        model.raw_A0.copy_(torch.tensor([[2.0, 0.4], [0.4, -1.0]], dtype=dtype))

    layer_ids = torch.tensor([2, 0, 2, 1, 0, 3], dtype=torch.long)
    x = torch.randn(6, 5, 2, dtype=dtype, generator=torch.Generator().manual_seed(10))
    actual = model.values_at_layers(layer_ids, x)
    expected = torch.stack(
        [model.value_at(int(layer_id), x_row) for layer_id, x_row in zip(layer_ids, x)],
        dim=0,
    )
    torch.testing.assert_close(actual, expected)

    dx = x[1] - x0
    _, z0, A0 = model.initial_params()
    expected_initial = model.y0 + (dx * z0).sum(dim=-1) + 0.5 * ((dx @ A0) * dx).sum(dim=-1)
    torch.testing.assert_close(actual[1], expected_initial)


@pytest.mark.parametrize("bad_id", [-1, 4])
def test_values_at_layers_rejects_invalid_ids_before_forward(bad_id):
    model = BatchedTimeLayerModel(
        d=2,
        N=4,
        hidden_layers=0,
        width=1,
        initial_layer_mode="network",
    )
    with pytest.raises(ValueError, match="layer_ids"):
        model.values_at_layers(
            torch.tensor([0, bad_id], dtype=torch.long),
            torch.zeros(2, 1, 2),
        )


def test_fixed_jet_initial_derivatives_match_quadratic_formula_and_have_gradients():
    dtype = torch.float64
    x0 = torch.tensor([0.2, -0.1, 0.4], dtype=dtype)
    model = BatchedTimeLayerModel(
        d=3,
        N=3,
        hidden_layers=1,
        width=4,
        initial_layer_mode="fixed_jet",
        x0=x0,
    )
    raw_A0 = torch.tensor(
        [[1.0, 2.0, -0.5], [4.0, -2.0, 0.3], [0.7, -0.9, 3.0]],
        dtype=dtype,
    )
    with torch.no_grad():
        model.y0.copy_(torch.tensor(-0.6, dtype=dtype))
        model.z0.copy_(torch.tensor([0.5, -1.5, 0.2], dtype=dtype))
        model.raw_A0.copy_(raw_A0)

    x = torch.randn(2, 4, 3, dtype=dtype, generator=torch.Generator().manual_seed(11))
    delta = torch.randn(2, 4, 3, dtype=dtype, generator=torch.Generator().manual_seed(12))
    bundle = model.initial_derivatives(x, delta)
    y0, z0, A0 = model.initial_params()
    dx = x - x0
    expected_y = y0 + (dx * z0).sum(dim=-1) + 0.5 * ((dx @ A0) * dx).sum(dim=-1)
    expected_grad = z0 + dx @ A0
    expected_d1 = (expected_grad * delta).sum(dim=-1)
    expected_d2 = ((delta @ A0) * delta).sum(dim=-1)
    expected_diag = torch.diagonal(A0).reshape(1, 1, 3).expand_as(x)
    torch.testing.assert_close(bundle.y, expected_y)
    torch.testing.assert_close(bundle.grad_x, expected_grad)
    torch.testing.assert_close(bundle.d1_delta, expected_d1)
    torch.testing.assert_close(bundle.d2_delta, expected_d2)
    torch.testing.assert_close(bundle.diag_hessian, expected_diag)
    torch.testing.assert_close(bundle.trace, expected_diag.sum(dim=-1))

    loss = sum(getattr(bundle, field).square().sum() for field in bundle.__dataclass_fields__)
    loss.backward()
    assert model.y0.grad is not None
    assert model.z0.grad is not None
    assert model.raw_A0.grad is not None


def test_network_initial_mode_uses_n_networks_and_all_parameters_receive_gradients():
    model = BatchedTimeLayerModel(
        d=2,
        N=3,
        hidden_layers=2,
        width=4,
        initial_layer_mode="network",
    ).double()
    assert not hasattr(model, "x0")
    assert not hasattr(model, "y0")
    assert not hasattr(model, "z0")
    assert not hasattr(model, "raw_A0")
    assert all(weight.shape[0] == 3 for weight in model.weights)
    assert all(bias.shape[0] == 3 for bias in model.biases)

    layer_ids = torch.tensor([2, 0, 2, 1], dtype=torch.long)
    x = torch.randn(4, 3, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(40))
    values = model.values_at_layers(layer_ids, x)
    expected = torch.stack(
        [model.value_at(int(layer_id), x_row) for layer_id, x_row in zip(layer_ids, x)],
        dim=0,
    )
    torch.testing.assert_close(values, expected)
    values.square().sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_value_for_parameter_index_supports_vmap_and_grad():
    model = BatchedTimeLayerModel(
        d=2,
        N=3,
        hidden_layers=1,
        width=4,
        initial_layer_mode="network",
    ).double()
    parameter_indices = torch.tensor([2, 0, 2, 1], dtype=torch.long)
    x = torch.randn(4, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(50))
    actual = torch.vmap(model.value_for_parameter_index)(parameter_indices, x)
    expected = model.values_at_layers(parameter_indices, x.unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(actual, expected)

    gradients = torch.vmap(torch.func.grad(model.value_for_parameter_index, argnums=1))(
        parameter_indices,
        x,
    )
    assert gradients.shape == x.shape
    actual.square().sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_n_equals_one_and_hidden_layers_zero_for_both_initial_modes():
    fixed = BatchedTimeLayerModel(
        d=2,
        N=1,
        hidden_layers=0,
        width=1,
        initial_layer_mode="fixed_jet",
        x0=torch.zeros(2, dtype=torch.float64),
    )
    assert fixed.network_layer_count == 0
    assert fixed.weights[0].shape == (0, 1, 2)
    fixed_values = fixed.values_at_layers(
        torch.tensor([0, 0], dtype=torch.long),
        torch.randn(2, 3, 2, dtype=torch.float64),
    )
    assert fixed_values.shape == (2, 3)

    network = BatchedTimeLayerModel(
        d=2,
        N=1,
        hidden_layers=0,
        width=1,
        initial_layer_mode="network",
    )
    assert network.network_layer_count == 1
    assert network.weights[0].shape == (1, 1, 2)
    network_values = network.values_at_layers(
        torch.tensor([0, 0], dtype=torch.long),
        torch.randn(2, 3, 2),
    )
    assert network_values.shape == (2, 3)

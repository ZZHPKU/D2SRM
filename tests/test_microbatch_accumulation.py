import copy

import pytest
import torch

from neural_j.pde.g_brownian import GBrownianPDE
from neural_j.model.config import build_model
from neural_j.pde.g_brownian.config import build_g_brownian_pde
from neural_j.trainer.config import SolverConfig
from tests.config_factory import make_config
from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.sampler.brownian import BrownianSampler
from neural_j.trainer.loop import train_step


def make_case(*, mode: str, terminal_mode: str):
    cfg = make_config()
    cfg.runtime.device = "cpu"
    cfg.runtime.dtype = "float64"
    cfg.derivative.backend = "func"
    cfg.derivative.time_block_size = 1
    cfg.pde.d = 2
    cfg.pde.T = 0.3
    cfg.grid.N = 3
    cfg.sampler.global_batch_size = 5
    cfg.sampler.device_batch_size = 5
    cfg.sampler.val_global_batch_size = 5
    cfg.sampler.val_device_batch_size = 5
    cfg.model.mode = mode
    cfg.model.hidden_layers = 1
    cfg.model.width = 3
    cfg.loss.terminal_mode = terminal_mode
    if terminal_mode == "network_terminal":
        cfg.loss.lambda_E = 0.7
        cfg.loss.lambda_G = 0.4
    benchmark = build_g_brownian_pde(
        cfg.pde, device=torch.device("cpu"), dtype=torch.float64
    )
    sampler = BrownianSampler(
        x0=benchmark.x0,
        T=cfg.pde.T,
        N=cfg.grid.N,
        train_device_batch_size=5,
        val_device_batch_size=5,
        train_seed=31,
        val_seed=32,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    torch.manual_seed(33)
    model = build_model(
        cfg.model,
        pde=benchmark,
        grid_steps=cfg.grid.N,
    ).to(dtype=torch.float64)
    return cfg, benchmark, sampler, model, sampler.sample_train_batch()


def assert_parameter_gradients_close(model_a, model_b):
    params_a = dict(model_a.named_parameters())
    params_b = dict(model_b.named_parameters())
    assert params_a.keys() == params_b.keys()
    for name in params_a:
        grad_a = params_a[name].grad
        grad_b = params_b[name].grad
        if grad_a is None or grad_b is None:
            assert grad_a is None and grad_b is None, name
        else:
            assert torch.allclose(grad_a, grad_b, atol=2e-8, rtol=2e-6), name


@pytest.mark.parametrize(
    ("mode", "terminal_mode"),
    [("time_layers", "exact_terminal"), ("space_time", "network_terminal")],
)
def test_tail_microbatch_accumulation_matches_full_batch_gradients(mode, terminal_mode):
    cfg_full, benchmark, sampler, model_full, batch = make_case(
        mode=mode, terminal_mode=terminal_mode
    )
    model_split = copy.deepcopy(model_full)
    cfg_split = copy.deepcopy(cfg_full)
    cfg_split.sampler.device_batch_size = 2
    optimizer_full = torch.optim.SGD(model_full.parameters(), lr=0.0)
    optimizer_split = torch.optim.SGD(model_split.parameters(), lr=0.0)
    common = dict(
        pde=benchmark,
        sampler=sampler,
        backend=FuncDerivativeBackend(coordinate_chunk=1),
        batch=batch,
    )
    metrics_full = train_step(
        cfg=cfg_full,
        model=model_full,
        optimizer=optimizer_full,
        **common,
    )
    metrics_split = train_step(
        cfg=cfg_split,
        model=model_split,
        optimizer=optimizer_split,
        **common,
    )

    for key in [
        "train/J_hat",
        "train/process_loss",
        "train/terminal_value_loss_unweighted",
        "train/terminal_grad_loss_unweighted",
        "train/total_loss",
    ]:
        assert metrics_full[key] == pytest.approx(metrics_split[key], abs=1e-10, rel=1e-8)
    assert metrics_split["runtime/train_microbatches"] == 3
    assert metrics_split["runtime/train_paths"] == 5
    assert metrics_split["runtime/terminal_derivatives_seconds"] == 0.0
    assert_parameter_gradients_close(model_full, model_split)

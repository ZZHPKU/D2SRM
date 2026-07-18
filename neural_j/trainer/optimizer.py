from __future__ import annotations

import torch

from neural_j.trainer.config import TrainConfig


def build_optimizer(model, cfg: TrainConfig):
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr)
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")

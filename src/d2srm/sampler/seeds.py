from __future__ import annotations

import torch


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen_device = "cuda" if device.type == "cuda" else "cpu"
    return torch.Generator(device=gen_device).manual_seed(seed)

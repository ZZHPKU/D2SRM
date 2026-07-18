from __future__ import annotations

import math

import torch
from torch import Tensor

from neural_j.sampler.batch import BrownianBatch
from neural_j.sampler.seeds import make_generator


class BrownianSampler:
    def __init__(
        self,
        *,
        x0: Tensor,
        T: float,
        N: int,
        train_device_batch_size: int,
        val_device_batch_size: int,
        train_seed: int,
        val_seed: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.x0 = x0.to(device=device, dtype=dtype).detach()
        self.T = float(T)
        self.N = int(N)
        self.h = self.T / self.N
        self.train_device_batch_size = int(train_device_batch_size)
        self.val_device_batch_size = int(val_device_batch_size)
        if self.train_device_batch_size <= 0 or self.val_device_batch_size <= 0:
            raise ValueError("sampler device batch sizes must be positive")
        self.device = device
        self.dtype = dtype
        self.train_seed = int(train_seed)
        self.val_seed = int(val_seed)
        self.train_generator = make_generator(self.train_seed, device)
        self.val_generator = make_generator(self.val_seed, device)

    @property
    def d(self) -> int:
        return int(self.x0.numel())

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "train_seed": self.train_seed,
            "val_seed": self.val_seed,
            "generator_device": "cuda" if self.device.type == "cuda" else "cpu",
            "train_generator_state": self.train_generator.get_state().cpu(),
            "val_generator_state": self.val_generator.get_state().cpu(),
        }

    def load_state_dict(self, state: object) -> None:
        if not isinstance(state, dict):
            raise TypeError("sampler state must be a mapping")
        required = {
            "schema_version",
            "train_seed",
            "val_seed",
            "generator_device",
            "train_generator_state",
            "val_generator_state",
        }
        if set(state) != required:
            raise ValueError("sampler state keys do not match schema version 1")
        if state["schema_version"] != 1:
            raise ValueError("unsupported sampler state schema_version")
        if int(state["train_seed"]) != self.train_seed:
            raise ValueError("sampler train seed differs from checkpoint state")
        if int(state["val_seed"]) != self.val_seed:
            raise ValueError("sampler validation seed differs from checkpoint state")
        expected_device = "cuda" if self.device.type == "cuda" else "cpu"
        if state["generator_device"] != expected_device:
            raise ValueError("sampler generator device differs from checkpoint state")
        train_state = state["train_generator_state"]
        val_state = state["val_generator_state"]
        if not torch.is_tensor(train_state) or not torch.is_tensor(val_state):
            raise TypeError("sampler generator states must be tensors")
        self.train_generator.set_state(train_state.cpu())
        self.val_generator.set_state(val_state.cpu())

    def sample_train_batch(self, batch_size: int | None = None) -> BrownianBatch:
        effective_batch_size = self.train_device_batch_size if batch_size is None else batch_size
        return self._sample(
            batch_size=effective_batch_size,
            generator=self.train_generator,
            split="train",
            seed=self.train_seed,
        )

    def sample_val_batch(self, batch_size: int | None = None) -> BrownianBatch:
        effective_batch_size = self.val_device_batch_size if batch_size is None else batch_size
        return self._sample(
            batch_size=effective_batch_size,
            generator=self.val_generator,
            split="val",
            seed=self.val_seed,
        )

    def _sample(
        self,
        *,
        batch_size: int,
        generator: torch.Generator,
        split: str,
        seed: int,
    ) -> BrownianBatch:
        if batch_size <= 0:
            raise ValueError("sample batch size must be positive")
        dW = math.sqrt(self.h) * torch.randn(
            batch_size,
            self.N,
            self.d,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )
        X = torch.empty(batch_size, self.N + 1, self.d, device=self.device, dtype=self.dtype)
        X[:, 0, :] = self.x0
        X[:, 1:, :] = self.x0.reshape(1, 1, self.d) + torch.cumsum(dW, dim=1)
        t = torch.linspace(0.0, self.T, self.N + 1, device=self.device, dtype=self.dtype)
        return BrownianBatch(
            dW=dW.detach(),
            X=X.detach(),
            t=t.detach(),
            h=self.h,
            batch_size=batch_size,
            N=self.N,
            d=self.d,
            seed_info={"split": split, "seed": seed},
        )

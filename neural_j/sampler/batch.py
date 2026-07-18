from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class BrownianBatch:
    dW: Tensor
    X: Tensor
    t: Tensor
    h: float
    batch_size: int
    N: int
    d: int
    seed_info: dict

    def to(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> "BrownianBatch":
        target_dtype = self.dW.dtype if dtype is None else dtype
        return BrownianBatch(
            dW=self.dW.to(
                device=device,
                dtype=target_dtype,
                non_blocking=non_blocking,
            ).detach(),
            X=self.X.to(
                device=device,
                dtype=target_dtype,
                non_blocking=non_blocking,
            ).detach(),
            t=self.t.to(
                device=device,
                dtype=target_dtype,
                non_blocking=non_blocking,
            ).detach(),
            h=self.h,
            batch_size=self.batch_size,
            N=self.N,
            d=self.d,
            seed_info=dict(self.seed_info),
        )

    def slice(self, start: int, end: int) -> "BrownianBatch":
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError("slice start must be an integer")
        if not isinstance(end, int) or isinstance(end, bool):
            raise TypeError("slice end must be an integer")
        if not (0 <= start < end <= self.batch_size):
            raise ValueError(
                f"slice must satisfy 0 <= start < end <= {self.batch_size}; "
                f"got [{start}, {end})"
            )
        dW = self.dW[start:end].detach()
        X = self.X[start:end].detach()
        return BrownianBatch(
            dW=dW,
            X=X,
            t=self.t,
            h=self.h,
            batch_size=end - start,
            N=self.N,
            d=self.d,
            seed_info={**self.seed_info, "slice": (start, end)},
        )

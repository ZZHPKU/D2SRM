from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from d2srm.pde.base import initial_state_tensor
from d2srm.sampler.batch import BrownianBatch


PATH_BANK_SCHEMA_VERSION = 1
UNION_GRID_N = 2800


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    view = tensor.numpy().view("uint8").reshape(-1)
    block_size = 64 * 1024 * 1024
    for start in range(0, view.size, block_size):
        digest.update(view[start : start + block_size])
    return digest.hexdigest()


def brownian_batch_sha256(batch: BrownianBatch) -> str:
    dW = batch.dW.detach().cpu().contiguous()
    X = batch.X.detach().cpu().contiguous()
    metadata = {
        "schema_version": 1,
        "dW_dtype": str(dW.dtype),
        "dW_shape": list(dW.shape),
        "X_dtype": str(X.dtype),
        "X_shape": list(X.shape),
        "h": float(batch.h),
    }
    digest = hashlib.sha256()
    # This legacy domain tag is part of persisted path-bank identity.
    digest.update(b"neural-j-fixed-validation-data-v1\0")
    digest.update(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    for tensor in (dW, X):
        view = tensor.numpy().view("uint8").reshape(-1)
        block_size = 64 * 1024 * 1024
        for start in range(0, view.size, block_size):
            digest.update(view[start : start + block_size])
    return digest.hexdigest()


def _normalize_x0(x0: float | Sequence[float], d: int) -> list[float]:
    if isinstance(x0, (int, float)) and not isinstance(x0, bool):
        return [float(x0)] * d
    values = [float(value) for value in x0]
    if len(values) != d:
        raise ValueError("x0 length must equal d")
    return values


def _atomic_torch_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_path_bank(
    path: str | Path,
    *,
    dW: torch.Tensor,
    split: str,
    seed: int,
    T: float,
    x0: float | Sequence[float],
    union_grid_N: int | None = None,
) -> dict[str, object]:
    if dW.device.type != "cpu" or dW.dtype != torch.float32 or dW.ndim != 3:
        raise ValueError("path-bank dW must be a CPU float32 tensor with shape [B,N,d]")
    batch_size, N, d = (int(value) for value in dW.shape)
    payload = {
        "schema_version": PATH_BANK_SCHEMA_VERSION,
        "split": str(split),
        "seed": int(seed),
        "T": float(T),
        "N": N,
        "d": d,
        "global_batch_size": batch_size,
        "dtype": "float32",
        "x0": _normalize_x0(x0, d),
        "union_grid_N": union_grid_N,
        "generation": "cpu_torch_generator_union_grid_v1",
        "dW_sha256": tensor_sha256(dW),
        "dW": dW.detach().contiguous(),
    }
    destination = Path(path).expanduser().resolve()
    _atomic_torch_save(payload, destination)
    return {
        key: value for key, value in payload.items() if key != "dW"
    } | {"path": str(destination), "file_sha256": sha256_file(destination)}


def load_path_bank(
    path: str | Path,
    *,
    expected_split: str | None = None,
    expected_paths: int | None = None,
    expected_N: int | None = None,
    expected_d: int | None = None,
    expected_T: float | None = None,
    expected_dtype: str = "float32",
) -> tuple[BrownianBatch, dict[str, object]]:
    source = Path(path).expanduser().resolve()
    raw = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise TypeError("path bank must contain a mapping")
    if raw.get("schema_version") != PATH_BANK_SCHEMA_VERSION:
        raise ValueError("unsupported path-bank schema_version")
    checks = {
        "split": expected_split,
        "global_batch_size": expected_paths,
        "N": expected_N,
        "d": expected_d,
        "dtype": expected_dtype,
    }
    for name, expected in checks.items():
        if expected is not None and raw.get(name) != expected:
            raise ValueError(
                f"path-bank {name} differs from expected value: {raw.get(name)!r} != {expected!r}"
            )
    if expected_T is not None and float(raw.get("T")) != float(expected_T):
        raise ValueError("path-bank T differs from expected value")
    dW = raw.get("dW")
    if not torch.is_tensor(dW):
        raise TypeError("path-bank dW must be a tensor")
    if dW.device.type != "cpu" or dW.dtype != torch.float32:
        raise ValueError("path-bank dW must be CPU float32")
    shape = (
        int(raw["global_batch_size"]),
        int(raw["N"]),
        int(raw["d"]),
    )
    if tuple(dW.shape) != shape:
        raise ValueError(f"path-bank dW shape differs from metadata: {tuple(dW.shape)} != {shape}")
    if tensor_sha256(dW) != raw.get("dW_sha256"):
        raise RuntimeError("path-bank dW hash mismatch")
    x0 = initial_state_tensor(
        raw["x0"], shape[2], device=torch.device("cpu"), dtype=dW.dtype
    )
    X = torch.empty(shape[0], shape[1] + 1, shape[2], dtype=dW.dtype)
    X[:, 0, :] = x0
    X[:, 1:, :] = x0.reshape(1, 1, shape[2]) + torch.cumsum(dW, dim=1)
    T = float(raw["T"])
    batch = BrownianBatch(
        dW=dW.detach(),
        X=X.detach(),
        t=torch.linspace(0.0, T, shape[1] + 1, dtype=dW.dtype),
        h=T / shape[1],
        batch_size=shape[0],
        N=shape[1],
        d=shape[2],
        seed_info={
            "split": raw["split"],
            "seed": int(raw["seed"]),
            "path_bank": str(source),
        },
    )
    metadata = {key: value for key, value in raw.items() if key != "dW"}
    metadata.update(
        {
            "path": str(source),
            "file_sha256": sha256_file(source),
            "X_sha256": tensor_sha256(X),
            "data_sha256": brownian_batch_sha256(batch),
        }
    )
    return batch, metadata


def generate_union_grid_path_banks(
    output_dir: str | Path,
    *,
    split: str,
    seed: int,
    path_count: int,
    d: int,
    T: float,
    x0: float | Sequence[float],
    target_N: Sequence[int],
    union_grid_N: int = UNION_GRID_N,
    path_chunk_size: int = 8,
) -> dict[int, dict[str, object]]:
    targets = sorted(set(int(value) for value in target_N))
    if path_count <= 0 or d <= 0 or path_chunk_size <= 0:
        raise ValueError("path_count, d and path_chunk_size must be positive")
    if not targets or any(value <= 0 or union_grid_N % value for value in targets):
        raise ValueError("each target N must be a positive divisor of union_grid_N")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    banks = {
        N: torch.empty(path_count, N, d, dtype=torch.float32) for N in targets
    }
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    fine_scale = math.sqrt(float(T) / union_grid_N)
    for start in range(0, path_count, path_chunk_size):
        count = min(path_chunk_size, path_count - start)
        fine = fine_scale * torch.randn(
            count,
            union_grid_N,
            d,
            generator=generator,
            dtype=torch.float32,
        )
        for N in targets:
            ratio = union_grid_N // N
            banks[N][start : start + count] = fine.reshape(
                count, N, ratio, d
            ).sum(dim=2)
        del fine
    result: dict[int, dict[str, object]] = {}
    for N in targets:
        path = output / f"{split}_seed_{seed}_N_{N}_paths_{path_count}.pt"
        result[N] = save_path_bank(
            path,
            dW=banks.pop(N),
            split=split,
            seed=seed,
            T=T,
            x0=x0,
            union_grid_N=union_grid_N,
        )
    return result


__all__ = [
    "PATH_BANK_SCHEMA_VERSION",
    "UNION_GRID_N",
    "brownian_batch_sha256",
    "generate_union_grid_path_banks",
    "load_path_bank",
    "save_path_bank",
    "sha256_file",
    "tensor_sha256",
]

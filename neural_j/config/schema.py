from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass
class PDEConfig:
    benchmark: str = "g_brownian"
    d: int = 100
    T: float = 1.0
    x0: list[float] | float = 0.0
    case_file: str | None = None
    case_seed: int | None = 20260709
    num_modes: int | None = 2
    phase_min_abs_sin: float | None = 0.1
    diagonal_abs_coefficient: float = 0.25


@dataclass
class GridConfig:
    N: int = 100


@dataclass
class SamplerConfig:
    global_batch_size: int = 64
    device_batch_size: int | None = None
    val_global_batch_size: int = 1024
    val_device_batch_size: int | None = None
    train_seed: int = 20260709
    val_seed: int = 20260710


@dataclass
class ModelConfig:
    mode: Literal["time_layers", "space_time"] = "time_layers"
    space_time_ansatz: Literal["plain", "hard_terminal"] = "plain"
    time_layer_layout: Literal["batched"] = "batched"
    initial_layer_mode: Literal["fixed_jet", "network"] = "fixed_jet"
    hidden_layers: int = 3
    width: int = 64
    activation: str = "centered_softplus"
    use_batch_mixing_layers: bool = False


@dataclass
class DerivativeConfig:
    backend: Literal["func"] = "func"
    driver_z_channel: Literal["none"] = "none"
    driver_hessian_channel: str = "diagonal_full"
    loss_trace_channel: Literal["diagonal_full_trace"] = "diagonal_full_trace"
    coordinate_chunk: int | None = None
    time_block_size: int | None = None


@dataclass
class LossConfig:
    terminal_mode: Literal["exact_terminal", "network_terminal"] = "exact_terminal"
    lambda_E: float = 0.0
    lambda_G: float = 0.0


@dataclass(frozen=True)
class LearningRateChange:
    start_step: int
    lr: float


@dataclass
class TrainConfig:
    optimizer: Literal["adam", "sgd"] = "adam"
    lr: float = 1e-3
    lr_schedule: list[LearningRateChange] = field(default_factory=list)
    steps: int = 500
    grad_clip: float | None = None


@dataclass
class ValidationConfig:
    frequency: int = 100
    include_full_hessian_final: bool = False


@dataclass
class RuntimeConfig:
    device: Literal["cuda", "cpu"] = "cuda"
    dtype: Literal["float64", "float32"] = "float32"
    amp: bool = False
    log_peak_memory: bool = True


@dataclass
class UnsafeConfig:
    allow_elu: bool = False
    allow_relu: bool = False


@dataclass
class ExperimentConfig:
    pde: PDEConfig = field(default_factory=PDEConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    derivative: DerivativeConfig = field(default_factory=DerivativeConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    unsafe: UnsafeConfig = field(default_factory=UnsafeConfig)

    @property
    def h(self) -> float:
        return self.pde.T / self.grid.N

    def to_dict(self) -> dict:
        return asdict(self)

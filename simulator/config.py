import dataclasses
from typing import Dict, Any

@dataclasses.dataclass
class HardwareConfig:
    name: str
    flops_tera: float
    memory_bandwidth_gb: float
    interconnect_bandwidth_gb: float

@dataclasses.dataclass
class ArchitectureConfig:
    rollout_fraction: float = 0.5  # For async, fraction of GPUs for rollout
    pipeline_chunks: int = 4       # For pipeline
    buffer_size: int = 100         # For async
    transfer_overhead_ms: float = 10.0

@dataclasses.dataclass
class SimulationConfig:
    architecture: str
    num_gpus: int
    model_size_billion: float
    rollout_batch_size: int
    training_batch_size: int
    hardware: HardwareConfig
    arch_config: ArchitectureConfig
    simulation_time_seconds: float = 3600.0

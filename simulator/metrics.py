import dataclasses
from typing import List

@dataclasses.dataclass
class Metrics:
    wall_clock_time: float
    total_samples_generated: int
    total_samples_trained: int
    gpu_utilization_percent: float
    throughput_samples_per_sec: float
    average_staleness: float
    bubble_ratio: float

    def to_dict(self):
        return dataclasses.asdict(self)

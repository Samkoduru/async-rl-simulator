import simpy
from simulator.config import SimulationConfig
from simulator.metrics import Metrics

class RLSimulation:
    def __init__(self, env: simpy.Environment, config: SimulationConfig):
        self.env = env
        self.config = config
        
        # Base timing models based on FLOPs and memory bandwidth
        # Simple approximations for the simulator
        flops_t = config.hardware.flops_tera * 1e12
        # Rough calc: model size * batch size * 2 for fwd, * 6 for bwd
        # Time = operations / flops
        ops_fwd = config.model_size_billion * 1e9 * config.rollout_batch_size * 2
        ops_train = config.model_size_billion * 1e9 * config.training_batch_size * 6
        
        self.rollout_time_sec = ops_fwd / flops_t
        self.training_time_sec = ops_train / flops_t
        
        # Transfer time
        weight_size_gb = config.model_size_billion * 2 / 1024  # assuming 2 bytes per param
        self.transfer_time_sec = weight_size_gb / config.hardware.interconnect_bandwidth_gb
        
        self.total_rollouts = 0
        self.total_trained = 0
        self.staleness_sum = 0
        self.staleness_count = 0
        self.gpu_active_time = [0.0] * config.num_gpus
        
    def record_activity(self, gpu_id: int, duration: float):
        self.gpu_active_time[gpu_id] += duration
        
    def get_metrics(self) -> Metrics:
        wall_clock = self.env.now
        if wall_clock == 0:
            return Metrics(0, 0, 0, 0, 0, 0, 0)
            
        total_active = sum(self.gpu_active_time)
        max_possible = self.config.num_gpus * wall_clock
        utilization = (total_active / max_possible) * 100 if max_possible > 0 else 0
        
        throughput = self.total_trained / wall_clock if wall_clock > 0 else 0
        avg_staleness = self.staleness_sum / self.staleness_count if self.staleness_count > 0 else 0
        bubble = 1.0 - (total_active / max_possible) if max_possible > 0 else 1.0
        
        return Metrics(
            wall_clock_time=wall_clock,
            total_samples_generated=self.total_rollouts,
            total_samples_trained=self.total_trained,
            gpu_utilization_percent=utilization,
            throughput_samples_per_sec=throughput,
            average_staleness=avg_staleness,
            bubble_ratio=bubble
        )

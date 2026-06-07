import simpy
from simulator.config import SimulationConfig, ArchitectureConfig, HardwareConfig
from simulator.hardware import get_hardware_configs
from run_simulation import run_sim

def sensitivity_analysis():
    hardware_configs = get_hardware_configs()
    hw_config = HardwareConfig(**hardware_configs["A100"])
    
    print("Sensitivity Analysis: Asynchronous RL Rollout Fraction")
    for frac in [0.2, 0.4, 0.6, 0.8]:
        config = SimulationConfig(
            architecture='async',
            num_gpus=32,
            model_size_billion=7.0,
            rollout_batch_size=16,
            training_batch_size=16,
            hardware=hw_config,
            arch_config=ArchitectureConfig(rollout_fraction=frac),
            simulation_time_seconds=60.0
        )
        metrics = run_sim('async', config)
        print(f"  Rollout Fraction: {frac:.1f} -> Throughput: {metrics.throughput_samples_per_sec:.2f} samples/sec, Staleness: {metrics.average_staleness:.2f}")

if __name__ == "__main__":
    sensitivity_analysis()

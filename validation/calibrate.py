import json
import simpy
from simulator.config import SimulationConfig, ArchitectureConfig, HardwareConfig
from simulator.hardware import get_hardware_configs
from run_simulation import run_sim

def calibrate():
    with open("validation/paper_results.json", "r") as f:
        papers = json.load(f)
        
    hardware_configs = get_hardware_configs()
    hw_config = HardwareConfig(**hardware_configs["A100"])
    
    # Base sync
    base_config = SimulationConfig(
        architecture='sync',
        num_gpus=32,
        model_size_billion=7.0,
        rollout_batch_size=16,
        training_batch_size=16,
        hardware=hw_config,
        arch_config=ArchitectureConfig(),
        simulation_time_seconds=60.0
    )
    sync_metrics = run_sim('sync', base_config)
    
    print("Calibration Results:")
    for name, data in papers.items():
        arch = data["architecture"]
        config = SimulationConfig(
            architecture=arch,
            num_gpus=data.get("gpus", 32),
            model_size_billion=7.0, # approximation
            rollout_batch_size=16,
            training_batch_size=16,
            hardware=hw_config,
            arch_config=ArchitectureConfig(),
            simulation_time_seconds=60.0
        )
        arch_metrics = run_sim(arch, config)
        
        sim_speedup = arch_metrics.throughput_samples_per_sec / sync_metrics.throughput_samples_per_sec if sync_metrics.throughput_samples_per_sec > 0 else 0
        paper_speedup = data["speedup"]
        error = abs(sim_speedup - paper_speedup) / paper_speedup * 100
        
        print(f"  {name} ({arch}):")
        print(f"    Paper speedup: {paper_speedup}x")
        print(f"    Sim speedup:   {sim_speedup:.2f}x")
        print(f"    Error:         {error:.1f}%")

if __name__ == "__main__":
    calibrate()

import json
import simpy
from simulator.config import SimulationConfig, ArchitectureConfig, HardwareConfig
from simulator.hardware import get_hardware_configs
from run_simulation import run_sim

def generate_data():
    hardware_configs = get_hardware_configs()
    hw_config = HardwareConfig(**hardware_configs["A100"])
    
    results = {}
    
    for arch in ['sync', 'async', 'pipeline', 'streaming']:
        config = SimulationConfig(
            architecture=arch,
            num_gpus=32,
            model_size_billion=7.0,
            rollout_batch_size=16,
            training_batch_size=16,
            hardware=hw_config,
            arch_config=ArchitectureConfig(),
            simulation_time_seconds=60.0
        )
        metrics = run_sim(arch, config)
        results[arch] = metrics.to_dict()
        
    with open("visualization/dashboard_data.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("Dashboard data generated at visualization/dashboard_data.json")

if __name__ == "__main__":
    generate_data()

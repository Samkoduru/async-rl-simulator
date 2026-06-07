import simpy
import argparse
from simulator.config import SimulationConfig, ArchitectureConfig, HardwareConfig
from simulator.hardware import get_hardware_configs
from simulator.architectures import SynchronousRL, AsynchronousRL, PipelineRL, StreamingRL

def run_sim(arch_name, config):
    env = simpy.Environment()
    
    if arch_name == 'sync':
        sim = SynchronousRL(env, config)
    elif arch_name == 'async':
        sim = AsynchronousRL(env, config)
    elif arch_name == 'pipeline':
        sim = PipelineRL(env, config)
    elif arch_name == 'streaming':
        sim = StreamingRL(env, config)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
        
    env.process(sim.run())
    env.run(until=config.simulation_time_seconds)
    
    return sim.get_metrics()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', type=str, default='sync', choices=['sync', 'async', 'pipeline', 'streaming'])
    parser.add_argument('--gpus', type=int, default=8)
    parser.add_argument('--hw', type=str, default='A100')
    args = parser.parse_args()
    
    hw_config_dict = get_hardware_configs()[args.hw]
    hw_config = HardwareConfig(**hw_config_dict)
    
    config = SimulationConfig(
        architecture=args.arch,
        num_gpus=args.gpus,
        model_size_billion=7.0,
        rollout_batch_size=16,
        training_batch_size=16,
        hardware=hw_config,
        arch_config=ArchitectureConfig(),
        simulation_time_seconds=100.0
    )
    
    metrics = run_sim(args.arch, config)
    print(f"Metrics for {args.arch}:")
    for k, v in metrics.to_dict().items():
        print(f"  {k}: {v:.4f}")

import simpy
from simulator.core import RLSimulation

class StreamingRL(RLSimulation):
    def run(self):
        # AsyncFlow style
        # Rollout and training run continuously, interacting via a stream buffer
        
        num_rollout_gpus = int(self.config.num_gpus * self.config.arch_config.rollout_fraction)
        num_train_gpus = self.config.num_gpus - num_rollout_gpus
        
        # Sub-sample scheduling simulation
        chunk_time_fwd = self.rollout_time_sec / 10
        chunk_time_bwd = self.training_time_sec / 10
        
        def stream_worker(gpu_id: int, is_rollout: bool):
            while self.env.now < self.config.simulation_time_seconds:
                t = chunk_time_fwd if is_rollout else chunk_time_bwd
                yield self.env.timeout(t)
                self.record_activity(gpu_id, t)
                if is_rollout:
                    self.total_rollouts += self.config.rollout_batch_size / 10
                else:
                    self.total_trained += self.config.training_batch_size / 10
                    self.staleness_sum += 0.1
                    self.staleness_count += 1
                    
        for i in range(self.config.num_gpus):
            self.env.process(stream_worker(i, i < num_rollout_gpus))
            
        yield self.env.timeout(self.config.simulation_time_seconds)

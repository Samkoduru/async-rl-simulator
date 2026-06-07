import simpy
from simulator.core import RLSimulation

class SynchronousRL(RLSimulation):
    def run(self):
        while self.env.now < self.config.simulation_time_seconds:
            # Phase 1: Rollout
            # All GPUs generate rollouts
            yield self.env.timeout(self.rollout_time_sec)
            for i in range(self.config.num_gpus):
                self.record_activity(i, self.rollout_time_sec)
            self.total_rollouts += self.config.rollout_batch_size * self.config.num_gpus
            
            # Phase 2: Train
            # All GPUs train
            yield self.env.timeout(self.training_time_sec)
            for i in range(self.config.num_gpus):
                self.record_activity(i, self.training_time_sec)
            self.total_trained += self.config.training_batch_size * self.config.num_gpus
            
            self.staleness_sum += 0  # Sync has 0 staleness
            self.staleness_count += 1

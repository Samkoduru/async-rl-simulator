import simpy
from simulator.core import RLSimulation

class PipelineRL(RLSimulation):
    def run(self):
        chunks = self.config.arch_config.pipeline_chunks
        chunk_rollout_time = self.rollout_time_sec / chunks
        chunk_train_time = self.training_time_sec / chunks
        
        while self.env.now < self.config.simulation_time_seconds:
            # Simulate a pipeline where forward and backward passes overlap
            # Time to complete a full pipeline is max(fwd, bwd) + startup
            pipe_stage_time = max(chunk_rollout_time, chunk_train_time)
            total_time = pipe_stage_time * chunks + pipe_stage_time * (self.config.num_gpus - 1)
            
            yield self.env.timeout(total_time)
            
            # Active time per GPU is roughly the sum of rollout and train time
            for i in range(self.config.num_gpus):
                self.record_activity(i, self.rollout_time_sec + self.training_time_sec)
                
            self.total_rollouts += self.config.rollout_batch_size * self.config.num_gpus
            self.total_trained += self.config.training_batch_size * self.config.num_gpus
            
            self.staleness_sum += 0.5  # Low staleness
            self.staleness_count += 1

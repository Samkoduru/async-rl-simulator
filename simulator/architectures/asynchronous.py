import simpy
from simulator.core import RLSimulation

class AsynchronousRL(RLSimulation):
    def run(self):
        num_rollout_gpus = int(self.config.num_gpus * self.config.arch_config.rollout_fraction)
        num_train_gpus = self.config.num_gpus - num_rollout_gpus
        
        buffer = simpy.Store(self.env, capacity=self.config.arch_config.buffer_size)
        policy_version = 0
        
        def rollout_worker(gpu_id: int):
            while self.env.now < self.config.simulation_time_seconds:
                yield self.env.timeout(self.rollout_time_sec)
                self.record_activity(gpu_id, self.rollout_time_sec)
                
                # Try to put data in buffer
                try:
                    yield buffer.put((policy_version, self.config.rollout_batch_size))
                    self.total_rollouts += self.config.rollout_batch_size
                except simpy.Interrupt:
                    pass
                    
        def train_worker(gpu_ids: list):
            nonlocal policy_version
            while self.env.now < self.config.simulation_time_seconds:
                # Wait for enough data
                items = []
                for _ in range(num_train_gpus):
                    item = yield buffer.get()
                    items.append(item)
                
                # Train
                yield self.env.timeout(self.training_time_sec)
                for gpu_id in gpu_ids:
                    self.record_activity(gpu_id, self.training_time_sec)
                
                trained_samples = sum(batch_size for _, batch_size in items)
                self.total_trained += trained_samples
                
                # Calculate staleness
                for version, _ in items:
                    self.staleness_sum += (policy_version - version)
                    self.staleness_count += 1
                
                policy_version += 1
                
                # Transfer weights
                yield self.env.timeout(self.transfer_time_sec)
        
        for i in range(num_rollout_gpus):
            self.env.process(rollout_worker(i))
            
        self.env.process(train_worker(list(range(num_rollout_gpus, self.config.num_gpus))))

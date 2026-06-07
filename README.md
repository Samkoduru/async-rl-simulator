# Async RL Simulator 🚀

> Discrete-event simulator for modeling and visualizing Reinforcement Learning training architectures (Synchronous, Asynchronous, Pipeline, Streaming) to understand throughput/quality tradeoffs.

![Simulator Demo](https://via.placeholder.com/800x400.png?text=Animated+Dashboard+Demo)

## ✨ Key Features

- **CPU-Based Simulation**: Accurately models GPU workloads, network transfers, and synchronization barriers using SimPy.
- **Multiple Architectures**: Supports Baseline Sync, AReaL-style Async, PipelineRL, and AsyncFlow Streaming architectures.
- **Hardware Profiling**: Model runs on different profiles (A100, H100, RTX 4090) with FLOPs and bandwidth constraints.
- **Tradeoff Analysis**: Evaluates throughput (samples/sec) vs. staleness vs. GPU utilization.
- **Premium Dashboard**: Interactive D3.js visualizer with dark mode and smooth animations.

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/Samkoduru/async-rl-simulator.git
cd async-rl-simulator

# Install dependencies
pip install -r requirements.txt

# Run simulation
python run_simulation.py --arch async --gpus 32 --hw A100

# Generate data for the dashboard
python generate_dashboard_data.py
```

To view the dashboard, open `visualization/index.html` in your browser.

## 🏗️ Architecture Diagrams

```mermaid
graph TD
    subgraph Synchronous
        R1[Rollout] --> T1[Train]
        R2[Rollout] --> T2[Train]
    end
    subgraph Asynchronous
        R3[Rollout Worker] --> |Async Buffer| T3[Train Worker]
    end
    subgraph Pipeline
        R4[Microbatch 1] --> T4[Microbatch 1]
        R5[Microbatch 2] --> T5[Microbatch 2]
    end
```

## 📊 The Architectures

1. **Synchronous**: Baseline where all GPUs perform rollouts, sync, and then all train. Causes significant idle time (bubble).
2. **Asynchronous (AReaL)**: Separates rollout and training into different GPU pools. Uses an async buffer. High throughput, but introduces staleness. Target: 2.77x speedup.
3. **Pipeline (PipelineRL)**: Micro-batch pipelining. Next batch generates while current trains. Near on-policy, ~2x speedup.
4. **Streaming (AsyncFlow)**: Continuous streams of execution with dynamic load balancing. Sub-sample granularity.

## 📄 References

- **AReaL**: Asynchronous Reinforcement Learning for LLMs.
- **PipelineRL**: Pipelined distributed RL.
- **AsyncFlow**: Streaming architectures for RL on NPUs.

---

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

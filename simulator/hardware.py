from typing import Dict, Any

def get_hardware_configs() -> Dict[str, Dict[str, Any]]:
    return {
        "A100": {
            "name": "A100",
            "flops_tera": 312,
            "memory_bandwidth_gb": 1555,
            "interconnect_bandwidth_gb": 600
        },
        "H100": {
            "name": "H100",
            "flops_tera": 989,
            "memory_bandwidth_gb": 3350,
            "interconnect_bandwidth_gb": 900
        },
        "consumer": {
            "name": "RTX_4090",
            "flops_tera": 82,
            "memory_bandwidth_gb": 1008,
            "interconnect_bandwidth_gb": 32
        }
    }

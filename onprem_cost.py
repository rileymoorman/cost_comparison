"""On-prem monthly cost: amortized hardware + power + colo + staff.

See SPEC.md SS2.5: GPU count is a range (gpu_count_low/gpu_count_high) derived
from real per-GPU throughput benchmarks applied to the workload's daily token
volume -- not mirrored from SageMaker's instance count. "low" is the optimized
throughput case, "high" is the unoptimized baseline case; both are scaled by
workload.growth_factor for growth scenarios (SS2.8). Nodes are bought in whole
8-GPU units, and GPUs are bridged in NVLink pairs (SS2.6) -- both node overhead
and bridge cost are paid per whole unit either way.
"""

import math


def _cost_for_gpu_count(workload, onprem, num_gpus):
    num_nodes = math.ceil(num_gpus / onprem.gpus_per_node)
    num_pairs = math.ceil(num_gpus / 2)

    gpu_capex = num_gpus * onprem.gpu_unit_price
    bridge_capex = num_pairs * onprem.nvlink_bridge_price_per_pair
    node_capex = num_nodes * onprem.node_overhead_price
    network_capex = num_nodes * onprem.network_hardware_price_per_node
    total_capex = gpu_capex + bridge_capex + node_capex + network_capex
    hardware_cost = total_capex / (onprem.amortization_years * 12)

    total_power_kw = (num_gpus * onprem.gpu_tdp_watts * onprem.host_overhead_factor) / 1_000
    hours_per_month = workload.uptime_hours_per_day * workload.days_per_month
    power_cost = total_power_kw * onprem.power_cost_per_kwh * hours_per_month

    colo_cost = total_power_kw * onprem.colo_price_per_kw_month

    staff_cost = onprem.staff_hours_per_month * onprem.staff_hourly_cost

    return {
        "num_nodes": num_nodes,
        "num_gpus": num_gpus,
        "num_pairs": num_pairs,
        "gpu_capex": gpu_capex,
        "bridge_capex": bridge_capex,
        "node_capex": node_capex,
        "network_capex": network_capex,
        "total_capex": total_capex,
        "total_power_kw": total_power_kw,
        "hardware_cost": hardware_cost,
        "power_cost": power_cost,
        "colo_cost": colo_cost,
        "staff_cost": staff_cost,
        "total_cost": hardware_cost + power_cost + colo_cost + staff_cost,
    }


def monthly_cost(workload, onprem):
    low_num_gpus = math.ceil(onprem.gpu_count_low * workload.growth_factor)
    high_num_gpus = math.ceil(onprem.gpu_count_high * workload.growth_factor)

    return {
        "low": _cost_for_gpu_count(workload, onprem, low_num_gpus),
        "high": _cost_for_gpu_count(workload, onprem, high_num_gpus),
    }

"""Workload and platform parameters for the LLM deployment cost comparison.

Pricing constants (rates pulled from real AWS invoices/quotes/pricing pages) live
in data/pricing.json and are loaded here. Everything else in this file is a
workload assumption or a sizing choice layered on top of that pricing -- edit
these to match your actual scenario. See SPEC.md for the reasoning behind each
one, especially SPEC.md SS2 (Scope Decisions).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PRICING_PATH = Path(__file__).parent / "data" / "pricing.json"

with open(PRICING_PATH) as _f:
    PRICING = json.load(_f)


@dataclass
class WorkloadConfig:
    """A nightly batch/offline processing job, not live user-facing traffic.

    See SPEC.md SS2.2: requests_per_day is documents-per-run, and
    uptime_hours_per_day is the length of the processing window used for
    SageMaker's feasibility check and baked into on-prem's benchmark sizing.
    """

    # Follow-on (steady-state production) volume: 21.4B input / 715M output tokens
    # per day, implied as ~11,234 DBQs/day (input-token-derived; the output-token
    # total implies ~11,247/day -- a ~0.1% rounding difference between the two
    # source figures, immaterial at this scale).
    requests_per_day: int = 11_234
    # Per-DBQ token averages (measured), not the earlier placeholder estimate.
    avg_input_tokens: int = 1_904_875
    avg_output_tokens: int = 63_572
    # Processing window: 3:30 PM - 8:00 AM.
    uptime_hours_per_day: float = 16.5
    days_per_month: int = 30
    # The 21.4B input / 715M output daily-token figures are a floor, not a
    # ceiling -- this scales volume for growth scenarios. 1.0 = base case, 2.0 =
    # double volume. Bedrock absorbs growth automatically (pure per-token
    # billing); SageMaker/On-Prem have fixed capacity sized to the base case,
    # so growth requires deliberate re-provisioning. See SPEC.md SS2.8.
    growth_factor: float = 1.0


# Actual current daily volume ("a good day"), vs. the follow-on/projected volume
# above that on-prem's GPU count is benchmarked against -- same per-DBQ token
# averages apply (WorkloadConfig.avg_input_tokens/avg_output_tokens). Used by
# compare.py to show current cost alongside projected cost: Bedrock/SageMaker
# scale down to this volume, while on-prem's fixed capacity does not change.
CURRENT_REQUESTS_PER_DAY = 180


@dataclass
class BedrockConfig:
    """See SPEC.md SS2.3: GovCloud has no Provisioned Throughput for this model,
    so batch inference (a documented 50% discount off on-demand) is the discount
    lever instead. bedrock_cost.monthly_cost() returns both on-demand and batch
    totals so they can be shown side by side.
    """

    model: str = PRICING["bedrock"]["model"]
    input_price_per_1k: float = PRICING["bedrock"]["on_demand"]["input_price_per_1k_tokens"]
    output_price_per_1k: float = PRICING["bedrock"]["on_demand"]["output_price_per_1k_tokens"]
    batch_input_price_per_1k: float = PRICING["bedrock"]["batch"]["input_price_per_1k_tokens"]
    batch_output_price_per_1k: float = PRICING["bedrock"]["batch"]["output_price_per_1k_tokens"]
    # Not available for this model in GovCloud as of the pricing pull date; kept
    # for parameter-schema parity with the assignment spec. See SPEC.md SS2.3/SS4.2.
    provisioned_model_units: Optional[int] = None


@dataclass
class SageMakerConfig:
    """See SPEC.md SS2.4: compute hours are derived from DBQ throughput (how many
    DBQs one instance can process per hour), not a fixed instance count/uptime.
    """

    instance_type: str = PRICING["sagemaker"]["instance_type"]
    instance_hourly_cost: float = PRICING["sagemaker"]["instance_hourly_cost"]
    # One ml.g6e.12xlarge instance can process 36 DBQs/hour (measured throughput
    # assumption, not a computed figure). Drives compute_hours in sagemaker_cost.py.
    dbqs_per_hour_per_instance: float = 36.0
    # gpt-oss-120b MXFP4 weights (~61GB) plus tokenizer/config/safetensors overhead.
    s3_model_size_gb: float = 65.0
    s3_storage_price_per_gb_month: float = PRICING["sagemaker"]["s3_storage_price_per_gb_month"]
    data_transfer_in_price_per_gb: float = PRICING["sagemaker"]["data_transfer_in_price_per_gb"]
    data_transfer_out_price_per_gb: float = PRICING["sagemaker"]["data_transfer_out_price_per_gb"]


@dataclass
class OnPremConfig:
    """See SPEC.md SS2.5: GPU count is a range derived from real per-GPU
    throughput benchmarks applied to the workload's daily token volume, not
    mirrored from SageMaker's instance count. gpu_unit_price and gpu_tdp_watts
    are PER GPU, multiplied out by gpu_count_low/gpu_count_high (scaled by
    growth_factor) in onprem_cost.py.
    """

    gpu_model: str = PRICING["onprem"]["gpu_model"]
    gpu_unit_price: float = PRICING["onprem"]["gpu_unit_price"]
    gpu_tdp_watts: float = PRICING["onprem"]["gpu_tdp_watts"]
    # Low bound: 372,306 tok/s required aggregate throughput (22,115,000,000
    # daily tokens / 59,400s processing window) / 17,246 tok/s/GPU (optimized:
    # vLLM --async-scheduling -tp 2, "Long Prompt" case, normalized per GPU) =
    # 21.59 -> ceil = 22. High bound: same 372,306 tok/s / 6,095 tok/s/GPU
    # (unoptimized baseline: vLLM, no optimizations, single GPU, "ShareGPT"
    # mixed-conversation case) = 61.09 -> 61. Both throughput figures: GPUStack.ai
    # Inference Performance Lab, "Optimizing GPT-OSS-120B Throughput on NVIDIA
    # H100 GPUs" (docs.gpustack.ai/latest/performance-lab/gpt-oss-120b/h100/),
    # pulled 2026-07-16. This is an optimization-outcome range (best case vs.
    # worst case for the optimization work), not a hardware-granularity or
    # concurrency-guess range. See SPEC.md SS2.5.
    gpu_count_low: int = 22
    gpu_count_high: int = 61
    # The 17,246 tok/s/GPU figure behind gpu_count_low was benchmarked at tp=2 on
    # H100 SXM (NVLink, 900 GB/s). This project uses PCIe H100 + NVLink Bridge
    # per pair (~600 GB/s) instead of SXM (see SS2.6), so 17,246 tok/s/GPU should
    # be treated as an optimistic upper bound for the bridged-PCIe scenario, not
    # a guaranteed match to the SXM benchmark it came from.
    nvlink_bridge_price_per_pair: float = PRICING["onprem"]["nvlink_bridge_price_per_pair"]
    # Used to bin-pack GPUs into physical server nodes (H100s racked in 8-GPU
    # DGX/HGX-class servers); GPU count rounds up to whole nodes.
    gpus_per_node: int = 8
    # Non-GPU cost per node (chassis, CPU/RAM, storage), estimated as 40% of the
    # node's total GPU cost -- see data/pricing.json onprem.node_overhead_note
    # for sourcing.
    node_overhead_price: float = PRICING["onprem"]["node_overhead_price"]
    # Per-node inter-node NIC + cable -- see data/pricing.json
    # onprem.network_hardware_note for sourcing. Priced per node, not per GPU:
    # the MoE architecture doesn't need NVLink-class bandwidth across nodes
    # (only within a tp=2 pair, handled by the NVLink Bridge above), and the
    # input-token-heavy workload spends most compute in prefill (parallelizable,
    # low inter-node chatter) rather than decode. See SPEC.md SS2.7.
    network_hardware_price_per_node: float = PRICING["onprem"]["network_hardware_price_per_node"]
    amortization_years: float = 4.0
    # CPU/RAM/fans/PSU overhead plus datacenter cooling (PUE) on top of raw GPU
    # TDP -- see data/pricing.json onprem.host_overhead_factor_note for sourcing.
    host_overhead_factor: float = PRICING["onprem"]["host_overhead_factor"]
    power_cost_per_kwh: float = PRICING["onprem"]["power_cost_per_kwh"]
    # Blends the Digital Realty quote's $312/kW MRC with its $6,554 one-time setup
    # (amortized over the 36-month initial term) -- see data/pricing.json onprem.colo_quote.
    colo_price_per_kw_month: float = PRICING["onprem"]["colo_price_per_kw_month"]
    # ASSUMPTION, not sourced -- replace with your real estimate.
    staff_hours_per_month: float = 20.0
    # Fully-loaded ML/infra engineer rate -- see data/pricing.json
    # onprem.staff_hourly_cost_note for sourcing.
    staff_hourly_cost: float = PRICING["onprem"]["staff_hourly_cost"]

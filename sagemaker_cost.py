"""SageMaker monthly cost: instance hours + S3 storage + data transfer.

See SPEC.md SS2.4: compute-hours needed (DBQs/day / throughput per instance,
scaled by growth_factor per SS2.8) are compared against the daily processing
window to size num_instances. Two billing modes are supported via always_on:

- always_on=False (default): bills exactly the compute-hours needed
  (compute_hours_needed * instance_hourly_cost * days_per_month) -- the target
  state once the endpoint is turned on/off around actual demand.
- always_on=True: bills each needed instance as hosted continuously, 24 hrs/day
  (num_instances * instance_hourly_cost * 24 * days_per_month) -- today's
  actual behavior, confirmed against a real May 2026 GovCloud invoice showing
  ml.g6e.12xlarge billed for 799.298 hours in a 744-hour month (not scaled down
  between batch runs). compare.py uses always_on=True only for the Current
  scenario, since that's what's actually deployed today; the Projected scenario
  models the on/off elastic billing this project is moving toward.
"""

import math

# Rough average bytes-per-token for sizing request/response payloads -- a planning
# estimate, not a measured figure. See SPEC.md SS7.
BYTES_PER_TOKEN_ESTIMATE = 4

HOURS_PER_DAY = 24


def monthly_cost(workload, sagemaker, always_on=False):
    scaled_requests_per_day = workload.requests_per_day * workload.growth_factor
    compute_hours_needed = scaled_requests_per_day / sagemaker.dbqs_per_hour_per_instance
    num_instances = math.ceil(compute_hours_needed / workload.uptime_hours_per_day)

    if always_on:
        compute_cost = num_instances * sagemaker.instance_hourly_cost * HOURS_PER_DAY * workload.days_per_month
    else:
        compute_cost = compute_hours_needed * sagemaker.instance_hourly_cost * workload.days_per_month

    storage_cost = sagemaker.s3_model_size_gb * sagemaker.s3_storage_price_per_gb_month

    total_input_tokens = scaled_requests_per_day * workload.avg_input_tokens * workload.days_per_month
    total_output_tokens = scaled_requests_per_day * workload.avg_output_tokens * workload.days_per_month
    data_in_gb = (total_input_tokens * BYTES_PER_TOKEN_ESTIMATE) / 1e9
    data_out_gb = (total_output_tokens * BYTES_PER_TOKEN_ESTIMATE) / 1e9
    data_transfer_cost = (
        data_in_gb * sagemaker.data_transfer_in_price_per_gb
        + data_out_gb * sagemaker.data_transfer_out_price_per_gb
    )

    return {
        "compute_hours_needed": compute_hours_needed,
        "num_instances": num_instances,
        "always_on": always_on,
        "compute_cost": compute_cost,
        "storage_cost": storage_cost,
        "data_transfer_cost": data_transfer_cost,
        "total_cost": compute_cost + storage_cost + data_transfer_cost,
    }

"""Bedrock monthly cost for gpt-oss-120b batch inference (GovCloud).

See SPEC.md SS2.3: GovCloud has no Provisioned Throughput for this model, so this
computes cost under both on-demand and batch-inference pricing (a documented 50%
discount off on-demand) so callers can show both side by side.

See SPEC.md SS2.8: Bedrock has no fixed capacity to resize, so growth_factor
scales total token volume linearly with no other changes needed -- this is the
platform's structural advantage under growing/uncertain volume.
"""


def _cost_for_rates(total_input_tokens, total_output_tokens, input_price_per_1k, output_price_per_1k):
    input_cost = (total_input_tokens / 1_000) * input_price_per_1k
    output_cost = (total_output_tokens / 1_000) * output_price_per_1k
    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def monthly_cost(workload, bedrock):
    scaled_requests_per_day = workload.requests_per_day * workload.growth_factor
    total_input_tokens = scaled_requests_per_day * workload.avg_input_tokens * workload.days_per_month
    total_output_tokens = scaled_requests_per_day * workload.avg_output_tokens * workload.days_per_month

    return {
        "on_demand": _cost_for_rates(
            total_input_tokens, total_output_tokens,
            bedrock.input_price_per_1k, bedrock.output_price_per_1k,
        ),
        "batch": _cost_for_rates(
            total_input_tokens, total_output_tokens,
            bedrock.batch_input_price_per_1k, bedrock.batch_output_price_per_1k,
        ),
    }

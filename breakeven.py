"""On-prem investment analysis: capex payback period and Bedrock breakeven volume.

On-prem's monthly cost (onprem_cost.py) already amortizes hardware capex evenly
over amortization_years for accounting purposes, but that doesn't answer the
actual investment question: how long would it take for the money saved by not
paying Bedrock's bill to pay back the upfront hardware spend, and at what DBQ
volume does Bedrock's linear per-token cost cross the (fixed, volume-independent)
on-prem monthly cost. Both figures are computed at WorkloadConfig's projected
volume -- see SPEC.md SS9.
"""

import bedrock_cost
import onprem_cost
from config import BedrockConfig, OnPremConfig, WorkloadConfig


def analyze(workload, bedrock, onprem):
    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    rows = []
    for bound in ("low", "high"):
        o = onprem_result[bound]
        monthly_opex = o["power_cost"] + o["colo_cost"] + o["staff_cost"]

        for mode in ("batch", "on_demand"):
            b = bedrock_result[mode]
            savings_per_month = b["total_cost"] - monthly_opex
            payback_months = o["total_capex"] / savings_per_month if savings_per_month > 0 else None
            breakeven_dbqs_per_day = o["total_cost"] / (b["total_cost"] / workload.requests_per_day)

            rows.append({
                "bound": bound,
                "num_gpus": o["num_gpus"],
                "total_capex": o["total_capex"],
                "monthly_opex": monthly_opex,
                "onprem_total_cost": o["total_cost"],
                "bedrock_mode": mode,
                "bedrock_monthly": b["total_cost"],
                "savings_per_month": savings_per_month,
                "payback_months": payback_months,
                "breakeven_dbqs_per_day": breakeven_dbqs_per_day,
            })
    return rows


def print_report(rows, workload):
    print(
        f"\nOn-Prem investment analysis (sized against {workload.requests_per_day:,} "
        f"DBQs/day projected volume)"
    )
    print("=" * 100)

    for bound in ("low", "high"):
        bound_rows = [r for r in rows if r["bound"] == bound]
        r0 = bound_rows[0]
        print(
            f"\nOn-Prem {bound.capitalize()} ({r0['num_gpus']} GPUs) -- "
            f"capex ${r0['total_capex']:,.2f}, monthly opex ${r0['monthly_opex']:,.2f} "
            f"(power+colo+staff), full monthly cost ${r0['onprem_total_cost']:,.2f}"
        )
        for r in bound_rows:
            if r["payback_months"] is None:
                payback_str = "never — opex alone exceeds Bedrock's bill at this volume"
            else:
                payback_str = f"{r['payback_months']:.1f} mo ({r['payback_months'] / 12:.2f} yr)"
            print(
                f"  vs. Bedrock {r['bedrock_mode']:<10} (${r['bedrock_monthly']:>12,.2f}/mo): "
                f"payback = {payback_str:<45} "
                f"breakeven volume = {r['breakeven_dbqs_per_day']:,.0f} DBQs/day"
            )

    print(
        "\nBelow each breakeven volume, Bedrock is cheaper than that on-prem bound; "
        "above it, the (already-built, fixed-cost) on-prem cluster is cheaper. "
        "Payback assumes the projected volume above is actually reached and sustained "
        "for the full payback period -- at today's much lower actual volume, on-prem's "
        "opex alone may already exceed Bedrock's bill, in which case payback never occurs.\n"
    )


def main():
    workload = WorkloadConfig()
    bedrock = BedrockConfig()
    onprem = OnPremConfig()

    rows = analyze(workload, bedrock, onprem)
    print_report(rows, workload)


if __name__ == "__main__":
    main()

"""Cumulative total cost since deployment start, all five pricing modes, at
WorkloadConfig's Projected volume. Unlike dbq_sensitivity.py (cost vs. DBQ
volume, a single month) or compare.py (one month's snapshot), this sweeps
calendar time: Bedrock and SageMaker have no upfront cost, so their cumulative
lines start at $0 and climb at their monthly rate. On-Prem pays its full capex
immediately at month 0 -- a vertical jump -- then climbs only at its opex rate
(power + colo + staff; the amortized hardware line is dropped here since the
capex is now counted directly as a lump sum, not smoothed over
amortization_years). Where a rising cloud line crosses a stepped-up on-prem
line is the actual payback period -- the same figure breakeven.py computes
analytically; find_crossing() still reports it to the console, just without
chart annotations cluttering the lines themselves.
"""

from pathlib import Path

import matplotlib.pyplot as plt

import bedrock_cost
import onprem_cost
import sagemaker_cost
from config import BedrockConfig, OnPremConfig, SageMakerConfig, WorkloadConfig

# Same scheme as full_cost_chart.py/dbq_sensitivity.py -- Bedrock's two modes
# get purple/green, SageMaker gets light blue, and On-Prem's two bounds share
# the gray slot at two tints.
SERIES_COLORS = {
    "Bedrock (Batch)": "#7b3f9e",  # purple
    "Bedrock (Normal)": "#2e8b57",  # green
    "SageMaker": "#8fc3e8",  # light blue
    "On-Prem (Low)": "#6e6e6e",  # gray
    "On-Prem (High)": "#b7b7b7",  # light gray
}
CHART_SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

MAX_MONTHS = 60  # 5 years -- covers the slowest payback case (~4.4 yrs) with margin


def cumulative_curve(bedrock, sagemaker, onprem, workload):
    months = list(range(0, MAX_MONTHS + 1))

    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker, always_on=False)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    totals = {
        "Bedrock (Batch)": [bedrock_result["batch"]["total_cost"] * m for m in months],
        "Bedrock (Normal)": [bedrock_result["on_demand"]["total_cost"] * m for m in months],
        "SageMaker": [sagemaker_result["total_cost"] * m for m in months],
    }
    for bound in ("low", "high"):
        o = onprem_result[bound]
        capex = o["total_capex"]
        opex_monthly = o["power_cost"] + o["colo_cost"] + o["staff_cost"]
        totals[f"On-Prem ({bound.capitalize()})"] = [capex + opex_monthly * m for m in months]

    return months, totals


def find_crossing(months, totals_a, totals_b):
    for i in range(1, len(months)):
        prev_diff = totals_a[i - 1] - totals_b[i - 1]
        curr_diff = totals_a[i] - totals_b[i]
        if prev_diff >= 0 > curr_diff or prev_diff <= 0 < curr_diff:
            return months[i]
    return None


def render_chart(months, totals, workload):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    for label, color in SERIES_COLORS.items():
        ax.plot(months, totals[label], color=color, linewidth=2, label=label)

    ymax = max(max(series) for series in totals.values()) * 1.08
    ax.set_ylim(0, ymax)

    ax.set_xlabel("Months since deployment", color=SECONDARY_INK)
    ax.set_ylabel("Cumulative Cost Since Deployment (USD)", color=SECONDARY_INK)
    ax.set_title(
        f"Cumulative Cost Over Time (gpt-oss-120b, GovCloud)\n"
        f"at Projected volume, {workload.requests_per_day:,} DBQs/day",
        color=PRIMARY_INK, fontsize=12, pad=16,
    )

    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=9)
    ax.tick_params(axis="y", colors=MUTED_INK, labelsize=9)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)

    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=SECONDARY_INK)

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    chart_path = output_dir / "cumulative_cost_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


def main():
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()
    workload = WorkloadConfig()

    months, totals = cumulative_curve(bedrock, sagemaker, onprem, workload)
    render_chart(months, totals, workload)

    for label in ("On-Prem (Low)", "On-Prem (High)"):
        payback_month = find_crossing(months, totals["Bedrock (Batch)"], totals[label])
        if payback_month is not None:
            print(f"{label} cumulative cost drops below Bedrock (Batch) cumulative cost at ~month {payback_month} ({payback_month / 12:.2f} yrs).")
        else:
            print(f"No {label}/Bedrock (Batch) crossing found in the 0-{MAX_MONTHS} month range.")


if __name__ == "__main__":
    main()

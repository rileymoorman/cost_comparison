"""Monthly cost vs. daily DBQ volume, all four pricing modes: Bedrock (batch and
on-demand, per-token) and SageMaker (billed on actual compute-hours needed) both
scale continuously with swept volume, while On-Prem is fixed capacity sized
independently from benchmarked throughput (gpu_count_low/high, SS2.5) and does
not respond to this sweep at all -- it renders as flat lines, which is the
point: fixed on-prem hardware costs the same regardless of day-to-day DBQ
volume, only changing under a deliberate re-provisioning at a new
growth_factor (SS2.8). Sweeps WorkloadConfig.requests_per_day. See SPEC.md SS2.2.

On-Prem's flat lines only show the amortized monthly hardware cost (capex
spread over amortization_years, see onprem_cost.py) -- they don't show the
upfront capex itself. A vertical "breakeven" line where a swept Bedrock/
SageMaker curve crosses one of those flat lines would imply the two are
equally available at that volume, which isn't true -- on-prem requires
committing the capex regardless of where you are on the x-axis. So this chart
skips breakeven/crossover markers for On-Prem entirely; see breakeven.py for
the payback-period and breakeven-volume analysis that properly accounts for
that capex, and full_cost_chart.py for the upfront-capex-included totals.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

import bedrock_cost
import onprem_cost
import sagemaker_cost
from config import BedrockConfig, OnPremConfig, SageMakerConfig, WorkloadConfig

# Same scheme as full_cost_chart.py -- Bedrock's two modes get purple/green
# (navy/blue were too close in value to tell apart at a glance), SageMaker
# gets light blue, and On-Prem's two bounds share the gray slot at two tints.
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

MAX_DBQS_PER_DAY = 20_000
STEP = 250


def cost_curve(bedrock, sagemaker, onprem):
    dbqs_per_day = list(range(0, MAX_DBQS_PER_DAY + 1, STEP))
    totals = {label: [] for label in SERIES_COLORS}

    for n in dbqs_per_day:
        workload = replace(WorkloadConfig(), requests_per_day=n)

        bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
        sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker)
        onprem_result = onprem_cost.monthly_cost(workload, onprem)

        totals["Bedrock (Batch)"].append(bedrock_result["batch"]["total_cost"])
        totals["Bedrock (Normal)"].append(bedrock_result["on_demand"]["total_cost"])
        totals["SageMaker"].append(sagemaker_result["total_cost"])
        totals["On-Prem (Low)"].append(onprem_result["low"]["total_cost"])
        totals["On-Prem (High)"].append(onprem_result["high"]["total_cost"])

    return dbqs_per_day, totals


def find_breakeven(dbqs_per_day, totals_a, totals_b):
    for i in range(1, len(dbqs_per_day)):
        prev_diff = totals_a[i - 1] - totals_b[i - 1]
        curr_diff = totals_a[i] - totals_b[i]
        if prev_diff <= 0 < curr_diff or prev_diff >= 0 > curr_diff:
            return dbqs_per_day[i]
    return None


def render_chart(dbqs_per_day, totals, follow_on_dbqs):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    for label, color in SERIES_COLORS.items():
        ax.plot(dbqs_per_day, totals[label], color=color, linewidth=2, label=label)

    ymax = max(max(series) for series in totals.values()) * 1.08
    ax.set_ylim(0, ymax)

    ax.axvline(follow_on_dbqs, color=MUTED_INK, linewidth=1, linestyle=":")
    ax.text(
        follow_on_dbqs, ymax * 0.55, f" follow-on volume ~{follow_on_dbqs:,}/day",
        color=MUTED_INK, fontsize=9, va="center", ha="left", rotation=90,
    )

    ax.set_xlabel("DBQs per day", color=SECONDARY_INK)
    ax.set_ylabel("Projected Monthly Cost (USD)", color=SECONDARY_INK)
    ax.set_title(
        "Deployment Cost by Daily DBQ Volume (gpt-oss-120b, GovCloud)",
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
    chart_path = output_dir / "dbq_sensitivity_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


def main():
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()
    workload = WorkloadConfig()
    follow_on_dbqs = workload.requests_per_day

    dbqs_per_day, totals = cost_curve(bedrock, sagemaker, onprem)

    render_chart(dbqs_per_day, totals, follow_on_dbqs)

    # Bedrock/SageMaker is the one legitimate breakeven in this chart -- neither
    # side has upfront capex, so a crossover volume is a fair like-for-like
    # comparison. On-Prem's breakeven/payback (which does involve capex) lives
    # in breakeven.py instead, where it's reported alongside the capex it takes
    # to reach it.
    sagemaker_breakeven = find_breakeven(dbqs_per_day, totals["Bedrock (Batch)"], totals["SageMaker"])
    if sagemaker_breakeven is not None:
        print(f"Bedrock (Batch) becomes more expensive than SageMaker above ~{sagemaker_breakeven:,} DBQs/day.")
    else:
        print("No Bedrock (Batch)/SageMaker crossover found in the 0-{:,} DBQs/day range.".format(MAX_DBQS_PER_DAY))


if __name__ == "__main__":
    main()

"""Bar charts: total cost to process the follow-on/Projected DBQ volume
(WorkloadConfig's default, cleared within the 16.5-hour nightly window), with
On-Prem's FULL hardware capex counted as a one-time cost -- not amortized over
amortization_years the way compare.py's charts show it. Bedrock and SageMaker
have no hardware to buy, so their totals are just their monthly cost times the
number of months; On-Prem's total is total_capex (paid once, regardless of
period) + (power_cost + colo_cost + staff_cost) * months, i.e. what it would
actually cost to buy the cluster and run it for that period.

Produces three charts at 1, 12, and 36 months so the same upfront capex can be
seen against a month's worth, a year's worth, and three years' worth of
cloud opex.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import bedrock_cost
import onprem_cost
import sagemaker_cost
from dataclasses import replace

from config import (
    CURRENT_REQUESTS_PER_DAY,
    BedrockConfig,
    OnPremConfig,
    SageMakerConfig,
    WorkloadConfig,
)

# Bedrock's two modes get purple/green (navy/blue were too close in value to
# tell apart at a glance), SageMaker gets light blue, and On-Prem's two bounds
# share the gray slot at two tints.
PLATFORM_COLORS = {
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

PERIODS = [
    {"months": 1, "label": "Month 1", "filename": "full_cost_month1_chart.png"},
    {"months": 12, "label": "Year 1 (Annual)", "filename": "full_cost_annual_chart.png"},
    {"months": 36, "label": "3 Years", "filename": "full_cost_3yr_chart.png"},
]


def compute_totals(workload, bedrock, sagemaker, onprem, months, sagemaker_always_on=False):
    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker, always_on=sagemaker_always_on)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    totals = {
        "Bedrock (Batch)": bedrock_result["batch"]["total_cost"] * months,
        "Bedrock (Normal)": bedrock_result["on_demand"]["total_cost"] * months,
        "SageMaker": sagemaker_result["total_cost"] * months,
    }
    for bound in ("low", "high"):
        o = onprem_result[bound]
        opex_monthly = o["power_cost"] + o["colo_cost"] + o["staff_cost"]
        totals[f"On-Prem ({bound.capitalize()})"] = o["total_capex"] + opex_monthly * months

    return totals


def render_chart(totals, workload, period_label, filename, scenario_label="Follow-On Volume", log_scale=False):
    platforms = list(PLATFORM_COLORS.keys())
    values = [totals[p] for p in platforms]
    colors = [PLATFORM_COLORS[p] for p in platforms]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    bars = ax.bar(platforms, values, color=colors, width=0.55)

    if log_scale:
        # Linear scale hides the smaller bars entirely when the platforms span
        # several orders of magnitude (e.g. $1K cloud vs. $2.7M on-prem capex)
        # -- log scale keeps every bar visibly distinct regardless of size.
        ax.set_yscale("log")
        ax.set_ylim(min(values) * 0.5, max(values) * 2.2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    else:
        # Same headroom convention as compare.py's render_chart.
        ax.set_ylim(0, max(values) * 1.22)

    ax.set_ylabel("Total Cost (USD)" + (" -- log scale" if log_scale else ""), color=SECONDARY_INK)
    ax.set_title(
        f"LLM Deployment Cost Comparison: gpt-oss-120b (GovCloud)\n"
        f"{scenario_label}, {workload.requests_per_day:,} DBQs/day -- "
        f"Full Hardware Cost, {period_label}",
        color=PRIMARY_INK,
        fontsize=13,
        pad=16,
    )

    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=10)
    ax.tick_params(axis="y", colors=MUTED_INK, labelsize=9)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    # Direct labels on every bar -- the monochrome scheme means several bars
    # sit close in value/contrast, so relying on color alone isn't enough.
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${value:,.0f}",
            ha="center",
            va="bottom",
            color=PRIMARY_INK,
            fontsize=10,
        )

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    chart_path = output_dir / filename
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


def main():
    workload = WorkloadConfig()
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()

    for period in PERIODS:
        totals = compute_totals(workload, bedrock, sagemaker, onprem, period["months"])
        render_chart(totals, workload, period["label"], period["filename"])

    # Current (today's actual, much lower) volume, one month -- SageMaker
    # billed always-on to match its real deployment today (see
    # sagemaker_cost.py and compare.py's Current scenario), with On-Prem's
    # full (undamortized) capex included just like the Projected-volume charts.
    current_workload = replace(workload, requests_per_day=CURRENT_REQUESTS_PER_DAY)
    current_totals = compute_totals(
        current_workload, bedrock, sagemaker, onprem, months=1, sagemaker_always_on=True,
    )
    render_chart(
        current_totals, current_workload, "Month 1", "full_cost_current_chart.png",
        scenario_label="Current Volume",
    )


if __name__ == "__main__":
    main()

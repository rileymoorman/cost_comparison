"""Bar chart: DBQ volume at which each cloud mode's cost crosses each On-Prem
bound's fixed monthly cost, at WorkloadConfig's Projected-volume pricing:

breakeven_dbqs_per_day = onprem_total_cost / (cloud_monthly_cost / requests_per_day)

Below that volume the cloud mode is cheaper; above it, the (already-built,
fixed-cost) on-prem cluster is cheaper. One grouped bar per cloud mode
(Bedrock Batch, Bedrock Normal, SageMaker) x On-Prem bound (Low, High). SageMaker
uses its elastic (actual-compute-hours) billing mode, matching the default
used throughout dbq_sensitivity.py/breakeven.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import bedrock_cost
import onprem_cost
import sagemaker_cost
from config import BedrockConfig, OnPremConfig, SageMakerConfig, WorkloadConfig

CHART_SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Same gray tints used for On-Prem elsewhere (full_cost_chart.py, payback_chart.py).
ONPREM_COLORS = {
    "On-Prem (Low)": "#6e6e6e",
    "On-Prem (High)": "#b7b7b7",
}
CLOUD_MODES = ["Bedrock (Batch)", "Bedrock (Normal)", "SageMaker"]


def compute_breakeven_volumes(workload, bedrock, sagemaker, onprem):
    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker, always_on=False)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    cloud_costs = {
        "Bedrock (Batch)": bedrock_result["batch"]["total_cost"],
        "Bedrock (Normal)": bedrock_result["on_demand"]["total_cost"],
        "SageMaker": sagemaker_result["total_cost"],
    }

    breakevens = {}
    for bound in ("low", "high"):
        o = onprem_result[bound]
        label = f"On-Prem ({bound.capitalize()})"
        for mode, monthly_cost in cloud_costs.items():
            per_dbq_rate = monthly_cost / workload.requests_per_day
            breakevens[(mode, label)] = o["total_cost"] / per_dbq_rate

    return breakevens


def render_chart(breakevens, workload):
    x = np.arange(len(CLOUD_MODES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    max_volume = max(breakevens.values())
    ax.set_ylim(0, max_volume * 1.15)

    for i, (onprem_label, color) in enumerate(ONPREM_COLORS.items()):
        values = [breakevens[(mode, onprem_label)] for mode in CLOUD_MODES]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, values, width, color=color, label=onprem_label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:,.0f}", ha="center", va="bottom", fontsize=10, color=PRIMARY_INK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLOUD_MODES)
    ax.set_ylabel("Breakeven Volume (DBQs/day)", color=SECONDARY_INK)
    ax.set_title(
        "DBQ Volume Where Cloud Cost Crosses On-Prem's Fixed Monthly Cost\n"
        f"(cloud pricing at {workload.requests_per_day:,} DBQs/day; SageMaker in elastic billing mode)",
        color=PRIMARY_INK, fontsize=12, pad=16,
    )

    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=10)
    ax.tick_params(axis="y", colors=MUTED_INK, labelsize=9)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=SECONDARY_INK)

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    chart_path = output_dir / "breakeven_volume_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


def main():
    workload = WorkloadConfig()
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()

    breakevens = compute_breakeven_volumes(workload, bedrock, sagemaker, onprem)
    render_chart(breakevens, workload)


if __name__ == "__main__":
    main()

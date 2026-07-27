"""Bar chart: payback period (years) for on-prem capex, against each cloud
mode's cost at WorkloadConfig's Projected volume:

payback_years = total_capex / ((cloud_monthly_cost - onprem_monthly_opex) * 12)

where onprem_monthly_opex = power_cost + colo_cost + staff_cost (the amortized
hardware line is excluded here since capex is being paid back directly, not
smoothed over amortization_years). One grouped bar per cloud mode
(Bedrock Batch, Bedrock Normal, SageMaker) x On-Prem bound (Low, High). See
breakeven.py for these same figures in months, reported as text.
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

# Same gray tints used for On-Prem elsewhere (full_cost_chart.py, dbq_sensitivity.py).
ONPREM_COLORS = {
    "On-Prem (Low)": "#6e6e6e",
    "On-Prem (High)": "#b7b7b7",
}
CLOUD_MODES = ["Bedrock (Batch)", "Bedrock (Normal)", "SageMaker"]


def compute_payback_years(workload, bedrock, sagemaker, onprem):
    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker, always_on=False)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    cloud_costs = {
        "Bedrock (Batch)": bedrock_result["batch"]["total_cost"],
        "Bedrock (Normal)": bedrock_result["on_demand"]["total_cost"],
        "SageMaker": sagemaker_result["total_cost"],
    }

    payback = {}
    for bound in ("low", "high"):
        o = onprem_result[bound]
        label = f"On-Prem ({bound.capitalize()})"
        monthly_opex = o["power_cost"] + o["colo_cost"] + o["staff_cost"]
        for mode, monthly_cost in cloud_costs.items():
            savings_per_month = monthly_cost - monthly_opex
            payback[(mode, label)] = (
                o["total_capex"] / (savings_per_month * 12) if savings_per_month > 0 else None
            )

    return payback


def render_chart(payback, workload):
    x = np.arange(len(CLOUD_MODES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    max_years = max(v for v in payback.values() if v is not None)
    ax.set_ylim(0, max_years * 1.2)

    for i, (onprem_label, color) in enumerate(ONPREM_COLORS.items()):
        values = [payback[(mode, onprem_label)] for mode in CLOUD_MODES]
        offset = (i - 0.5) * width
        bars = ax.bar(
            x + offset, [v if v is not None else 0 for v in values],
            width, color=color, label=onprem_label,
        )
        for bar, value in zip(bars, values):
            text = f"{value:.2f} yr" if value is not None else "never"
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                text, ha="center", va="bottom", fontsize=10, color=PRIMARY_INK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLOUD_MODES)
    ax.set_ylabel("Payback Period (Years)", color=SECONDARY_INK)
    ax.set_title(
        f"On-Prem Capex Payback Period vs. Cloud Cost\n"
        f"at Projected volume, {workload.requests_per_day:,} DBQs/day",
        color=PRIMARY_INK, fontsize=13, pad=16,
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
    chart_path = output_dir / "payback_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


def main():
    workload = WorkloadConfig()
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()

    payback = compute_payback_years(workload, bedrock, sagemaker, onprem)
    render_chart(payback, workload)


if __name__ == "__main__":
    main()

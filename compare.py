"""Load config, compute monthly cost under all three deployment options, print a
comparison table, and render a bar chart. See SPEC.md for full methodology.

Runs two scenarios: "Projected" (WorkloadConfig's follow-on volume, which
on-prem's GPU count is benchmarked against) and "Current" (today's actual, much
lower DBQ volume). Bedrock scales down to the current volume in both; SageMaker
is billed always-on in the Current scenario (today's actual deployment, per a
real GovCloud invoice -- see sagemaker_cost.py) but at actual compute-hours
needed in the Projected scenario (the on/off elastic billing this project is
moving toward). On-prem's cost is identical in both, since its fixed GPU count
doesn't depend on requests_per_day -- see SPEC.md SS2.8 and config.py
CURRENT_REQUESTS_PER_DAY.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

import bedrock_cost
import onprem_cost
import sagemaker_cost
from config import (
    CURRENT_REQUESTS_PER_DAY,
    BedrockConfig,
    OnPremConfig,
    SageMakerConfig,
    WorkloadConfig,
)

# Categorical palette, fixed order (dataviz skill reference palette, slots 1-3).
# The two Bedrock pricing modes share the blue slot at different tints so they
# read as one family, distinct from SageMaker/On-Prem.
PLATFORM_COLORS = {
    "Bedrock (Batch)": "#2a78d6",  # slot 1: blue
    "Bedrock (Normal)": "#8fb8e8",  # slot 1: blue, lighter tint
    "SageMaker": "#1baf7a",  # slot 2: aqua
    "On-Prem (Low)": "#eda100",  # slot 3: yellow
    "On-Prem (High)": "#f6cb63",  # slot 3: yellow, lighter tint
}
CHART_SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"


def compute_results(workload, bedrock, sagemaker, onprem, sagemaker_always_on=False):
    bedrock_result = bedrock_cost.monthly_cost(workload, bedrock)
    sagemaker_result = sagemaker_cost.monthly_cost(workload, sagemaker, always_on=sagemaker_always_on)
    onprem_result = onprem_cost.monthly_cost(workload, onprem)

    return {
        "Bedrock (Batch)": bedrock_result["batch"],
        "Bedrock (Normal)": bedrock_result["on_demand"],
        "SageMaker": sagemaker_result,
        "On-Prem (Low)": onprem_result["low"],
        "On-Prem (High)": onprem_result["high"],
    }


def main():
    workload = WorkloadConfig()
    bedrock = BedrockConfig()
    sagemaker = SageMakerConfig()
    onprem = OnPremConfig()
    current_workload = replace(workload, requests_per_day=CURRENT_REQUESTS_PER_DAY)

    projected_results = compute_results(workload, bedrock, sagemaker, onprem, sagemaker_always_on=False)
    current_results = compute_results(current_workload, bedrock, sagemaker, onprem, sagemaker_always_on=True)

    print(f"=== Projected ({workload.requests_per_day:,} DBQs/day) ===")
    print_table(projected_results)
    print(f"=== Current ({current_workload.requests_per_day:,} DBQs/day) ===")
    print_table(current_results)

    render_chart(projected_results, period="monthly", scenario_label=f"Projected, {workload.requests_per_day:,} DBQs/day")
    render_chart(projected_results, period="annual", scenario_label=f"Projected, {workload.requests_per_day:,} DBQs/day")
    render_chart(
        current_results,
        period="monthly",
        scenario_label=f"Current, {current_workload.requests_per_day:,} DBQs/day",
        filename="current_comparison_chart.png",
    )


def print_table(results):
    print(f"\n{'Platform':<18}{'Total/mo':>14}{'Total/yr':>16}   Breakdown")
    print("-" * 96)

    for label in ("Bedrock (Batch)", "Bedrock (Normal)"):
        b = results[label]
        print(
            f"{label:<18}{b['total_cost']:>14,.2f}{b['total_cost'] * 12:>16,.2f}   "
            f"input ${b['input_cost']:,.2f} + output ${b['output_cost']:,.2f}"
        )

    s = results["SageMaker"]
    billing_mode = "always-on" if s["always_on"] else "actual compute-hours"
    print(
        f"{'SageMaker':<18}{s['total_cost']:>14,.2f}{s['total_cost'] * 12:>16,.2f}   "
        f"compute ${s['compute_cost']:,.2f} ({billing_mode}, {s['num_instances']} instance(s), "
        f"{s['compute_hours_needed']:,.1f} hrs/day needed) "
        f"+ storage ${s['storage_cost']:,.2f} + transfer ${s['data_transfer_cost']:,.2f}"
    )

    for label in ("On-Prem (Low)", "On-Prem (High)"):
        o = results[label]
        print(
            f"{label:<18}{o['total_cost']:>14,.2f}{o['total_cost'] * 12:>16,.2f}   "
            f"hardware ${o['hardware_cost']:,.2f} + power ${o['power_cost']:,.2f} "
            f"+ colo ${o['colo_cost']:,.2f} + staff ${o['staff_cost']:,.2f} "
            f"({o['num_nodes']} node(s), {o['num_gpus']} GPU(s), {o['num_pairs']} NVLink pair(s), "
            f"{o['total_power_kw']:.2f} kW)"
        )
    print()


def render_chart(results, period="monthly", scenario_label="Projected", filename=None):
    multiplier = 12 if period == "annual" else 1

    platforms = list(results.keys())
    totals = [results[p]["total_cost"] * multiplier for p in platforms]
    colors = [PLATFORM_COLORS[p] for p in platforms]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)

    bars = ax.bar(platforms, totals, color=colors, width=0.55)

    # Extra headroom above the tallest bar to fit both the total label and the
    # upfront-capex annotation without clipping.
    ax.set_ylim(0, max(totals) * 1.22)

    ax.set_ylabel(
        f"{'Annual' if period == 'annual' else 'Monthly'} Cost (USD)",
        color=SECONDARY_INK,
    )
    ax.set_title(
        f"LLM Deployment Cost Comparison: gpt-oss-120b (GovCloud)\n{scenario_label} -- {period.capitalize()}",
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

    # Selective direct labels -- required since two of the three slots (aqua,
    # yellow) fall below 3:1 contrast on a light surface; see dataviz skill.
    ymax = ax.get_ylim()[1]
    for bar, total, platform in zip(bars, totals, platforms):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${total:,.0f}",
            ha="center",
            va="bottom",
            color=PRIMARY_INK,
            fontsize=10,
        )
        # On-Prem is the only platform with upfront capex -- Bedrock/SageMaker
        # have no "total_capex" key, so this only annotates On-Prem bars.
        capex = results[platform].get("total_capex")
        if capex:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.05,
                f"+${capex:,.0f} upfront",
                ha="center",
                va="bottom",
                color=SECONDARY_INK,
                fontsize=8,
                style="italic",
            )

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    if filename is None:
        filename = "annual_comparison_chart.png" if period == "annual" else "comparison_chart.png"
    chart_path = output_dir / filename
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=CHART_SURFACE)
    print(f"Chart saved to {chart_path}")


if __name__ == "__main__":
    main()

# cost_comparison

Projects monthly cost for running `gpt-oss-120b` as a batch/offline inference workload
(e.g. a nightly document-processing job — see `SPEC.md` §2.2) under three deployment
options in AWS GovCloud:

1. **Amazon Bedrock** — on-demand and batch-inference pricing, pure per-token (no fixed capacity)
2. **Amazon SageMaker** — self-managed endpoint, sized from DBQ throughput; billed always-on (today's actual deployment) or at actual compute-hours (the elastic model this project is moving toward)
3. **On-premises** — owned H100 GPUs + colo + staff, sized from a benchmark-derived throughput range

This is an explainability tool, not a production cost engine: every pricing constant
in `data/pricing.json` is traceable to a real source with a pull date, and every
formula below is exactly what's in the code — nothing is hidden in a spreadsheet.
See [SPEC.md](SPEC.md) for the full methodology, rationale for each scope decision,
and citations.

## Setup

Requires Python 3.13. Create a virtual environment and install dependencies:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In VSCode, select `.venv\Scripts\python.exe` as the interpreter
(`Ctrl+Shift+P` → **Python: Select Interpreter**).

## Usage

Run the main comparison:

```
.venv\Scripts\python.exe compare.py
```

Prints cost breakdown tables for two scenarios — **Projected** (the follow-on
volume in `config.py`, 11,234 DBQs/day) and **Current** (today's actual volume,
`config.CURRENT_REQUESTS_PER_DAY` — 180 DBQs/day as of 2026-07-19) — and saves
three bar charts: `output/comparison_chart.png` (Projected, monthly),
`output/annual_comparison_chart.png` (Projected, annual), and
`output/current_comparison_chart.png` (Current, monthly). See
[Current vs. Projected volume](#current-vs-projected-volume) below.

Run the DBQ (daily batch query volume) sensitivity analysis:

```
.venv\Scripts\python.exe dbq_sensitivity.py
```

Sweeps `requests_per_day` from 0–20,000 DBQs/day to chart all five cost series
(Bedrock Batch/Normal, SageMaker in its elastic billing mode, On-Prem Low/High)
against volume, saving a line chart to `output/dbq_sensitivity_chart.png`, and
prints the Bedrock (Batch)/SageMaker crossover to console if one exists in
range. On-Prem's lines are flat and carry no breakeven markers — see
[Payback period and breakeven volume](#payback-period-and-breakeven-volume)
below for why, and for where that analysis actually lives.

Run the on-prem investment analysis:

```
.venv\Scripts\python.exe breakeven.py
.venv\Scripts\python.exe payback_chart.py
.venv\Scripts\python.exe breakeven_volume_chart.py
```

`breakeven.py` prints, for each on-prem bound (Low/High) against each Bedrock
mode (Batch/Normal): the capex payback period in months/years, and the DBQ
volume at which Bedrock's cost crosses that on-prem bound's fixed monthly
cost. `payback_chart.py` and `breakeven_volume_chart.py` chart those same two
figures as grouped bar charts — extended to also include SageMaker (in its
elastic billing mode), saved to `output/payback_chart.png` and
`output/breakeven_volume_chart.png`. See
[Payback period and breakeven volume](#payback-period-and-breakeven-volume)
below.

Run the cumulative-cost-over-time chart:

```
.venv\Scripts\python.exe cumulative_cost.py
```

Sweeps calendar time (0–60 months) instead of DBQ volume, at the Projected
volume: Bedrock/SageMaker start at $0 and climb at their monthly rate; On-Prem
jumps immediately to its full capex at month 0, then climbs only at its opex
rate. Saves `output/cumulative_cost_chart.png` and prints the month at which
each On-Prem bound's cumulative cost drops back below Bedrock (Batch)'s —
the same payback figure as `breakeven.py`, shown as an actual crossing instead
of a computed number.

Run the full-hardware-cost bar charts:

```
.venv\Scripts\python.exe full_cost_chart.py
```

Same five platforms, but On-Prem's bars show the **full, undamortized
capex** (not the amortized monthly figure `compare.py` uses) plus that
period's opex. Produces four charts: `output/full_cost_month1_chart.png`,
`output/full_cost_annual_chart.png`, and `output/full_cost_3yr_chart.png` (all
at the Projected volume, 1/12/36 months), plus
`output/full_cost_current_chart.png` (Current volume, SageMaker billed
always-on to match). See
[Full hardware cost (capex included)](#full-hardware-cost-capex-included)
below.

## Current vs. Projected volume

`compare.py` runs the same three platforms under two volumes:

- **Current** — `config.CURRENT_REQUESTS_PER_DAY` (180 DBQs/day as of 2026-07-19), today's actual usage on a good day.
- **Projected** — `WorkloadConfig`'s default `requests_per_day` (11,234 DBQs/day), the follow-on/steady-state volume on-prem's GPU count is benchmarked against (§2.5 in SPEC.md).

Bedrock's cost scales down with volume in both scenarios (pure per-token
billing). SageMaker's cost scales down too, but the two scenarios deliberately
use **different billing modes**, not just different volumes: Current bills
SageMaker as an always-on hosted endpoint (`always_on=True` in
`sagemaker_cost.py`), matching how it's actually deployed and billed today —
confirmed against a real May 2026 GovCloud invoice showing the instance billed
continuously (799 of a possible 744 hours that month), not scaled down between
batch runs. Projected bills only actual compute-hours needed
(`always_on=False`), modeling the on/off elastic billing this project is moving
toward. On-prem's cost is **identical in both scenarios**: its GPU count
(`gpu_count_low`/`gpu_count_high`) comes from a fixed throughput benchmark, not
from `requests_per_day`, so the same purchased/committed cluster costs the same
whether it's running at 180 or 11,234 DBQs/day.

| Platform | Current (180 DBQs/day, SageMaker always-on) | Projected (11,234 DBQs/day, SageMaker elastic) |
|---|---|---|
| Bedrock (Batch) | $1,049.35 | $65,491.30 |
| Bedrock (Normal) | $2,098.71 | $130,982.60 |
| SageMaker | $11,907.69 | $154,830.67 |
| On-Prem (Low) | $26,928.27 | $26,928.27 |
| On-Prem (High) | $70,416.82 | $70,416.82 |

That's the investment argument in one table: on-prem looks like a *worse*
option today (cloud is far cheaper at this volume even with SageMaker's
always-on hosting cost), but it's already the *cheapest* option at the projected
volume — cheaper than SageMaker outright, and cheaper than Bedrock Normal even
at its high-GPU-count bound. Whether on-prem is worth committing to depends on
how confident you are that volume actually grows toward the projected figure —
and on whether SageMaker moves to on/off elastic billing before then.

## Payback period and breakeven volume

`breakeven.py` turns the table above into two concrete numbers per on-prem
bound: how long the upfront hardware capex takes to pay for itself, and what
DBQ volume a cloud mode has to reach before the (already-built, fixed-cost)
on-prem cluster becomes the cheaper option. Both are computed at the
**Projected** volume (11,234 DBQs/day) — i.e. assuming volume actually grows to
and sustains that level:

```
monthly_opex           = power_cost + colo_cost + staff_cost   # excludes amortized hardware
savings_per_month      = cloud_total_cost - monthly_opex
payback_months         = total_capex / savings_per_month       # no payback if savings_per_month <= 0
breakeven_dbqs_per_day = onprem_total_cost / (cloud_total_cost / requests_per_day)
```

`breakeven.py` itself only reports this against the two Bedrock modes.
`payback_chart.py` and `breakeven_volume_chart.py` compute the identical
formulas but also include SageMaker (in its elastic billing mode), rendered as
grouped bar charts (`output/payback_chart.png`,
`output/breakeven_volume_chart.png`) with one bar per on-prem bound for each
of Bedrock Batch, Bedrock Normal, and SageMaker:

| | Capex | Monthly opex | Payback vs. Batch | vs. Normal | vs. SageMaker | Breakeven vs. Batch | vs. Normal | vs. SageMaker |
|---|---|---|---|---|---|---|---|---|
| On-Prem Low (22 GPUs) | $987,946.97 | $6,346.04 | 1.39 yr | 0.66 yr | 0.55 yr | ~4,619 DBQs/day | ~2,310 DBQs/day | ~1,954 DBQs/day |
| On-Prem High (61 GPUs) | $2,707,290.43 | $14,014.93 | 4.38 yr | 1.93 yr | 1.60 yr | ~12,079 DBQs/day | ~6,039 DBQs/day | ~5,109 DBQs/day |

Below each breakeven volume, that cloud mode is cheaper than the on-prem
bound; above it, on-prem is cheaper. Payback assumes the projected volume is
actually reached and sustained — **at today's actual 180 DBQs/day, on-prem's
opex alone already exceeds any cloud mode's entire bill, so there's no payback
at all** until volume grows substantially.

Note that `dbq_sensitivity.py`'s chart deliberately does **not** mark these
breakeven volumes — a vertical line where a rising Bedrock/SageMaker curve
crosses On-Prem's flat line would imply both options are equally available at
that volume, which isn't true: on-prem requires committing the capex up front
regardless of where you are on the x-axis. The breakeven/payback analysis
above (and its charts) is the version that actually accounts for that capex;
`cumulative_cost.py` (below) shows the same payback figures as a real crossing
of cumulative dollars spent, rather than a computed number.

## Cumulative cost over time

`cumulative_cost.py` sweeps calendar time (0–60 months) instead of DBQ volume,
at the Projected volume. Bedrock and SageMaker have no upfront cost, so their
cumulative-spend lines start at $0 and climb at their constant monthly rate
(the line's slope *is* that monthly rate — SageMaker's line is steeper than
Bedrock's not because its cost is rising, but because its flat monthly bill is
bigger). On-Prem pays its full capex immediately at month 0 — a vertical jump
from $0 straight to `total_capex` — then climbs only at its opex rate
(power + colo + staff); the amortized hardware line from `compare.py` is
dropped here since capex is now counted directly as a lump sum:

```
cloud_cumulative(m)   = cloud_monthly_cost * m
onprem_cumulative(m)  = total_capex + (power_cost + colo_cost + staff_cost) * m
```

Where a rising cloud line crosses On-Prem's line is the real payback period —
the script prints it (`find_crossing()` against Bedrock Batch): ~17 months
(1.42 yrs) for On-Prem Low, ~53 months (4.42 yrs) for On-Prem High, matching
`breakeven.py`'s analytically-computed figures almost exactly. The chart
itself (`output/cumulative_cost_chart.png`) carries no capex callouts,
diamond markers, or payback lines — just the five plain lines, so it reads as
a real running total rather than annotated commentary on top of it.

## Full hardware cost (capex included)

Every chart above amortizes on-prem's hardware cost — spreads `total_capex`
evenly over `amortization_years` (4 years / 48 months), so `hardware_cost`
per month is `total_capex / 48`. That's the right number for an ongoing
accounting comparison, but it understates what you'd actually have to pay to
stand the cluster up. `full_cost_chart.py` shows the alternative: On-Prem's
bars are `total_capex` (paid once, in full) plus that period's opex —
Bedrock/SageMaker are unaffected, since they have no hardware to buy:

```
onprem_total(months) = total_capex + (power_cost + colo_cost + staff_cost) * months
cloud_total(months)  = cloud_monthly_cost * months
```

It produces four charts, all using the monochrome purple/green/light-blue/gray
palette (see [Color schemes](#color-schemes) below):

| Chart | Volume | Period |
|---|---|---|
| `full_cost_month1_chart.png` | Projected (11,234 DBQs/day) | 1 month |
| `full_cost_annual_chart.png` | Projected | 12 months |
| `full_cost_3yr_chart.png` | Projected | 36 months |
| `full_cost_current_chart.png` | Current (180 DBQs/day), SageMaker always-on | 1 month |

At Month 1, Projected volume: Bedrock Batch $65,491, Bedrock Normal $130,983,
SageMaker $154,831, On-Prem Low **$994,293** (= $987,947 capex + $6,346 opex),
On-Prem High **$2,721,305** (= $2,707,290 capex + $14,015 opex). By 3 years,
On-Prem High ($3,211,828 cumulative) has already dropped below both Bedrock
Normal ($4,715,374) and SageMaker ($5,573,904) — consistent with its ~1.6–1.9
year payback against those two modes — but still sits above Bedrock Batch
($2,357,687), whose ~4.4 year payback hasn't fully played out yet.

## Color schemes

`compare.py`'s charts (`comparison_chart.png`, `annual_comparison_chart.png`,
`current_comparison_chart.png`) use the original categorical palette: blue
(Bedrock), aqua (SageMaker), yellow (On-Prem). The newer investment-analysis
scripts (`dbq_sensitivity.py`, `cumulative_cost.py`, `full_cost_chart.py`) use
a different scheme — Bedrock Batch/Normal in purple/green (an earlier
navy/blue pairing was too close in value to tell apart at a glance), SageMaker
in light blue, and On-Prem Low/High sharing gray at two tints. `payback_chart.py`
and `breakeven_volume_chart.py` only need the gray/light-gray On-Prem tints,
since their bars are grouped by cloud mode (labeled on the x-axis) rather than
colored by it. The two schemes aren't meant to match — `compare.py` is a
separate, older chart family.

## How each platform's cost is calculated

All the worked numbers below use the **Projected scenario's base-case values in
`config.py`** (`requests_per_day = 11,234`, `avg_input_tokens = 1,904,875`,
`avg_output_tokens = 63,572`, `growth_factor = 1.0`), so they match the
"Projected" table `compare.py` actually prints. Change `config.py` and these
numbers move; the formulas don't.

### Shared workload inputs (`WorkloadConfig`)

| Field | Base-case value | Meaning |
|---|---|---|
| `requests_per_day` | 11,234 | DBQs (documents/records) processed per batch run |
| `avg_input_tokens` / `avg_output_tokens` | 1,904,875 / 63,572 | Average tokens per DBQ |
| `uptime_hours_per_day` | 16.5 | Length of the nightly processing window (3:30 PM–8:00 AM) |
| `days_per_month` | 30 | |
| `growth_factor` | 1.0 | Linear volume multiplier — see [Growth scenarios](#growth-scenarios-growth_factor) below |

Daily token totals: `11,234 × 1,904,875 ≈ 21.4B input tokens/day`,
`11,234 × 63,572 ≈ 714M output tokens/day`. Monthly totals used by all three
platforms are these daily totals × 30.

### 1. Bedrock — pure per-token billing (`bedrock_cost.py`)

No sizing step at all — Bedrock has no fixed capacity to provision, so cost is
just token volume × rate:

```
scaled_requests_per_day = requests_per_day * growth_factor
total_input_tokens  = scaled_requests_per_day * avg_input_tokens  * days_per_month
total_output_tokens = scaled_requests_per_day * avg_output_tokens * days_per_month

input_cost  = (total_input_tokens  / 1,000) * input_price_per_1k
output_cost = (total_output_tokens / 1,000) * output_price_per_1k
total_cost  = input_cost + output_cost
```

Computed once for **on-demand** rates and once for **batch** rates (a documented
flat 50% discount off on-demand — see SPEC.md §2.3), returned side by side rather
than picking one:

| Mode | Input rate /1k tok | Output rate /1k tok | Input cost | Output cost | Total/mo |
|---|---|---|---|---|---|
| Batch | $0.00009 | $0.00036 | $57,778.29 | $7,713.01 | **$65,491.30** |
| On-demand | $0.00018 | $0.00072 | $115,556.58 | $15,426.03 | **$130,982.60** |

### 2. SageMaker — DBQ-throughput sizing, two billing modes (`sagemaker_cost.py`)

`num_instances` is always sized the same way — how many instances, run in
parallel, are needed to clear the daily DBQ volume within the processing
window:

```
scaled_requests_per_day = requests_per_day * growth_factor
compute_hours_needed = scaled_requests_per_day / dbqs_per_hour_per_instance
num_instances = ceil(compute_hours_needed / uptime_hours_per_day)
```

From there, `monthly_cost(workload, sagemaker, always_on=...)` bills one of two
ways, because the two scenarios above reflect genuinely different real-world
billing, not just different volumes:

```
if always_on:      # Current scenario -- today's actual deployment
    compute_cost = num_instances * instance_hourly_cost * 24 * days_per_month
else:              # Projected scenario (default) -- the elastic model we're moving toward
    compute_cost = compute_hours_needed * instance_hourly_cost * days_per_month

storage_cost = s3_model_size_gb * s3_storage_price_per_gb_month
data_transfer_cost = data_in_gb * data_transfer_in_price_per_gb
                    + data_out_gb * data_transfer_out_price_per_gb   # bytes ≈ tokens × 4
total_cost = compute_cost + storage_cost + data_transfer_cost
```

`dbqs_per_hour_per_instance = 36` is a documented throughput assumption for one
`ml.g6e.12xlarge` instance (4× NVIDIA L40S GPUs). The `always_on=True` path is
grounded in a real May 2026 GovCloud invoice: `ml.g6e.12xlarge` "Hosting" was
billed for 799.298 hours in a 744-hour month ($13,215.54) — essentially
continuous, not scaled down between nightly batch runs. `always_on=False`
instead bills only the actual compute-hours needed; `num_instances` there is
**not** a cost multiplier, only a feasibility check (an earlier version of this
model billed `num_instances × instance_hourly_cost × uptime_hours_per_day`,
which reintroduced reserved-capacity billing — that isn't the elastic target
this mode represents).

Worked examples:

```
# Current (180 DBQs/day, always_on=True)
compute_hours_needed = 180 / 36               = 5.0 hrs/day
num_instances         = ceil(5.0 / 16.5)       = 1 instance
compute_cost          = 1 × $16.5339875 × 24 × 30   = $11,904.47
storage_cost          = 65 GB × $0.039/GB-mo         = $2.54
data_transfer_cost                                    = $0.68
total_cost                                            = $11,907.69/mo
# vs. the actual May invoice for this instance: $13,215.54 -- within ~10%

# Projected (11,234 DBQs/day, always_on=False)
compute_hours_needed = 11,234 / 36            = 312.06 hrs/day
num_instances         = ceil(312.06 / 16.5)    = 19 instances (feasibility check)
compute_cost          = 312.06 × $16.5339875 × 30   = $154,785.68
storage_cost          = 65 GB × $0.039/GB-mo         = $2.54
data_transfer_cost    = (2,567.92 GB in × $0.016) + (85.70 GB out × $0.016) = $42.46
total_cost                                            = $154,830.67/mo
```

### 3. On-Prem — benchmark-derived GPU range + amortized hardware (`onprem_cost.py`)

Unlike SageMaker, on-prem GPU count is **not** derived from this workload's DBQ
volume or from SageMaker's sizing — it's a fixed range (`gpu_count_low` /
`gpu_count_high`) computed once from real per-GPU throughput benchmarks against
the same daily token totals, then scaled only by `growth_factor`:

```
Total daily tokens        = 22,115,000,000   (21.4B input + 715M output)
Processing window         = 16.5 hrs = 59,400 seconds
Required aggregate tput    ≈ 372,306 tokens/sec

gpu_count_low  = ceil(372,306 / 17,246 tok/s/GPU) = 22   # optimized:  vLLM --async-scheduling -tp 2, "Long Prompt" case
gpu_count_high = ceil(372,306 /  6,095 tok/s/GPU) = 61   # unoptimized: vLLM baseline, single GPU, "ShareGPT" case
```

Source for both throughput figures: GPUStack.ai Inference Performance Lab,
"Optimizing GPT-OSS-120B Throughput on NVIDIA H100 GPUs" (pulled 2026-07-16, see
`data/pricing.json`). So **low/high is an optimization-outcome range** — best case
vs. worst case for how well the inference stack is tuned — not a hardware-step or
concurrency-guess range. Both bounds scale with `growth_factor` before costing:

```
num_gpus  = ceil(gpu_count_{low,high} * growth_factor)
num_nodes = ceil(num_gpus / gpus_per_node)     # 8-GPU nodes
num_pairs = ceil(num_gpus / 2)                 # GPUs bridged in NVLink pairs
```

**Why NVLink Bridge, not SXM:** the 17,246 tok/s/GPU figure was benchmarked at
`tp=2` on H100 **SXM** hardware (NVLink, 900 GB/s). This project uses **PCIe** H100s
(gpt-oss-120b's MoE architecture doesn't need NVLink-class bandwidth for
inter-node traffic), and plain PCIe can't reach that pair-bandwidth — so each GPU
pair gets a bridge accessory instead of switching to SXM (which would force
buying in 4/8-GPU blocks, ~double the power draw, and need a liquid-cooled
chassis this project's colo assumptions don't support). Treat 17,246 tok/s/GPU as
an *optimistic upper bound* for the bridged-PCIe case, not a guaranteed match to
the SXM benchmark it came from.

**Why networking hardware is priced per node, not per GPU:** the inter-node link
only needs to move prefill-stage traffic (the input-token-heavy workload spends
most compute in parallelizable prefill, not communication-heavy decode), and
doesn't need NVLink-class bandwidth across nodes — only within a `tp=2` pair,
which the bridge already handles. A shared node-level NIC is representative;
per-GPU NICs would be training-cluster-grade over-provisioning.

Full monthly cost, computed once per bound (`low` and `high`):

```
gpu_capex     = num_gpus  * gpu_unit_price                    # $30,970.79/GPU, H100 80GB PCIe
bridge_capex  = num_pairs * nvlink_bridge_price_per_pair       # $300/pair
node_capex    = num_nodes * node_overhead_price                # $99,106.53/node (40% of node's GPU cost)
network_capex = num_nodes * network_hardware_price_per_node    # $1,990/node, NIC + cable
hardware_cost = (gpu_capex + bridge_capex + node_capex + network_capex) / (amortization_years * 12)

total_power_kw = (num_gpus * gpu_tdp_watts * host_overhead_factor) / 1,000
power_cost = total_power_kw * power_cost_per_kwh * (uptime_hours_per_day * days_per_month)
colo_cost  = total_power_kw * colo_price_per_kw_month           # billed per kW, not flat
staff_cost = staff_hours_per_month * staff_hourly_cost

total_cost = hardware_cost + power_cost + colo_cost + staff_cost
```

Worked example (`amortization_years = 4`, `host_overhead_factor = 1.53`, `staff_hours_per_month = 20`, `staff_hourly_cost = $101.00`):

| | Low (22 GPUs) | High (61 GPUs) |
|---|---|---|
| Nodes / pairs | 3 nodes, 11 pairs | 8 nodes, 31 pairs |
| GPU capex | $681,357.38 | $1,889,218.19 |
| Bridge capex | $3,300.00 | $9,300.00 |
| Node capex | $297,319.59 | $792,852.24 |
| Network capex | $5,970.00 | $15,920.00 |
| Hardware cost (amortized/mo) | $20,582.23 | $56,401.88 |
| Power cost | $507.35 | $1,406.74 |
| Colo cost | $3,818.69 | $10,588.20 |
| Staff cost | $2,020.00 | $2,020.00 |
| **Total/mo** | **$26,928.27** | **$70,416.82** |

## Growth scenarios (`growth_factor`)

The base-case daily volume (21.4B input / 715M output tokens) is a floor, not a
ceiling. `WorkloadConfig.growth_factor` (default `1.0`) linearly scales volume
across all three platforms, but with a structurally different effect per
platform — this is the single most important asymmetry the comparison surfaces:

- **Bedrock** absorbs growth automatically: no fixed capacity, so cost scales
  linearly with `growth_factor` with no other changes needed.
- **SageMaker and on-prem do not absorb growth automatically**: both have fixed
  capacity (instances / GPUs) sized to the base case. At `growth_factor = 2.0`,
  SageMaker's `compute_hours_needed` doubles and on-prem's `gpu_count_low`/`high`
  double — meaning both require deliberate re-provisioning (and re-purchasing,
  for on-prem) to actually handle the higher volume, not just a bigger invoice.

## Project layout

| File | Purpose |
|---|---|
| `config.py` | Workload parameters + per-platform parameters (edit these to model your scenario); `CURRENT_REQUESTS_PER_DAY` holds today's actual DBQ volume |
| `bedrock_cost.py` | Per-token monthly cost on Bedrock, on-demand and batch |
| `sagemaker_cost.py` | Instance count sized from DBQ throughput; billed always-on or at actual compute-hours (`always_on` flag) + S3 + data transfer |
| `onprem_cost.py` | GPU count from a benchmark-derived low/high range; amortized hardware (GPUs, NVLink bridges, node + networking overhead) + power + colo + staff |
| `compare.py` | Runs all three modules under both Current and Projected volume, prints both comparison tables, renders the monthly/annual/current bar charts (amortized on-prem hardware cost) |
| `dbq_sensitivity.py` | Sweeps DBQ volume, charts all five cost series (no breakeven markers on the On-Prem lines — see [Payback period and breakeven volume](#payback-period-and-breakeven-volume)) |
| `breakeven.py` | On-prem capex payback period and breakeven volume vs. each Bedrock mode, printed as text |
| `payback_chart.py` | Same payback-period analysis as `breakeven.py`, extended to SageMaker, rendered as a grouped bar chart |
| `breakeven_volume_chart.py` | Same breakeven-volume analysis as `breakeven.py`, extended to SageMaker, rendered as a grouped bar chart |
| `cumulative_cost.py` | Cumulative cost since deployment, swept over 0–60 months at Projected volume — on-prem's capex hits as a lump sum at month 0 |
| `full_cost_chart.py` | Bar charts with On-Prem's full (undamortized) capex included in the total, at 1/12/36 months (Projected volume) and 1 month (Current volume) |
| `data/pricing.json` | Source-of-truth pricing constants, each with a citation + pull date |
| `SPEC.md` | Full project spec: scope decisions, parameters, assumptions, and limitations |

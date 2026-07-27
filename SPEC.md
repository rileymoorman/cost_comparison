# LLM Deployment Cost Comparison — Project Spec

**Status:** Implemented — reflects the current code, not just the original plan.
**Last updated:** 2026-07-20

## 1. Purpose

A Python tool that takes a single set of workload parameters and projects monthly cost
under three deployment options for a specific LLM workload:

1. **Amazon Bedrock** (batch inference, GovCloud)
2. **Amazon SageMaker** (self-managed real-time endpoint, GovCloud)
3. **On-premises** (owned GPU hardware + colo + staff)

This is an *explainability* tool, not a production cost engine. Every number in
`data/pricing.json` must be traceable to a public source with a pull date, and every
formula in the three `*_cost.py` modules should be simple enough to walk through
line-by-line in the presentation.

## 2. Scope Decisions

These were the open questions resolved before/during implementation. Each is recorded
with its rationale so we don't relitigate it later.

### 2.1 Target model: `gpt-oss-120b`

- OpenAI's 120B-parameter open-weight MoE model (~5.1B active params/token, natively
  quantized to MXFP4, ~61GB of weights). Confirmed available on Amazon Bedrock in
  **AWS GovCloud (us-gov-west-1)** as of the April 2026 AWS announcement.
- One model size is modeled (not a small/medium/large sweep) to keep the comparison
  and the presentation focused. The MoE architecture also means "120B" is misleading
  as a sizing proxy — active-parameter count, not total count, drives both inference
  compute and on-prem GPU memory needs. This is worth calling out explicitly in the
  presentation as a modeling nuance.
- Environment is **GovCloud**, not commercial AWS. This affects:
  - Model/feature availability (no Provisioned Throughput for this model in GovCloud).
  - Pricing (GovCloud typically carries a surcharge over commercial region pricing).
  - Which SageMaker GPU instance types are actually orderable in GovCloud.

### 2.2 Workload pattern: batch/offline, not real-time serving

The real workload this models is an **asynchronous batch job** (e.g., a nightly
document-processing run), not a user-facing chat endpoint. This reframes what the
required parameters mean:

| Parameter | Real-time interpretation (not used) | Batch interpretation (used here) |
|---|---|---|
| `requests_per_day` | Live API calls from users | Total DBQs (documents/records) processed per batch run |
| `uptime_hours_per_day` | Hours the endpoint is left running for availability | Length of the processing window (3:30 PM – 8:00 AM, 16.5 hrs); used as SageMaker's feasibility-check divisor (§2.4) and baked into the fixed benchmark math behind on-prem's GPU count bounds (§2.5) |

This distinction is a first-class point for the write-up: **Bedrock batch billing has
no concept of "uptime" or idle capacity** — you pay per token processed, whenever the
job runs. SageMaker bills actual compute-hours needed (§2.4) — closer to Bedrock's
usage-based model than reserved time, but still gated by a fixed per-instance
throughput assumption. On-prem is the one platform that still bills for *reserved,
purchased hardware* (§2.5–§2.7), sized once from benchmarked throughput and fixed
regardless of day-to-day utilization within that capacity. That asymmetry is
probably the single most important insight the comparison should surface — see the
DBQ sensitivity chart in §5.

### 2.3 Bedrock pricing: both on-demand and batch, always

GovCloud does not offer Provisioned Throughput for this model, so `bedrock_cost.py`
computes cost under **both** standard on-demand pricing and batch-inference pricing
(AWS documents batch as a flat 50% discount off on-demand for supported models) and
returns both, rather than picking one via a toggle. `compare.py` and
`dbq_sensitivity.py` display them as two separate series/columns — "Bedrock (Normal)"
and "Bedrock (Batch)" — so the discount is visible side by side rather than baked
silently into a single number.

Confirmed: `gpt-oss-120b` qualifies for the batch-inference 50% discount in GovCloud.

### 2.4 SageMaker mode: instance count sized from DBQ throughput, two billing modes

`sagemaker_cost.py` sizes instance count from actual DBQ volume (scaled by
`growth_factor`, see §2.8) against the processing window:

```
scaled_requests_per_day = requests_per_day * growth_factor
compute_hours_needed = scaled_requests_per_day / dbqs_per_hour_per_instance
num_instances = ceil(compute_hours_needed / uptime_hours_per_day)
```

`dbqs_per_hour_per_instance = 36` is a documented throughput assumption (one
`ml.g6e.12xlarge` instance clears 36 DBQs/hour). From there, `monthly_cost()`
supports **two billing modes** via an `always_on` flag, because the two
scenarios in §5 (Current vs. Projected) reflect genuinely different real-world
billing:

- **`always_on=True`** (used for the **Current** scenario): each needed instance
  is billed as an always-on hosted endpoint, 24 hours/day regardless of actual
  compute-hours used —
  `compute_cost = num_instances * instance_hourly_cost * 24 * days_per_month`.
  This matches today's actual deployment: a real May 2026 GovCloud invoice
  (account 157412724613) shows `ml.g6e.12xlarge` "Hosting" billed for 799.298
  hours in a 744-hour month (31 days × 24 hrs) — i.e. the endpoint ran
  essentially continuously, not scaled down between nightly batch runs. Modeled
  this way at the Current scenario's volume, `compute_cost` lands within ~10%
  of that actual invoice line item — see §6.
- **`always_on=False`** (default; used for the **Projected** scenario): bills
  only the actual compute-hours needed —
  `compute_cost = compute_hours_needed * instance_hourly_cost * days_per_month`.
  `num_instances` is not a cost multiplier here, only a feasibility check (does
  this many instances, run in parallel, actually clear the processing window?).
  This models the on/off elastic billing this project is moving toward, not
  what's deployed today — see §5 for why the two scenarios intentionally use
  different billing modes rather than picking one.

No SageMaker Serverless Inference path in v1, which could make the elastic mode
achievable without manual on/off scheduling — can add later if useful.

**Instance type: `ml.g6e.12xlarge`** (GovCloud) — 4x NVIDIA L40S GPUs (48GB each,
192GB total VRAM), well above the ~61GB weight footprint of gpt-oss-120b at native
MXFP4 quantization, leaving headroom for KV cache across concurrent requests.

### 2.5 On-prem GPU sizing: 22/61 bounds from real throughput benchmarks

`onprem_cost.py` sizes GPU count independently of SageMaker — as a range derived
directly from real per-GPU throughput benchmarks applied to the workload's daily
token volume, not mirrored from any other platform's instance count:

```
Total daily tokens = 22,115,000,000  (21.4B input + 715M output)
Processing window = 16.5 hours = 59,400 seconds
Required aggregate throughput ~= 372,306 tokens/sec

Low bound  (gpu_count_low  = 22): 372,306 / 17,246 tok/s/GPU = 21.59 -> ceil = 22
High bound (gpu_count_high = 61): 372,306 /  6,095 tok/s/GPU = 61.09 -> 61
```

- `17,246 tok/s/GPU` — the *optimized* figure (vLLM `--async-scheduling -tp 2`,
  "Long Prompt" benchmark case, normalized per GPU).
- `6,095 tok/s/GPU` — the *unoptimized baseline* figure (vLLM, no optimizations,
  single GPU, "ShareGPT" mixed-conversation benchmark case).
- Source for both: GPUStack.ai Inference Performance Lab, "Optimizing GPT-OSS-120B
  Throughput on NVIDIA H100 GPUs"
  (docs.gpustack.ai/latest/performance-lab/gpt-oss-120b/h100/), pulled 2026-07-16.

So the low/high range is an **optimization-outcome range** (best case vs. worst
case for the optimization work done on the inference stack), not a
hardware-granularity or concurrency-guess range. `gpu_count_low = 22` and
`gpu_count_high = 61` are explicit, overridable constants in `OnPremConfig` — both
scaled by `growth_factor` (§2.8) before computing cost, and neither derived from
`sagemaker_cost.py`'s instance count. (An earlier version of this model derived
on-prem GPU count by mirroring the SageMaker instance count via a documented
L40S-to-H100 performance-ratio assumption; that mirroring approach has been
replaced by this benchmark-derived range, which is why `sagemaker_cost.py` no
longer feeds into `onprem_cost.py`.)

`gpus_per_node = 8` — H100s are racked in 8-GPU nodes (DGX/HGX-class servers);
GPU count rounds up to whole nodes for node-level costs (§2.7). See §2.6 for how
GPU pairs are costed for interconnect.

### 2.6 On-prem GPU interconnect: PCIe H100 + NVLink Bridge, not SXM

The `17,246 tok/s/GPU` figure behind `gpu_count_low` was benchmarked using `tp=2`
(tensor parallelism across a GPU pair) on H100 **SXM** hardware, which provides
GPU-to-GPU bandwidth via NVLink (900 GB/s). This project's on-prem GPU choice is
**PCIe** H100s (§6), on the basis that gpt-oss-120b's MoE architecture doesn't
need NVLink-class bandwidth for inter-node traffic. Plain PCIe (no bridge) can't
reach the bandwidth the 17,246 figure assumes for a GPU pair.

**Resolution:** add an NVLink Bridge accessory per GPU pair, not a switch to SXM.
SXM was rejected because it forces buying GPUs in blocks of 4 or 8 (HGX boards),
roughly doubles power draw per GPU (700W vs. 350W), and needs a specialized
liquid-cooled chassis that breaks this project's existing colo cost assumptions
(standard rack density). The NVLink Bridge gets a bridged PCIe pair to ~600 GB/s —
meaningfully faster than raw PCIe, though still below SXM's 900 GB/s NVSwitch
fabric — which is sufficient for a `tp=2` workload (bandwidth is only needed
between pairs, not all-to-all across many GPUs).

```
num_pairs = ceil(num_gpus / 2)
bridge_capex = num_pairs * nvlink_bridge_price_per_pair   # $300/pair
```

`bridge_capex` is summed alongside GPU, node, and network capex before dividing
by `amortization_years * 12` in the hardware amortization line.

**Caveat:** treat the `17,246 tok/s/GPU` figure as an optimistic upper bound for
the bridged-PCIe scenario, not a guaranteed match to the SXM benchmark it came
from (see the caveat comment in `config.py`'s `OnPremConfig.nvlink_bridge_price_per_pair`).

### 2.7 On-prem networking hardware: per-node NIC + cable

The cost stack was previously missing the networking hardware needed to actually
connect GPU nodes to each other and to the rest of the cluster — without it, the
model implicitly assumed free inter-node communication.

```
num_nodes = ceil(num_gpus / gpus_per_node)
network_capex = num_nodes * network_hardware_price_per_node   # $1,990/node
```

Priced **per node**, not per GPU — deliberately. Rationale: (a) the inter-node
link doesn't need training-cluster-grade bandwidth, since the MoE architecture
doesn't require NVLink-class bandwidth across nodes (only within a `tp=2` pair,
handled separately via the NVLink Bridge in §2.6); (b) the workload is
input-token-heavy, meaning most compute happens during prefill (parallelizable,
low inter-node chatter) rather than decode (the communication-heavy phase). A
shared node-level NIC is representative; per-GPU NICs would be
training-cluster-grade over-provisioning.

`network_hardware_price_per_node = $1,990.00` — NVIDIA ConnectX-7 400GbE
single-port NIC, $1,879.00 (cloudninjas.com, MPN MCX715105AS-WEAT, pulled
2026-07-16) + 400G QSFP-DD DAC cable, 3m, $111.00 (fs.com, pulled 2026-07-16).

### 2.8 Growth scenario: `growth_factor`

The workload figures (21.4B input tokens/day, 715M output tokens/day) are a
floor, not a ceiling — the project is expected to grow. `WorkloadConfig.growth_factor`
(default `1.0`) is a linear scaling knob applied across all three platforms, but
with structurally different effects:

- **Bedrock** absorbs growth automatically — pure per-token billing, no fixed
  capacity to resize, so cost scales linearly with `growth_factor` with no other
  changes needed (`bedrock_cost.py` scales `requests_per_day` before computing
  token totals).
- **SageMaker and on-prem do not absorb growth automatically** — both have fixed
  capacity (instances / GPUs) sized to clear the processing window at the
  base-case volume. At higher `growth_factor`, `sagemaker_cost.py` scales
  `requests_per_day` before computing `compute_hours_needed` (§2.4), and
  `onprem_cost.py` scales `gpu_count_low`/`gpu_count_high` (§2.5) before computing
  cost.

This restates the core structural asymmetry of the whole comparison: Bedrock's
lack of fixed capacity is an advantage under uncertain/growing volume, while
SageMaker/on-prem's fixed-capacity model means growth requires deliberate
re-provisioning (and re-purchasing, for on-prem).

### 2.9 On-prem investment analysis: capex payback and Bedrock breakeven volume

`onprem_cost.py`'s amortized `hardware_cost` line answers "what's the monthly
accounting cost of this hardware," but not the actual investment question:
given the upfront capex, how long would it take for the money saved by *not*
paying Bedrock's bill to pay that capex back, and at what DBQ volume does
Bedrock's linear per-token cost cross the (fixed, volume-independent) on-prem
monthly cost. `breakeven.py` answers both, for each on-prem bound against each
Bedrock mode, at `WorkloadConfig`'s projected volume:

```
monthly_opex        = power_cost + colo_cost + staff_cost                # excludes amortized hardware
savings_per_month    = bedrock_total_cost - monthly_opex
payback_months       = total_capex / savings_per_month                   # None if savings_per_month <= 0
breakeven_dbqs_per_day = onprem_total_cost / (bedrock_total_cost / requests_per_day)
```

`payback_months` assumes the projected volume is actually reached and sustained
for the whole payback period — at a much lower actual volume, on-prem's opex
alone can already exceed Bedrock's bill, in which case there's no payback at
all (`savings_per_month <= 0`). `breakeven_dbqs_per_day` is the volume at which
Bedrock's linearly-scaling cost equals a given on-prem bound's fixed monthly
cost: below it, Bedrock is cheaper; above it, the already-built on-prem cluster
is cheaper. `dbq_sensitivity.py`'s chart marks both On-Prem Low and On-Prem High
breakeven volumes (against Bedrock Batch) alongside the existing SageMaker
breakeven marker.

At the base-case values in `config.py`: On-Prem Low (22 GPUs, $987,946.97
capex) pays back in ~1.4 years vs. Bedrock Batch or ~0.7 years vs. Bedrock
Normal, with breakeven volumes of ~4,619 and ~2,310 DBQs/day respectively.
On-Prem High (61 GPUs, $2,707,290.43 capex) pays back in ~4.4 years vs. Bedrock
Batch or ~1.9 years vs. Bedrock Normal, with breakeven volumes of ~12,079 and
~6,039 DBQs/day. Today's actual volume (180 DBQs/day, §2.8) is far below every
one of these thresholds.

## 3. Script Architecture

| File | Purpose |
|---|---|
| `config.py` | Workload parameters + per-platform parameters (dataclasses) |
| `bedrock_cost.py` | Monthly cost for `gpt-oss-120b` on Bedrock (GovCloud), both on-demand and batch |
| `sagemaker_cost.py` | Instance count sized from DBQ throughput; billed always-on or at actual compute-hours (`always_on` flag) + S3 + data transfer |
| `onprem_cost.py` | GPU count is a benchmark-derived low/high range; amortized hardware (incl. NVLink bridges + networking) + power + colo + staff |
| `compare.py` | Loads config, runs all three modules under both Current and Projected volume (§5), prints both comparison tables, renders the monthly/annual/current bar charts |
| `dbq_sensitivity.py` | Sweeps `requests_per_day` to chart all four cost series against DBQ volume and find the Bedrock (Batch)/SageMaker and Bedrock (Batch)/On-Prem breakevens |
| `breakeven.py` | On-prem capex payback period and Bedrock breakeven volume, for each on-prem bound against each Bedrock mode (§2.9) |
| `data/pricing.json` | Source-of-truth pricing constants, each with a citation + pull date |

## 4. Parameters

### 4.1 Workload (shared, batch-reframed)

- `requests_per_day` — DBQs (documents/records) processed per batch run; `WorkloadConfig`'s default (11,234) is the follow-on/projected volume (§5), not today's actual
- `CURRENT_REQUESTS_PER_DAY` (module-level constant, not a `WorkloadConfig` field) — today's actual DBQs/day (180 as of 2026-07-19), used by `compare.py` to build the "Current" scenario via `dataclasses.replace()`
- `avg_input_tokens` — average input tokens per DBQ
- `avg_output_tokens` — average output tokens per DBQ
- `uptime_hours_per_day` — length of the daily processing window (16.5 hrs: 3:30 PM–8:00 AM); used for SageMaker's feasibility check and on-prem's benchmark math
- `days_per_month` — 30
- `growth_factor` — linear volume-scaling knob (default 1.0); see §2.8

### 4.2 Bedrock

- `input_price_per_1k` / `output_price_per_1k` — GovCloud on-demand rate, gpt-oss-120b
- `batch_input_price_per_1k` / `batch_output_price_per_1k` — GovCloud batch rate (50% off on-demand)
- `provisioned_model_units` — kept in config for schema parity with the assignment
  spec, but unused/`None` in v1 (not available in GovCloud for this model)

### 4.3 SageMaker

- `instance_type` — `ml.g6e.12xlarge` (GovCloud), 4x L40S 48GB GPUs
- `instance_hourly_cost` — from AWS GovCloud pricing page; billed per `num_instances` × 24 hrs/day (`always_on=True`, matching real invoice behavior — used for the Current scenario) or per actual `compute_hours_needed` (`always_on=False`, the default — used for the Projected scenario). See §2.4.
- `dbqs_per_hour_per_instance` — 36, throughput assumption driving `compute_hours_needed`, which sizes `num_instances` against the processing window
- `s3_model_size_gb` — for storage cost

### 4.4 On-Premises

- `gpu_count_low` / `gpu_count_high` — 22 / 61, explicit benchmark-derived GPU count bounds (§2.5), overridable and independent of any other platform's sizing
- `gpus_per_node` — 8; GPU count rounds up to whole nodes for node-level costs
- `gpu_unit_price` — per-GPU (H100 PCIe) price
- `nvlink_bridge_price_per_pair` — $300, one bridge per GPU pair (§2.6)
- `network_hardware_price_per_node` — $1,990, per-node NIC + cable (§2.7)
- `node_overhead_price` — per-node cost for chassis/CPU/RAM/storage, on top of the bare GPU cards
- `amortization_years` — 3–5 year useful life assumption
- `gpu_tdp_watts` / `host_overhead_factor` — GPU + server + cooling power draw, scaled by GPU count
- `power_cost_per_kwh` — $0.07–$0.15/kWh
- `colo_price_per_kw_month` — rack space + network, billed per kW (not a flat fee) — scales with GPU count
- `staff_hours_per_month` — engineering maintenance time
- `staff_hourly_cost` — fully-loaded engineer cost

## 5. Output

`compare.py` runs two scenarios — **Projected** (`WorkloadConfig`'s follow-on
volume, 11,234 DBQs/day, which on-prem's GPU count is benchmarked against) and
**Current** (`config.CURRENT_REQUESTS_PER_DAY`, today's actual, much lower daily
volume — 180 DBQs/day as of 2026-07-19). Bedrock cost scales down to the current
volume in both scenarios. SageMaker cost also scales down, but the two
scenarios deliberately use **different billing modes** (§2.4): Current bills
SageMaker as an always-on hosted endpoint (`always_on=True`), matching how it's
actually deployed and billed today; Projected bills only actual compute-hours
needed (`always_on=False`), modeling the on/off elastic billing this project is
moving toward — so the gap between the two SageMaker figures reflects both a
volume difference and a billing-model difference, not volume alone. On-prem's
cost is identical in both scenarios, since its fixed GPU count (§2.5) doesn't
depend on `requests_per_day` at all. This pairing is the point: at current
volume (and current SageMaker billing), cloud options are far cheaper than the
already-committed/right-sized on-prem cluster, but at the projected volume
on-prem becomes the cheaper option — showing on-prem as an investment that pays
off as DBQ volume grows, not a cost that wins on day one.

For each scenario, `compare.py` produces:
1. A printed comparison table: monthly *and annual* cost per platform (5 rows —
   Bedrock Batch, Bedrock Normal, SageMaker, On-Prem Low, On-Prem High), broken
   into cost components (input/output, compute/storage/transfer,
   hardware/power/colo/staff).
2. Bar charts (matplotlib): `output/comparison_chart.png` (Projected, monthly),
   `output/annual_comparison_chart.png` (Projected, monthly × 12), and
   `output/current_comparison_chart.png` (Current, monthly) — one bar per
   platform, titled with the scenario and its DBQ/day volume.

`dbq_sensitivity.py` additionally produces a line chart
(`output/dbq_sensitivity_chart.png`) sweeping `requests_per_day` from 0–20,000/day
across all four series. It calls `sagemaker_cost.monthly_cost()` at the default
`always_on=False` (the elastic, actual-compute-hours billing mode — §2.4), so
Bedrock's two lines and the SageMaker line are all smooth/linear; none of them
step in whole-instance jumps. On-Prem's two lines are flat horizontal lines
across the entire sweep: its GPU count comes from the fixed benchmark-derived
range (§2.5), not from `requests_per_day`, so it doesn't respond to this sweep
at all — which is the point, since fixed on-prem capacity costs the same
regardless of day-to-day DBQ volume (see §2.8). It marks the Bedrock
(Batch)/SageMaker breakeven volume if one exists in range, the Bedrock
(Batch)/On-Prem (Low) and Bedrock (Batch)/On-Prem (High) breakeven volumes
(§2.9), and the configured follow-on DBQ volume.

`breakeven.py` produces no chart — it prints the capex payback period and
Bedrock breakeven volume for each on-prem bound against each Bedrock mode
(§2.9), reusing the same cost modules so it stays in sync with `config.py`.

*(Extended from the original single-table/single-chart plan once the DBQ-throughput
sizing made the volume-sensitivity relationship worth visualizing directly.)*

## 6. Data Sourcing Plan for `data/pricing.json`

Every value needs: the number, its source URL, and the date it was pulled.

- [x] Bedrock GovCloud on-demand pricing for gpt-oss-120b — $0.18/1M input, $0.72/1M output tokens (source: aws.amazon.com/bedrock/pricing, GovCloud region filter, pulled 2026-07-13)
- [x] Bedrock GovCloud batch-inference discounted rate — 50% off on-demand: $0.09/1M input, $0.36/1M output tokens
- [x] `ml.g6e.12xlarge` GovCloud hourly price — $16.5339875/hr (source: aws.amazon.com/sagemaker/pricing, GovCloud US-East, pulled 2026-07-13)
- [x] SageMaker always-on billing behavior — real May 2026 GovCloud invoice (account 157412724613, billing period May 1–31 2026) shows `ml.g6e.12xlarge` "Hosting" billed for 799.298 hours in a 744-hour month at $16.5339375/hr ($13,215.54 total) — i.e. billed continuously, not scaled to actual daily compute-hours used. Confirms the always-on billing model in §2.4.
- [x] S3 storage + SageMaker endpoint data transfer GovCloud rates — $0.039/GB-month storage, $0.016/GB data in, $0.016/GB data out (source: actual GovCloud invoice, account 157412724613, May 2026 billing period — see `data/pricing.json` for line-item citations)
- [x] GPU hardware price for on-prem — NVIDIA H100 80GB PCIe, $30,970.79 (source: asacomputers.com, pulled 2026-07-13). PCIe chosen over SXM5 since MoE inference doesn't need NVLink-class bandwidth.
- [x] Per-node non-GPU overhead — $99,106.53/node (chassis, CPU/RAM, storage), estimated as 40% of the node's total GPU cost (8 × $30,970.79 × 0.40), the midpoint of a 30–50% overhead-above-card-price range for a complete production H100 deployment (source: cloudzero.com H100 cost guide, pulled 2026-07-17) — see `data/pricing.json` onprem.node_overhead_note. Supersedes an earlier bare-chassis estimate ($30,000/node, Supermicro SYS-821GE-TNHR barebone, broadberry.com, pulled 2026-07-14).
- [x] GPU power draw — 350W TDP (NVIDIA official H100 PCIe product brief)
- [x] Host/datacenter power overhead factor — 1.53x raw GPU TDP (source: Epoch AI, "GPUs account for ~40% of power usage in AI data centers," pulled 2026-07-17). Supersedes an earlier unsourced planning estimate of 1.4x.
- [x] Colo monthly cost — real Digital Realty quote (Ashburn, VA; 15kW committed, 36-month term): $312/kW MRC + $6,554 one-time NRC (cabinet install + power circuits + PDUs). Blended to $324.14/kW/month (NRC amortized over the 36-month term) so it scales with GPU count.
- [x] Power cost per kWh — $0.087/kWh (EIA industrial sector average, April 2026)
- [x] On-prem GPU count bounds (22/61) — derived from per-GPU throughput benchmarks: 17,246 tok/s/GPU (optimized) and 6,095 tok/s/GPU (unoptimized baseline), source: GPUStack.ai Inference Performance Lab, "Optimizing GPT-OSS-120B Throughput on NVIDIA H100 GPUs" (docs.gpustack.ai/latest/performance-lab/gpt-oss-120b/h100/), pulled 2026-07-16. See §2.5.
- [x] NVLink Bridge price — $300.00/pair (Dell/NVIDIA 2-slot NVLink Bridge, H100-compatible, source: itcreations.com, P/N RWJ7Y, pulled 2026-07-16). See §2.6.
- [x] Networking hardware price — $1,990.00/node (NVIDIA ConnectX-7 400GbE NIC, $1,879.00, cloudninjas.com, MPN MCX715105AS-WEAT + 400G QSFP-DD DAC cable 3m, $111.00, fs.com, both pulled 2026-07-16). See §2.7.
- [x] Fully-loaded staff hourly rate — $101.00/hr: $210K/yr, the midpoint of a $190K–$230K ML/infra engineer salary range (Robert Half 2026 Technology Salary Guide, via stealthagents.com, pulled 2026-07-17), ÷ 2,080 hrs/yr. Supersedes an earlier unsourced $85.00/hr placeholder.
- Noted for the presentation: secondary-market Hopper-class cards have been seen as low as $6,000-15,000 (vs. ~$25-30K new), worth a footnote/sensitivity scenario
- Still an unsourced assumption: `staff_hours_per_month` (20.0) — replace with a real estimate for your team.

## 7. Explicit Assumptions & Limitations (for the presentation)

- Workload is treated as fully batch/offline; no latency SLA is modeled.
- SageMaker's `num_instances` is sized from DBQ throughput (36 DBQs/hr/instance)
  against the processing window; `monthly_cost()` then bills that in one of two
  modes (§2.4). The Current scenario bills always-on (24 hrs/day/instance),
  confirmed against a real May 2026 GovCloud invoice showing the instance
  billed continuously rather than scaled down between batch runs (§6) — modeling
  it as actual-compute-hours-only would underestimate real cost by ~5x at that
  volume. The Projected scenario bills only actual compute-hours needed, modeling
  the on/off elastic billing this project is moving toward, not what's deployed
  today. On-prem's GPU count is an independent
  benchmark-derived range (22/61, §2.5), not mirrored from SageMaker's sizing —
  a real per-GPU throughput result, not a guessed ratio, though it does carry its
  own caveat: the 17,246 tok/s/GPU optimized figure was benchmarked on H100 SXM
  (NVLink), while this project uses PCIe H100 + NVLink Bridge (§2.6), which tops
  out lower (~600 GB/s vs. 900 GB/s) — treat that bound as an optimistic upper
  bound for the bridged-PCIe scenario.
- GovCloud pricing/availability is a moving target — figures are a snapshot as of
  the pull date recorded in `pricing.json`, not a live quote.
- Bedrock's MoE active-parameter efficiency vs. on-prem's need to provision for
  worst-case memory footprint is a real structural asymmetry the comparison should
  name, not paper over.
- On-prem hardware cost includes the bare GPU card price (NVIDIA H100 80GB PCIe,
  $30,970.79), a per-node overhead estimate ($99,106.53/node — 40% of the node's
  GPU cost, per a cloudzero.com H100 cost-guide range, pulled 2026-07-17;
  supersedes an earlier bare-chassis estimate of $30,000/node) for chassis/CPU/RAM/
  storage, per-GPU-pair NVLink Bridge cost ($300/pair, §2.6), and per-node
  networking hardware ($1,990/node, §2.7) — previously the model only counted GPU
  cards plus node overhead, which omitted the interconnect and networking
  hardware actually needed to run the cluster.
- `host_overhead_factor` (1.53x raw GPU TDP, covering CPU/RAM/fans/PSU plus
  datacenter cooling/PUE) is now sourced from Epoch AI's "GPUs account for ~40%
  of power usage in AI data centers" (pulled 2026-07-17), superseding an earlier
  unsourced planning estimate of 1.4x.
- `staff_hourly_cost` ($101.00/hr) is now sourced from the Robert Half 2026
  Technology Salary Guide (via stealthagents.com, pulled 2026-07-17): $210K/yr
  midpoint of a $190K-$230K fully-loaded ML/infra engineer range, ÷ 2,080 hrs/yr.
  Supersedes an earlier unsourced $85.00/hr placeholder. `staff_hours_per_month`
  (20.0) remains an unsourced assumption — replace with your real estimate.
- On-prem colo cost uses a real Digital Realty quote (Ashburn, VA, 15kW/36-month
  term): $312/kW/month recurring plus $6,554 one-time setup, blended to
  $324.14/kW/month (amortizing the one-time cost over the 36-month term) so it
  scales with GPU count, per the benchmark-derived sizing in §2.5.
- New H100 pricing (~$25-30K) is used as the base case; secondary-market Hopper-class
  cards have been observed as low as $6,000-15,000 post-Blackwell-generation price
  pressure — worth a footnote or sensitivity scenario in the presentation, since it
  could substantially change the on-prem breakeven point.
- `growth_factor` (§2.8) is a simple linear multiplier applied uniformly to daily
  volume; it does not model non-linear effects (e.g. GPU utilization efficiency
  changing at different concurrency levels, or SageMaker/on-prem needing a
  re-provisioning lead time that Bedrock doesn't).

## 8. Open Items

None blocking — all pricing inputs in §6 are populated in `data/pricing.json` and
all three cost modules plus both output scripts (`compare.py`,
`dbq_sensitivity.py`) are implemented and verified. `node_overhead_price` and
`host_overhead_factor` are derived/aggregate estimates rather than vendor
quotes (see §6); `staff_hours_per_month` remains an unsourced assumption;
everything else is a vendor quote or published pricing figure.

# Preparation in chunked sweeps

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · `f1d05ee`

Chunked solves are bound by the work done per lane and step
([steps-per-pass](steps-per-pass.md), [occupancy](occupancy.md)).
Preparation (`pointwise_solver(prepare=True)`) can replace subexpressions
that repeat across steps with prepared operands, so it could remove some
of that work. Two scripts test this on the rings of the
[hazard report](hazards.md): per-policy initial points, annual occupancy
and one discounted terminal total per component, float32, 8,192 policies,
360 steps, with the default plan (cohorts in memory, one kernel).

* [`prepared_sweeps.py`](prepared_sweeps.py) times JAX, Pallas and
  prepared Pallas in one process. It also records what the placement chose
  for each callback ([records](prepared-sweeps.jsonl)).
* [`duration_ceiling.py`](duration_ceiling.py) replaces every `exp` of a
  multiple of the duration with `1 + 0.01 x`. Every function stays
  duration-dependent, and the plan and storage are unchanged (the script
  checks this), but each factor costs one fused multiply-add. The time
  saved bounds what tabulating those factors by cell could gain
  ([records](duration-ceiling.jsonl)). It computes a different model, so
  only time is compared.

## Preparation changes nothing here

| Ring | Callbacks placed | Prepared bytes | JAX | Pallas | Prepared Pallas |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 16 | 17 | 0 | 527.13 | 103.26 [98.7–108.7] | 101.57 [97.5–105.6] |
| 8 × 64 | 65 | 0 | 699.05 | 175.51 [174.7–179.7] | 177.81 [175.2–180.1] |
| 16 × 16 | 17 | 0 | 1,040.39 | 188.13 [181.9–198.0] | 182.39 [180.9–185.2] |

Medians [minimum–maximum] in ms over ten interleaved samples.

The placement kept every payment rate and the discount weight in the loop
as "final output and cheap or inseparable operations". The kernel program
was identical, with 41 exponentials per cell at eight states with sixteen
components. The differences lie within the sample ranges. Compilation and
scratch were the same. The ring hazards were not placed at all. The
benchmark passes their state index as a default argument (`i=i`), which
`pointwise` reads as an input named `i`, so they are ineligible. That is a
property of the benchmark model, and the ceiling below bounds its cost.

## What tabulating duration factors could gain

| Ring | `exp` | Linear | Saving |
| --- | ---: | ---: | ---: |
| 8 × 1 | 75.85 | 74.46 | 1.8% |
| 8 × 16 | 104.78 | 91.62 | 12.6% |
| 8 × 64 | 176.04 | 126.42 | 28.2% |
| 16 × 16 | 181.22 | 171.56 | 5.3% |

Medians in ms over ten alternating samples.

The hazards' duration factors are worth under 2%, so most of a chunked
sweep's work is the rest of each lane's step: the factors in time and
age, survival and transfer arithmetic, and the loads and stores. The duration
factors of payment rates matter in proportion to the rates per state: 13%
at two rates per state and 28% at eight. At eight states with 64 rates,
exposure projection already saves 18% (139–140 against 170.57 ms in the
[projection cost report](projection-cost.md)) by summing exposure before
applying the rates.

## Consequence

Preparation does not help chunked sweeps of these workloads. A placement
rule that tabulated duration-only factors on Pallas could gain at most
2–13% up to two rates per state and 28% at eight. That overlaps with
projection, which is opt-in, and with the cost-based placement of the
compiler track. No GPU-specific change is proposed.

## Accuracy and limitations

Every Pallas leaf matched JAX within absolute tolerance 1e-4. The largest
absolute error was 2.3e-5, and the same held for changed operands. One
synthetic ring family and one device. The ceiling keeps one fused
multiply-add per factor; a table load would cost about as much.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0 JAX_ENABLE_X64=0
d=notes/measurements/kernel_limits
python $d/prepared_sweeps.py > $d/prepared-sweeps.jsonl
python $d/duration_ceiling.py > $d/duration-ceiling.jsonl
```

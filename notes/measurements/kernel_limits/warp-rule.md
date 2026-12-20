# Stage warps after chunked hazards and projection

20 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12 · `d24d437`

[All medians, ranges, scratch and compile times](warp-rule-tables.md) come
from the [benchmark](warp_rule.py). It follows the [stage
schedules](validation.md#stage-schedules), timed before [chunked
hazards](hazards.md) and [projection pruning](projection-cost.md). Automatic
dispatch, production tuning and the default schedule are unchanged.

## One warp once the cohorts are in memory

From 16 grid hazards or 16 grid payment tasks, forced Pallas keeps the
cohorts in memory and sweeps them in chunks of `32 × warps` lanes. The
stage rule raises warps for exactly those workloads: it reads at least
sixteen payments, or six moving states with sixteen payments. After
chunking it lost on every case where it changed the schedule, and so did
every other schedule tried.

| Case | JAX | Default | Rule | Best other schedule |
| --- | ---: | ---: | ---: | ---: |
| 6 states, 16 components | 399.30 | 72.42 | 124.54 (1124) | 94.20 (1122) |
| 8 states, 16 components | 528.66 | 103.71 | 146.74 (1124) | 114.15 (1122) |
| 16 states, 16 components | 1,039.62 | 185.87 | 259.06 (1124) | 215.90 (1122) |
| 3 states, 24 components | 270.22 | 60.55 | 75.95 (1112) | 87.77 (1122) |
| 8 states, 64 components | 699.83 | 177.05 | 352.03 (1124) | 224.67 (1112) |
| 6 × 16, 1,025 policies, 720 steps (held out) | 216.06 | 35.88 | 74.56 (11248) | – |

Medians in ms at 8,192 float32 policies unless stated. The default is
1111, or 11112 at 720 steps. Every other schedule tried (from 1112, 1122,
1124, 1222, 2222, 2444 and 2448; see the tables) lost 10–324%. The held-out case is
where the rule had cut 345 to 68 ms before chunking. The chunked default
now takes 36 ms and the rule doubles it.

On these workloads the payment conditions of the rule coincide with
chunking: sixteen grid payment tasks already move the cohorts into memory.
A stage in memory keeps the default warps. The
scalar-operation condition, which helped the wide network in registers,
was not re-measured.

**Float64.** The rule scaled the target by element size and chose 1248.
At 1,025 policies the six-state ring with sixteen components took 1,007.60
ms with 1248, 587.84 ms with 1122 and 529.45 ms with the default, against
561.97 ms on JAX. Eight states took 1,131.39, 669.08 and 607.25 ms against
736.72 ms on JAX. The earlier float64 regression came from the same
interaction. With chunking the default float64 plan now beats JAX on both.

The mechanism was not profiled. Each step adds arrivals and the ring tail
between two barriers after its chunks, which one warp passes without
waiting on others. This is a hypothesis, not a measurement.

## Projected sweeps

Projection removes the rates from the sweep and adds exposure stores. Here
more warps in the widest stages helped at eight states and hurt at sixteen.

| Case | Exposure rows | Default | 1112 | 1124 | Best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 states, 64 rates | 8 | 140.09 | 109.81 | 124.53 | 1112 |
| 8 states, 96 rates | 8 | 140.09 | 110.74 | 136.33 | 1112 |
| 8 states, 64 rates, one initial state (held out) | 8 | 138.98 | 108.56 | 120.85 | 1112 |
| 8 states, 128 lumps (held out) | 16 | 275.37 | 252.92 | 209.13 | 1124 |
| 16 states, 128 rates (held out) | 16 | 434.37 | 489.05 | 539.97 | default |

Medians in ms at 8,192 float32 policies. Two separate runs of the default
at eight states and 64 rates took 140.43 and 140.09 ms. One initial state gained as much as per-policy points, so
the gain does not come from the exact point series. Lumps keep two rows per
state (next state and death); 1224 took 212.73 ms and 1248 255.55 ms.

Scaling warps with exposure rows per state fitted the three eight-state
rate cases and the lumps, but predicted 1112 for sixteen states, where it
was 12.6% slower than the default. No rule is adopted for projected plans.
Projection stays a private hook with the default schedule.

## Registers and occupancy

[`warp_ptxas.py`](warp_ptxas.py) compiles each plan in a fresh process
and reads every stage kernel with `ptxas -v` for sm_86 ([records](warp-ptxas.jsonl)).
Every kernel used 249–255 registers per thread and no shared memory. That
limits each multiprocessor to eight resident warps whatever the warps per
program, so more warps trade concurrent programs for threads per program
without changing occupancy.

| Widest stage (512 lanes) | Spill bytes, default | Spill bytes, faster or tested schedule | Time change |
| --- | ---: | ---: | ---: |
| 8 states, 64 rates, projected | 0 | 0 (1112) | −21.6% |
| 8 states, 128 lumps, projected | 360 | 948 (1124) | −24.1% |
| 16 states, 128 rates, projected | 576 | 1,192 (1112) | +12.6% |
| 8 states, 64 rates | 24 | 0 (1112) | +26.9% |

Narrower stages kept their spills (0–120 bytes) except the 256-lane lump
stage at two warps (48 to 56). Spills grow with warps at sixteen states,
which fits its loss, but the lump plan gained while its spills grew 2.6×
and the unprojected plan lost while they vanished. Neither occupancy nor
spills predict the direction. Only projected plans contract exposure and
exact point series per program; whether that serial work is what more
warps amortize is untested, because Nsight Compute cannot attach to this
runtime.

## Accuracy

Every leaf of every variant passed against JAX with absolute tolerance
1e-4 and relative tolerance 3e-5, on the original and on changed ages and
initial durations using the same executable. The largest absolute errors
were 1.7e-4 in float32 and 1.4e-14 in float64.

## Limitations

- One synthetic ring family, all at 360 steps except one held-out case.
- The rule's scalar-operation branch and stages in registers were not
  re-measured.
- The projected sweep gains at eight states are unexplained by registers,
  spills or occupancy.
- Every schedule ran in one process per group; separate traces of the
  same schedule varied by up to 4.4% in the [earlier
  validation](validation.md#stage-schedules).

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).
Run serially from the repository root.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0
d=notes/measurements/kernel_limits
for group in chunked projected heldout rows; do
  JAX_ENABLE_X64=0 python $d/warp_rule.py --group $group > $d/warp-rule-$group.jsonl
done
JAX_ENABLE_X64=1 python $d/warp_rule.py --group float64 > $d/warp-rule-float64.jsonl
JAX_ENABLE_X64=0 python $d/warp_ptxas.py > $d/warp-ptxas.jsonl
(cd $d && python warp_rule_report.py > warp-rule-tables.md)
```

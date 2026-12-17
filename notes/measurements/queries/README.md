# Private occupancy and contribution queries

The [planner](../../../src/jact/_queries.py) takes one optional occupancy
request, a mapping of payment requests and a mapping of counts and exposure.
It returns the same plan, inputs and placement as the existing solve binder.
The experimental solver's private `_execute` method runs the plan on the
chosen engine. This experiment keeps the existing result structure and
public dispatch. The [paired valuation](../../../tests/test_pallas_valuation.py)
shows the complete binding and independent numerical reference.

## Numerical contract

* Occupancy has shape `(1 + records, batch, reachable states)` in solver
  order. The first snapshot is the initial distribution. The other
  snapshots follow `record_every` solver steps. Without a restriction it
  uses the existing state probability reduction.
* An inclusive minimum duration is an integer number of solver steps.
  At boundary step `i`, retain regular cells with index at least the minimum
  and exact points with initial duration at least
  `(minimum_steps - i) / steps_per_unit`. This uses the solver's discrete
  cell positions, including its final overflow convention. A compressed
  tail is included in full. A threshold beyond its representative duration
  is rejected when cells were actually discarded. A duration restriction
  disables marginal storage. States without inflow stay empty. On JAX an
  absorbing state, or one whose rates are independent of duration, keeps
  the cells below the largest minimum and one overflow cell, which is
  exact because its cells only shift or share one hazard; Pallas keeps
  its grid ([measurements](#window-storage-under-minimum-durations)). Neither
  engine returns density histories to compute this output.
* Several named occupancy requests can share one solve. Each has its own
  minimum duration and an interval `every` that divides the step count,
  defaulting to `record_every`. The result is a mapping of names to
  snapshot arrays, each starting at time zero. A single unnamed request
  with its own interval keeps the array result. The base snapshot
  interval is the greatest common divisor of the requested intervals.
  Streams without their own interval keep `record_every`, even below the
  base. JAX reduces each distinct minimum and weight at each base
  boundary and keeps every `stride`-th row for each request, so no output buffer enters the scan carry. Pallas
  writes each request only at its own boundaries. Neither engine stores
  density histories. Automatic dispatch excludes multiple schedules.
* Payment selection is a set of declared component names. Omission selects
  all components. Unknown, empty and duplicate selections fail validation.
  Grouping by component uses declaration order. Grouping by kind includes
  all four kinds. State attribution uses the source of a transition and
  includes every reachable state, even those with no selected payments.
  Multiple selections share task identifiers. The union of selected
  components determines which payment attachments and clocks survive.
  The original transition graph and declared initial states remain intact.
* Transition counts integrate unit transition lumps on a named edge.
  Exposure integrates a unit state rate. These share the numerical solver's
  treatment of competing risks and same-step arrivals. The measures have
  a separate namespace from declared components and cannot enter payment
  totals. Requests for the same measure share a task.
* Each stream can specify a positive step interval dividing the total
  step count. The default follows the snapshot schedule. Terminal requests
  have no recording interval or time axis. Rate and lump weights apply
  at the midpoint. Event weights apply at the left endpoint. JAX adds
  independently scheduled contributions directly to the appropriate
  output bin inside the scan. Pallas writes completed intervals and resets
  only the corresponding accumulators, carrying partial intervals between
  stages. Buffer estimates use each request's schedule.

## Checks

The paired valuation compares annual snapshots and 3-, 8-, 12- and
72-step streams with a monthly reconstruction, including time zero, two
initial point sources, nonuniform event dates and a six-month cutoff.
It changes event dates on one executable and checks the GPU lowering for
a Triton call. [Additional tests](../../../tests/test_queries.py) cover
dead payment clocks, overlapping groups, all-zero results, invalid
schedules, output sizes, reverse-mode derivatives and a one-step chain.

The [tree comparison](../../../tests/test_tree_queries.py) uses eight
numerical XGBoost trees fitted to synthetic inputs. The fixture contains
native prediction probes below, at and above float32 splits and on missing
inputs. The model uses a zero base score and identity link. The valuation
applies a separate exponential link to the score for recovery and income.
The test compares prepared and ordinary callbacks over 360 steps with a
changed feature and hazard scale on the same executable. It checks that a
policy factor is shared and comparisons remain in the loop. This fixture
does not exercise categorical splits or other objectives. XGBoost is
only needed to regenerate it with `tools/fit_tree_fixture.py`.

## Reproduction

Use Python 3.12 with the [CUDA pins](../../../.github/cuda/0.7.2.txt).
The benchmark flag selects the query path for the timed executable.
The reference remains ordinary JAX using the original probability and
cashflow view arguments.

```bash
export PYTHONPATH=src JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
JAX_PLATFORMS=cpu python -m pytest -q
python -m pytest -q --require-cuda tests/test_queries.py tests/test_tree_queries.py tests/test_pallas_valuation.py
JAX_PLATFORMS=cpu python notes/measurements/output_planning/*/schemas.py > /tmp/queries.jsonl
wc -l /tmp/queries.jsonl
sha256sum /tmp/queries.jsonl
bash tools/benchmark_disability.sh /tmp/disability-queries --queries
```

All 864 output descriptions matched the [historical checksum](../output_planning/c3ca008-20261213T215200Z/schemas.txt).

## Disability comparison on one RTX A4000

The [runner](../../../tools/benchmark_disability.sh) records a separate
process for each combination of model, preparation, engine, precision,
batch and block size. The [environment](environment.json) lists the base
revision and working source hashes. The [package check](packages.txt)
matched the CUDA pins. [Raw measurements](results.jsonl) include tracing
through compilation, cold execution, allocator peak, preparation cost,
sample counts, ten warm samples including preparation and the changes
after replacing the tables. CPU tests ran concurrently with part of the
sweep. GPU measurements ran serially.

For 8,192 policies in float32, warm medians in milliseconds were as follows.

| Model | Ordinary JAX | Pointwise JAX | Manual JAX | Automatic JAX | Manual Pallas | Automatic Pallas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 97.73 | 99.56 | 77.35 | 77.39 | 15.30 | 15.25 |
| Shared | 125.90 | 127.93 | 105.04 | 104.94 | 16.56 | 16.28 |
| Limited | 66.50 | 72.04 | 47.81 | 47.94 | 10.92 | 11.01 |

Preparing blocks of 1,024 policies reduced the allocator peak on both
engines from 132.19 MiB to 68.19 MiB for full history and 36.19 MiB for
the limited valuation. With blocking, automatic Pallas took 15.24, 16.39
and 10.89 ms respectively. The corresponding automatic JAX medians were
77.48, 104.40 and 47.39 ms. At full history the two automatic JAX medians
without blocking were within 0.4% of the [previous run](../shared/results.jsonl).
On the limited valuation automatic JAX took 7.3% longer without blocking
and 6.2% longer with blocking. A comparison across processes also includes
backend compilation choices and machine variability.

All 66 combinations matched the previous run's sampling counts and
preparation sizes. Every fixed-shape parameter update changed present
value on the existing executable. Across both inputs at identical
limits, maximum absolute errors against ordinary JAX were 1.79e-7 for
occupancy and 0.01172 for present value in float32. Float64 maxima were
2.23e-16 and 1.46e-11. The raw compression and tail errors compare
different duration assumptions and are excluded from those maxima.

For 1,025 policies with whole-array preparation, warm medians in ms were
as follows. The limited float64 case continues to favor JAX.

| Model | Precision | Ordinary JAX | Pointwise JAX | Manual JAX | Automatic JAX | Manual Pallas | Automatic Pallas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | f32 | 40.88 | 44.76 | 14.26 | 14.11 | 2.40 | 2.41 |
| Original | f64 | 129.30 | 129.88 | 102.07 | 102.08 | 93.82 | 93.70 |
| Shared | f32 | 46.23 | 42.25 | 15.73 | 15.70 | 2.58 | 2.70 |
| Shared | f64 | 151.47 | 152.47 | 124.25 | 124.24 | 112.97 | 112.97 |
| Limited | f32 | 58.91 | 57.93 | 37.46 | 33.80 | 1.69 | 1.67 |
| Limited | f64 | 82.02 | 85.99 | 55.79 | 57.28 | 60.18 | 60.34 |

The disability sweep and regression profiles used unrestricted occupancy.
After the sweep a float64 test at a minimum duration of two months
revealed that JAX divided a step count by the frequency in float32.
The measured revision of `DurationOccupancy` computed
`threshold = (self.minimum - step) / self.steps_per_unit`. The updated
implementation converts the numerator to the point duration dtype before
division. The change only affects duration-restricted snapshots.

### Legacy profile checks

Each of the six [regression profiles](profiles.jsonl) emitted four Triton
calls at 8,192 policies. Compared with the [two historical runs](../../reflections/gpu_stabilization.md),
the largest increase above either historical JAX median was 0.32 ms
for disability combined. Every Pallas median was below the higher
historical median. Individual samples overlap previous medians, so this
run alone gives weak evidence for small speedups.

| Profile | JAX median ms | Pallas median ms | Pallas range ms |
| --- | ---: | ---: | ---: |
| Disability probability | 143.36 | 16.15 | 15.42–17.14 |
| Disability combined | 124.05 | 19.57 | 18.81–20.18 |
| Disability terminal | 121.45 | 19.23 | 18.34–19.85 |
| Asymmetric probability | 148.45 | 23.82 | 22.90–25.04 |
| Asymmetric combined | 126.76 | 30.15 | 29.70–30.88 |
| Asymmetric terminal | 123.44 | 29.62 | 29.34–30.29 |

## Nine-state portfolio

The [scale benchmark](../../../benchmarks/benchmark_query_scale.py) compares
inline JAX rates with shared risk, attained age and duration-dependent
scores over 60 monthly steps. The combined projection includes a terminal
care payment, annual exposure and transition counts. Each row gives warm
medians in milliseconds from ten interleaved calls after three warmups.

| Policies | Output | [CPU inline](scale-cpu.jsonl) | CPU shared | [GPU inline](scale-gpu.jsonl) | GPU shared JAX | GPU shared Pallas |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,025 | Occupancy | 68.87 | 60.88 | 5.61 | 5.54 | 0.79 |
| 1,025 | Combined | 83.20 | 65.44 | 6.80 | 6.78 | 0.96 |
| 16,385 | Occupancy | 909.67 | 414.68 | 20.56 | 21.16 | 8.16 |
| 16,385 | Combined | 1,054.20 | 459.43 | 28.15 | 28.19 | 9.77 |

Sharing reduced the larger CPU combined median by 56%. The GPU JAX
combined median changed by less than 0.2%. Pallas emitted one Triton call
per projection. Maximum absolute differences from inline JAX across all
leaves were below 2.4e-6. The smaller combined Pallas samples spanned
0.92–3.41 ms, so the median alone understates the variability. These
measurements support testing CPU field sharing before considering another
backend. The reference and shared runs also use different output bindings.

## Fitted-model derivatives

The existing [hybrid benchmark](../../../benchmarks/benchmark_gpu_fitting.py)
uses Pallas for the forward solve and recomputes a JAX solve for the
derivative. At 1,025 policies the [ten-sample run](fitting.jsonl) gave
a median of 3.50 ms for a directional derivative versus 3.28 ms for JAX.
Three parameter updates took 40.82 ms versus 41.26 ms. The hybrid update
samples ranged from 40.73 to 45.17 ms, so the small median advantage
provides little evidence for switching the default.

The seven-policy derivative probes include reverse products, batched
gradients, a second derivative, zero initial mass and perturbations around
an event. The largest probe difference was 2.99e-8 or less. The central
difference on a smooth network bias differed from the analytic result by
1.05e-7 or less. At full batch size the logical pullback leaves occupied
4,140 bytes for the hybrid and 1,845,288 bytes for JAX. These counts
precede optimization, include aliases and cannot establish peak memory.

## Tree placement

The [cost comparison](tree_cost.py) evaluates the first two policy-only
trees or all eight trees, including duration, attained age and joint
splits. The [raw results](trees.jsonl) include preparation decisions,
temporary storage estimates and ten interleaved samples per executable.
The combined solve returns occupancy, income, exposure and recovery counts.
Times are resident warm medians in milliseconds.

| Policies | Trees | Output | Ordinary JAX | Prepared JAX | Prepared Pallas |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1,025 | 2 | Occupancy | 4.84 | 4.84 | 0.46 |
| 1,025 | 2 | Combined | 6.48 | 6.88 | 0.60 |
| 1,025 | 8 | Occupancy | 10.33 | 12.43 | 1.56 |
| 1,025 | 8 | Combined | 13.24 | 14.94 | 2.31 |
| 8,192 | 2 | Occupancy | 4.23 | 3.88 | 1.95 |
| 8,192 | 2 | Combined | 7.25 | 7.25 | 3.08 |
| 8,192 | 8 | Occupancy | 86.58 | 91.97 | 10.49 |
| 8,192 | 8 | Combined | 93.28 | 99.13 | 17.29 |

For the larger combined solve, two trees prepared one 32,768-byte policy
factor. Eight trees prepared 82,613,920 bytes, including three policy by
time arrays and four arrays for exact durations. The JAX scratch estimate
rose from 27,250,328 bytes for ordinary evaluation to 109,826,816 bytes
with preparation. Ordinary JAX took 93.09–93.46 ms versus 98.61–99.74 ms
with preparation. The analogous Pallas range was 16.65–18.27 ms.
All eight-tree cases were slower with preparation on JAX. Retain the
ordinary path for cheap comparisons and test grouping factors by dependency
before extending the interpolation heuristic to trees. Pallas used one
Triton call with policy-only trees and four with the full ensemble.
The largest absolute Pallas differences were 1.20e-7 for occupancy and
0.000489 for total income, within the comparison tolerances.

### After grouping by dependency

A [rerun](tree-cost-grouped.jsonl) after automatic preparation learned to
group sums by dependency adds a "placed" column for the JAX placement rule.
Eight trees now prepare 47.22 MB instead of 82.61 MB.

| Policies | Trees | Output | Ordinary JAX | Prepared JAX | Placed JAX | Prepared Pallas |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1,025 | 8 | Occupancy | 10.41 | 11.80 | 10.17 | 1.40 |
| 1,025 | 8 | Combined | 13.12 | 13.10 | 11.77 | 2.01 |
| 8,192 | 8 | Occupancy | 86.73 | 94.05 | 86.93 | 9.47 |
| 8,192 | 8 | Combined | 93.25 | 94.47 | 91.96 | 14.82 |

The combined Pallas solve fell from 17.29 to 14.82 ms (14.39–15.48 ms).
Two-tree cases were unchanged. The [scale comparison](scale-grouped.jsonl)
does not use automatic preparation and moved by less than 2% in every case.

## Paired historical changes

The [paired comparison](paired.py) reruns each disability case whose
warm median moved by at least 5% from the [previous run](../shared/results.jsonl).
It interleaves the legacy binding and the query binding in one process.
The [raw results](paired.jsonl) hold one environment record per precision.
No float64 case crossed the threshold. Ten float32 cases did, with
historical ratios from 0.90 to 1.20. Paired query medians were within
1% of legacy medians in every case and outputs were bit-identical.

| Shared | Compressed | Preparation | Engine | Policies | Block | Historical ratio | Legacy ms | Query ms | Ratio |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No | No | Pointwise | JAX | 1,025 | — | 1.082 | 41.21 | 41.27 | 1.001 |
| Yes | No | Ordinary | JAX | 1,025 | — | 1.199 | 43.63 | 43.81 | 1.004 |
| Yes | No | Automatic | Pallas | 1,025 | — | 1.074 | 2.42 | 2.42 | 1.001 |
| Yes | Yes | Pointwise | JAX | 8,192 | — | 1.090 | 64.42 | 64.98 | 1.009 |
| Yes | Yes | Manual | JAX | 8,192 | — | 1.057 | 38.39 | 38.51 | 1.003 |
| Yes | Yes | Automatic | JAX | 8,192 | — | 1.073 | 40.68 | 40.76 | 1.002 |
| Yes | Yes | Automatic | JAX | 8,192 | 1,024 | 1.062 | 38.68 | 38.66 | 0.999 |
| Yes | Yes | Ordinary | JAX | 1,025 | — | 0.950 | 58.70 | 58.84 | 1.002 |
| Yes | Yes | Manual | JAX | 1,025 | — | 1.091 | 36.04 | 36.00 | 0.999 |
| Yes | Yes | Automatic | JAX | 1,025 | — | 0.904 | 33.51 | 33.46 | 0.998 |

The 19.9% historical increase for shared ordinary JAX at 1,025 policies
did not persist in paired samples. Single samples reached 68.76 and
91.10 ms in two query runs, so compare ranges as well as medians. The
historical changes reflect process and machine variability rather than
the planner.

## Occupancy schedules

The [schedule comparison](occupancy_schedules.py) runs a four-transition
disability model over 360 monthly steps with a policy-specific onset scale.
The legacy reference runs a separate ordinary JAX solve per schedule.
The nested scenario requests annual and five-year occupancy with monthly
disabled exposure, giving a twelve-step base. The coprime scenario requests
three- and eight-step occupancy, giving a one-step base. Gradients use a
weighted sum of disabled occupancy and exposure with respect to each
policy's scale. The script was line-wrapped by the formatter after the
first run. Its syntax tree is unchanged, but the hash recorded in
[the first run](schedules.jsonl) refers to the unwrapped file. The
[current results](schedules-remat.jsonl) use the solver with per-step
rematerialization described below. Times are warm medians in
milliseconds from ten interleaved samples. Scratch is the compiled
temporary size in MB.

| Policies | Scenario | Legacy | Fused JAX | Fused Pallas | Legacy gradient | Fused gradient | Legacy gradient scratch | Fused gradient scratch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | Nested | 21.62 | 9.05 | 1.44 | 122.28 | 45.30 | 547.7 | 72.6 |
| 1,025 | Coprime | 16.65 | 9.40 | 1.33 | 97.94 | 35.89 | 193.0 | 555.0 |
| 8,192 | Nested | 185.65 | 64.34 | 9.83 | 825.44 | 302.32 | 4,377.1 | 579.7 |
| 8,192 | Coprime | 130.26 | 74.22 | 8.62 | 638.52 | 234.52 | 1,542.5 | 4,436.0 |

All leaves agreed with the legacy solves to 3.3e-7 and all gradients to
3.4e-8. Pallas emitted four Triton calls per projection. Sample ranges did
not overlap between legacy and fused executables. Fusing reduced forward
scratch for nested schedules, from 38.9 to 26.7 MB at 8,192 policies.
The coprime JAX forward used 47.6 MB against 40.2 MB because it reduces
at every step before striding. Output requirements give 16.4 MB for the
coprime occupancy, compared with 71.0 MB for the dense base history.
Before per-step rematerialization the fused gradients at 8,192 policies
took 501.77 and 234.36 ms and legacy gradients took 1,114.86 and 932.16 ms.

A one-step base makes the checkpointed scan save the carry at every step.
The ungrouped coprime gradient therefore needs 2.9 times the scratch of
two separate solves while running 2.7 times faster.

### Shared snapshot histories

The [December 17 run](schedules-shared.jsonl) adds a control to
[the schedule benchmark](occupancy_schedules.py). Both JAX variants run
one fused solve. The control keys the scan history by request name and
the implementation keys it by minimum duration and weight. Both reduce
on the same base grid. Separate legacy solves supply the reference.
The comparison includes forced Pallas for forward values and ordinary
JAX for gradients. Maximum absolute differences from the reference were
3.28e-7 forward and 3.36e-8 for gradients.

Warm medians [minimum–maximum] in ms over ten interleaved samples on one
RTX A4000 with JAX 0.7.2, float32. Scratch is compiled temporary storage
in decimal MB. The threshold for investigation was a 10% median slowdown.

| Policies | Schedule | Pass | Separate histories | Shared | Separate scratch | Shared scratch |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1,025 | nested | forward | 8.92 [8.86–9.00] | 8.91 [8.84–10.19] | 3.36 | 3.36 |
| 1,025 | nested | gradient | 45.05 [45.00–45.08] | 44.94 [44.87–44.98] | 72.55 | 72.17 |
| 1,025 | coprime | forward | 9.29 [9.22–10.04] | 9.25 [9.18–11.25] | 5.96 | 5.96 |
| 1,025 | coprime | gradient | 35.84 [35.72–35.97] | 36.57 [36.47–36.79] | 555.05 | 549.12 |
| 8,192 | nested | forward | 63.77 [63.67–63.94] | 64.11 [63.65–64.94] | 26.75 | 26.75 |
| 8,192 | nested | gradient | 302.56 [302.13–303.50] | 302.36 [302.02–302.69] | 579.74 | 576.69 |
| 8,192 | coprime | forward | 73.93 [73.85–74.02] | 74.23 [73.84–74.82] | 47.59 | 47.59 |
| 8,192 | coprime | gradient | 234.77 [234.55–235.28] | 235.08 [234.76–235.96] | 4436.04 | 4388.59 |

At 8,192 policies the logical base histories including time zero fell
from 6.09 to 3.05 MB for nested schedules and from 70.98 to 35.49 MB for
coprime schedules. Compiled forward scratch was identical down to the
byte in all four comparisons. Gradient scratch fell by 3.05 and 47.45 MB
at 8,192 policies. The largest slowdown was 2.0% for the coprime gradient
at 1,025 policies, with disjoint timing ranges. Forward medians changed
by less than 0.6%. Sharing saves some reverse-mode storage. The dominant
cost for coprime gradients remains the saved carries at every step.

### Window storage under minimum durations

Storage now follows each state's requirements instead of the whole query.
Under minimum-duration occupancy every state previously kept the full
duration grid. On JAX a state now keeps the cells below the largest minimum
and one overflow cell when that overflow is exact. This holds when the state
is absorbing, because its mass only shifts, or when its intensities and
payments are proven independent of duration while tracing, because every
cell decays at one rate. The [window benchmark](storage_windows.py) runs
one fused JAX query on the schedule model. Its `dead` state is absorbing
and `healthy` has duration-independent rates. The monthly query requests
all mass and a three-month minimum. The annual query requests all mass and
three- and twelve-month minimums. The grid control is the oracle;
`absorbing` windows only `dead`. The [December 17 run](storage-windows.jsonl)
used ten interleaved samples on one RTX A4000 with JAX 0.7.2 in float32.
Maximum absolute differences were 6.0e-7. Gradients ran at 1,025 policies
only. With monthly snapshots the control's reverse mode needs about 13 GB
at 8,192 policies.

Warm medians [minimum–maximum] in ms; compiled scratch in decimal MB.

| Policies | Schedule | Pass | Grid | Absorbing | Window | Scratch: grid, absorbing, window |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1,025 | monthly | forward | 32.26 [32.15–32.38] | 19.31 [19.18–19.43] | 10.63 [10.56–10.72] | 8.92, 7.47, 5.99 |
| 1,025 | monthly | gradient | 87.67 [87.46–87.78] | 66.07 [65.90–66.15] | 42.54 [42.47–42.61] | 1620.74, 1090.89, 562.44 |
| 1,025 | annual | forward | 23.94 [23.81–24.11] | 13.79 [13.53–13.83] | 8.65 [8.56–8.68] | 6.32, 4.85, 3.41 |
| 1,025 | annual | gradient | 113.74 [113.58–114.02] | 79.65 [79.52–79.83] | 52.16 [52.06–52.29] | 202.60, 138.58, 75.97 |
| 8,192 | monthly | forward | 230.72 [230.67–230.83] | 164.32 [164.26–164.47] | 86.59 [86.52–86.68] | 71.29, 59.65, 47.85 |
| 8,192 | annual | forward | 171.10 [171.00–171.28] | 125.22 [125.05–125.39] | 68.08 [68.02–68.20] | 50.51, 38.68, 27.24 |

Against the grid, forward medians fell by 60–67% and gradients by 51–54%,
with disjoint ranges throughout. Gradient scratch fell by about two thirds.
The continuous carry fell from 1,080 cells per policy to 368 monthly
and to 386 annually. For comparison, all mass alone took 73.92 ms at 8,192
policies, where `healthy` is marginal; the monthly query now costs 17% more.
[Regressions](../../../tests/test_public_queries.py) check occupancy,
exposure, counts and gradients through both kinds of window against the
full state, with exact initial points and compressed tails.

Pallas has no window storage. Its storage changes only for states without
inflow, whose values were bit-identical to the grid on CUDA in both
precisions. A probe at 8,192 policies on forced Pallas compared two plain
schedules with all mass plus a three-month minimum, with and without the
absorbing `dead` state. With `dead` the medians were 9.87 and 12.22 ms.
Without it they were 9.00 and 10.23 ms. The minimum's masking of the other
states costs about 1.2 ms. The absorbing grid adds about 1.1 ms, or 9% of
the query. A Pallas window could save at most that, minus its own upkeep,
which is below the 10% threshold for investigation. Pallas windows are
therefore not built.

### Legacy parity

The [parity benchmark](legacy_parity.py) checks the Q6 exit gate on the
schedule model with three declared payments. Each pair requests the same
numbers through `probability` and `cashflow_views` or through a query:
occupancy, payments by component, a discounted terminal total, and all of
these plus exposure of `disabled`. Exposure is a declared unit rate on the
legacy side and a measure on the query side. Each engine's legacy solve is
the oracle. The tolerance, set before the run, was a 5% median difference. The [December
17 run](legacy-parity.jsonl) used ten interleaved samples on one RTX A4000
with JAX 0.7.2 in float32.

| Policies | Engine | Request | Legacy | Query | Ratio | Scratch |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1,025 | JAX | occupancy | 11.28 [9.11–11.34] | 11.26 [9.10–11.37] | 0.998 | 5.96 |
| 1,025 | JAX | raw | 7.97 [7.93–8.02] | 7.96 [7.94–8.02] | 0.998 | 3.00 |
| 1,025 | JAX | pv | 7.10 [7.08–7.14] | 7.12 [7.09–7.13] | 1.003 | 3.01 |
| 1,025 | JAX | combined | 10.30 [10.23–10.40] | 10.32 [10.23–10.36] | 1.002 | 5.99 |
| 1,025 | Pallas | occupancy | 1.48 [1.47–1.49] | 1.48 [1.46–1.50] | 0.999 | 4.46 |
| 1,025 | Pallas | raw | 1.70 [1.68–1.72] | 1.70 [1.69–1.73] | 1.002 | 4.04 |
| 1,025 | Pallas | pv | 1.62 [1.60–1.63] | 1.62 [1.61–1.63] | 1.001 | 1.64 |
| 1,025 | Pallas | combined | 1.83 [1.81–1.86] | 1.83 [1.81–1.84] | 1.000 | 6.13 |
| 8,192 | JAX | occupancy | 73.62 [73.46–73.68] | 73.54 [73.41–73.66] | 0.999 | 47.65 |
| 8,192 | JAX | raw | 62.01 [61.98–62.11] | 62.00 [61.92–62.10] | 1.000 | 23.86 |
| 8,192 | JAX | pv | 61.38 [61.27–61.45] | 61.38 [61.32–62.02] | 1.000 | 23.96 |
| 8,192 | JAX | combined | 75.43 [75.33–75.51] | 75.31 [75.20–75.49] | 0.998 | 47.72 |
| 8,192 | Pallas | occupancy | 9.85 [9.82–9.96] | 9.86 [9.78–9.91] | 1.001 | 35.62 |
| 8,192 | Pallas | raw | 11.59 [11.47–11.70] | 11.58 [11.46–11.77] | 0.999 | 32.25 |
| 8,192 | Pallas | pv | 11.00 [10.80–11.15] | 11.00 [10.86–11.35] | 1.000 | 13.04 |
| 8,192 | Pallas | combined | 12.42 [12.34–12.55] | 12.47 [12.40–12.82] | 1.004 | 48.96 |

Every query result was bit-identical to its legacy result, and compiled
scratch matched to the byte. Median ratios ranged from 0.998 to 1.004
with overlapping ranges, so equivalent requests cost the same on both
engines. The combined query replaces separate solves for occupancy,
payments and the discounted total. At 8,192 policies it took 75.31 ms
on JAX against 196.92 ms for the three separate solves, and 12.47 ms
against 32.44 ms on Pallas.

### Checkpoint groups

The private `checkpoint_every` option of `prepare_queries` checkpoints
groups of base blocks in the reference scan and rematerializes each block
inside a group. It must be a multiple of the snapshot base and divide the
step count. The default checkpoints every base block. The
[sweep](checkpoint_groups.py) differentiates the disabled occupancy loss
at 8,192 policies. The [current results](checkpoint-groups-remat.jsonl)
hold five samples per row after two discarded calls.

| Scenario | Group | Checkpoint steps | Gradient scratch MB | Gradient ms | Forward ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coprime | 1 | 1 | 4,436.0 | 233.90 | 73.62 |
| Coprime | 4 | 4 | 1,267.2 | 320.80 | 74.97 |
| Coprime | 10 | 10 | 694.3 | 305.19 | 74.53 |
| Coprime | 18 | 18 | 600.2 | 300.10 | 74.58 |
| Coprime | 24 | 24 | 613.4 | 298.91 | 74.53 |
| Coprime | 40 | 40 | 736.1 | 296.91 | 74.53 |
| Coprime | 72 | 72 | 1,077.3 | 296.00 | 74.42 |
| Nested | 1 | 12 | 567.9 | 302.09 | 62.72 |
| Nested | 2 | 24 | 412.7 | 364.99 | 62.89 |
| Nested | 5 | 60 | 341.5 | 363.27 | 62.80 |

Gradients changed by at most 4.0e-9 between groups. An 18-step coprime
group needed 86% less scratch than no grouping and 61% less than two
separate solves. It took 28% longer than no grouping and less than half
the time of separate solves. Grouping a twelve-step base reduced scratch
by up to 40% and added about 20% to gradient time. Forward medians
changed by at most 1.9%. The default stays at one group, matching the
speed-first behavior of the public solver at `record_every=1`.

The [first sweep](checkpoint-groups.jsonl) predates rematerialization
inside groups and inner steps. Every group above one then took about
440 ms for coprime schedules, and the ten-step group needed 960 MB.

## Ordinary gradients and the recording interval

The [recording sweep](record_gradients.py) differentiates ordinary
`model.solve` with respect to the onset scale at 8,192 policies for each
`record_every`. The [baseline](record-gradients.jsonl) stored per-step
residuals inside each recorded block. The reference scan now
rematerializes each step inside a block of more than one step
([results](record-gradients-remat.jsonl)). Forward execution is
unchanged. Gradients agreed with the baseline to 2.3e-10 on CPU.

| `record_every` | Baseline gradient ms | Current gradient ms | Baseline scratch MB | Current scratch MB | Forward ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 233.67 | 233.68 | 4,376.9 | 4,376.9 | 73.51 |
| 2 | 500.76 | 351.02 | 2,309.8 | 2,254.1 | 68.98 |
| 3 | 478.45 | 330.96 | 1,626.0 | 1,542.5 | 66.64 |
| 6 | 455.96 | 311.72 | 1,021.7 | 854.9 | 63.95 |
| 12 | 445.16 | 301.74 | 898.4 | 564.9 | 62.75 |
| 30 | 439.02 | 294.79 | 1,396.8 | 563.0 | 61.84 |
| 60 | 438.04 | 293.20 | 2,516.9 | 849.5 | 61.63 |

At twelve steps the gradient took 32% less time and 37% less scratch.
On CPU at 1,025 policies the twelve-step gradient fell from 1,023.8 to
747.8 ms and from 116.9 to 73.7 MB. The [fitting benchmark](fitting-remat.jsonl)
uses an eight-step interval. Three parameter updates at 1,025 policies took
29.30 ms (29.25–29.35) against 41.23 ms (41.01–41.51) in a
[same-session baseline](fitting-before-remat.jsonl), and JAX scratch fell
from 22.3 to 4.9 MB. The forward-mode directional derivative was
unchanged at 3.26 ms. A one-step interval remains the fastest gradient
but needs the most scratch.

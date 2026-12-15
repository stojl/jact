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
  disables marginal storage even for absorbing states. Neither engine
  returns density histories to compute this output.
* Several named occupancy requests can share one solve. Each has its own
  minimum duration and an interval `every` that divides the step count,
  defaulting to `record_every`. The result is a mapping of names to
  snapshot arrays, each starting at time zero. A single unnamed request
  with its own interval keeps the array result. The base snapshot
  interval is the greatest common divisor of the requested intervals.
  Streams without their own interval keep `record_every`, even below the
  base. JAX reduces every request at each base boundary and keeps every
  `stride`-th row, so no output buffer enters the scan carry. Pallas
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
run. Its syntax tree is unchanged, but the recorded hash refers to the
unwrapped file. The [raw results](schedules.jsonl) include environment,
scratch estimates and ten interleaved samples. Times are warm medians in
milliseconds and scratch is the compiled temporary size in MB.

| Policies | Scenario | Legacy | Fused JAX | Fused Pallas | Legacy gradient | Fused gradient | Legacy gradient scratch | Fused gradient scratch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | Nested | 20.93 | 8.74 | 1.42 | 180.23 | 81.35 | 547.7 | 132.0 |
| 1,025 | Coprime | 16.18 | 9.10 | 1.25 | 161.43 | 35.71 | 203.5 | 555.0 |
| 8,192 | Nested | 185.21 | 64.08 | 9.50 | 1,114.86 | 501.77 | 4,377.1 | 1,054.7 |
| 8,192 | Coprime | 130.08 | 73.99 | 8.66 | 932.16 | 234.36 | 1,625.9 | 4,436.0 |

All leaves agreed with the legacy solves to 3.3e-7 and all gradients to
3.4e-8. Pallas emitted four Triton calls per projection. Sample ranges did
not overlap between legacy and fused executables. Fusing reduced forward
scratch for nested schedules, from 38.9 to 26.7 MB at 8,192 policies.
The coprime JAX forward used 47.6 MB against 40.2 MB because it reduces
at every step before striding. Output requirements give 16.4 MB for the
coprime occupancy, compared with 71.0 MB for the dense base history.

Reverse mode depends on the base interval. A one-step base makes the
checkpointed scan save the carry at every step. At 8,192 policies the
fused coprime gradient needed 2.7 times the scratch of two separate solves
while running four times faster. The nested gradient avoided the separate
monthly exposure solve and needed a quarter of the legacy scratch.

### Checkpoint groups

The private `checkpoint_every` option of `prepare_queries` checkpoints
groups of base blocks in the reference scan. It must be a multiple of the
snapshot base and divide the step count. The default checkpoints every
base block. The [sweep](checkpoint_groups.py) differentiates the same
disabled occupancy loss at 8,192 policies. The [raw results](checkpoint-groups.jsonl)
hold five samples per row after two discarded calls. The solver was
refactored after the run to name the reshape function, without changing
its behavior, so its recorded source hash differs.

| Scenario | Group | Checkpoint steps | Gradient scratch MB | Gradient ms | Forward ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coprime | 1 | 1 | 4,436.0 | 233.30 | 73.40 |
| Coprime | 4 | 4 | 1,366.6 | 459.57 | 74.60 |
| Coprime | 10 | 10 | 960.4 | 443.55 | 74.38 |
| Coprime | 18 | 18 | 1,088.6 | 439.34 | 74.28 |
| Coprime | 24 | 24 | 1,268.5 | 437.70 | 74.26 |
| Coprime | 72 | 72 | 3,066.2 | 436.76 | 74.32 |
| Nested | 1 | 12 | 901.3 | 446.08 | 62.68 |
| Nested | 2 | 24 | 1,688.2 | 690.01 | 62.90 |
| Nested | 5 | 60 | 3,012.1 | 687.78 | 62.79 |

The 40-step coprime group took 436.85 ms with 1,835.8 MB. Gradients
changed by at most 4.0e-9 between groups. With a one-step base, a ten-step
group reduced gradient scratch by 78% to 960 MB, below the 1,626 MB for
separate solves, but nearly doubled gradient time. Every group above one
cost about the same time, so the penalty comes from storing per-step
residuals inside a group rather than from the group length. A twelve-step
base already holds twelve steps per checkpoint. Grouping it further
increased both scratch and time. Forward medians changed by at most 1.6%.
The default stays at one group. Use a group near the square root of the
step count only when gradient memory is the binding constraint and the
base is small.

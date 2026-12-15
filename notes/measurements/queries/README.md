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

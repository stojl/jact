# Shared disability calculations on one RTX A4000

## Comparison

The [control](../disability/README.md) keeps the original recovery model.
The second valuation uses the same initial distribution, 360 monthly steps,
annual occupancy including time zero and terminal income discounted at 3%.
Its policy score feeds onset, recovery and income. An interpolation at
attained age feeds onset, recovery and disabled mortality. Interpolated
duration feeds recovery and disabled mortality. Income starts at a quarter
year. The final links, waiting period and contributions stay in the loop.

Before changing the compiler, the [comparison source](control.py)
and [compiler hashes](control.sha256) produced [these results](control.jsonl)
for 8,192 float32 policies. Ordinary JAX took 124.92 ms, manually prepared
JAX 104.76 ms and manually prepared Pallas 16.78 ms. The original interface
required four operands even for onset. That control passed the prepared
risk score to the payment as a policy input. The new manual binding passes
only the factors used by each callback.

## Compiler contract

The [private scalar compiler](../../../src/jact/_pointwise.py) takes named
callbacks of time, duration, a feature vector and a runtime parameter tree.
A tuple of names binds a grouped prediction in output order. Each head
returns a scalar. The current prepared path handles midpoint rates and
lumps. Ordinary array callbacks, event timing and custom JAX reducers
retain their existing interfaces. Public dispatch is unchanged.

One trace interns pure equations using the primitive, typed literal bits,
input variables and static parameters. A different input slot remains
distinct even when two runtime arrays happen to be equal. Nested calls
are opaque. Effects and nonscalar heads fail with a reason. The same
expression analysis tracks dependencies and consumers for JAX vectorization
and Pallas validation, where unsupported residual operations identify their
consumers. A rejection leaves the ordinary JAX implementation available.

The placement rule considers scalar floating point outputs of nested calls
and dot products, and policy predictors of depth at least five. It prefers
the more widely shared predictor before consumer-specific arithmetic.
This is a heuristic calibrated on these workloads. The compiler extracts
unchanged slices of the traced program. It keeps final outputs and joint
policy, time and duration operations in the loop. It never materializes
a policy by time by duration array.

The following counts apply to **both** full-history valuations at 8,192
policies. [Tests](../../../tests/test_pointwise_compiler.py) count traced
batched tanh and interpolation operations independently of the diagnostics.
Counts describe logical evaluations before backend fusion.

| Prepared value | Samples | Float32 bytes | Consumers on second model |
| --- | ---: | ---: | --- |
| Policy score | 8,192 | 32,768 | Onset, recovery, income |
| Attained age interpolation | 2,949,120 | 11,796,480 | Onset, recovery, disabled mortality |
| Duration cells | 360 | 1,440 | Recovery, disabled mortality |
| Initial disabled duration plus elapsed midpoint | 2,949,120 | 11,796,480 | Recovery, disabled mortality |

Each source has its own exact durations. The grid is shared across
sources for a common clock and limit. With limits of 1 year for hazards,
0.25 years for payments and 2.5 years for probability, the hazard grid
uses 12 midpoints and one cutoff. Its 52 bytes bring logical preparation
to 23,625,780 bytes. Pallas expands that vector to the retained cell layout
for indexing. Logical bytes exclude solver storage and scratch buffers.
The tests also cover zero limits, a probability tail before the intensity
cutoff, repeated knots, two exact sources, arrival and chained payments,
a fitted projection with grouped outputs and independent parameter slots.

### Recompilation

Construct the binding inside the enclosing JIT. Reuse its compiled
executable for the same input PyTrees, shapes, dtypes, weak types and
placement. Feature, initial duration, knot, rate and fitted coefficient
values are dynamic. Every call recomputes prepared values. No numerical
cache survives the solve. Changing a static callback or captured constant
requires rebuilding the binding and retracing. Treat topology, initial
state set, output selection, time grid, limits, block size, engine and
precision as structural. Changing batch size, intrinsic feature width or
table length also requires a new executable.

### Measurement protocol

Each row runs in its own process with JAX 0.7.2 and CUDA 12. The runner
checks every package pin. It forces Pallas for GPU kernel comparisons.
Compilation includes tracing and lowering. Cold is the first synchronized
call. Allocator peak and live bytes are sampled immediately afterward,
before creating the reference. Warm times include preparation and dispatch
on resident inputs. Each row checks every annual probability and terminal
total against ordinary JAX before ten timed calls. It then changes rates
and introduces a repeated knot on the same executable and checks the new
outputs. Standalone preparation timings are already included in end-to-end
times. Temporary bytes come from the compiled executable memory analysis.

## Results

The [first run](first/results.jsonl) and [repeat](results.jsonl) each have
a separate [initial](first/environment.json) and [final](environment.json)
source manifest. Between runs I added grouped prediction binding, shared
consumer analysis for validation, sampling guards, an automatic block
threshold, more detailed diagnostics and a comparison holding callback
cutoffs fixed. The benchmark explicitly sets placement in both runs.
These measurements used one machine. CPU tests also ran during parts of
both sweeps. Every GPU benchmark ran serially.

### Peak storage and throughput

Both runs reduced the first valuation's allocator peak from **132.19 to
68.19 MiB** on both engines. In the 8,192-policy float32 case, the allocator
reported 4.19 MiB in use after the cold call. This excludes the prepared
arrays that die inside the call. The standalone preparation executable
returned 22.53 MiB of arrays and needed 101.25 MiB of temporary storage
for whole-array interpolation. Mapping blocks of 1,024 policies reduced
that scratch estimate to 9.85 MiB. The blocks bound interpolation work
space. The resulting two policy by midpoint arrays still span the portfolio.

On the first valuation automatic Pallas throughput moved from 551,147
to 537,290 policies/s in run one (−2.51%) and from 535,262 to 538,032
in run two (+0.52%). Automatic JAX lost 0.17% and 0.18%. These changes
include dispatch variation. The private compiler defaults to blocks at
8,192 × 360 policy-time samples or more. A zero block size forces full
arrays. Ordinary JAX remains useful under a tight memory budget. It used
36.19 MiB on the original model and 12.19 MiB on the compressed model.

### Warm medians

Each cell shows first run / repeat in milliseconds for 8,192 float32
policies. Prepared rows use full arrays unless marked as blocks.

| Method | Original | Shared | Shared with limits |
| --- | ---: | ---: | ---: |
| Ordinary JAX | 97.04 / 97.43 | 125.37 / 125.42 | 67.22 / 69.76 |
| Pointwise JAX | 98.83 / 98.95 | 127.23 / 127.16 | 64.39 / 66.10 |
| Manual JAX | 76.98 / 77.20 | 104.80 / 104.79 | 46.04 / 45.24 |
| Automatic JAX | 76.99 / 77.17 | 104.83 / 104.91 | 42.70 / 44.68 |
| Manual Pallas | 15.08 / 14.98 | 16.35 / 16.37 | 10.73 / 10.77 |
| Automatic Pallas | 14.86 / 15.30 | 16.28 / 16.40 | 10.84 / 10.72 |
| Manual JAX blocks | 77.02 / 77.56 | 103.93 / 104.01 | 44.76 / 47.50 |
| Automatic JAX blocks | 77.11 / 77.31 | 104.11 / 104.25 | 48.04 / 44.64 |
| Manual Pallas blocks | 15.30 / 15.26 | 16.72 / 16.52 | 11.00 / 10.91 |
| Automatic Pallas blocks | 15.25 / 15.23 | 16.41 / 16.42 | 11.18 / 11.07 |

On the shared full model, automatic and manual whole-array preparation
differed by under 0.5% on each engine in both runs. Pallas with blocks
processed about 499,000 policies/s. On the limited model, blocks cost
3.1% of automatic Pallas throughput in both runs. The compressed JAX
results were more variable. Automatic blocks were 7.3% slower than manual
blocks in the first run and 6.0% faster in the repeat. Standalone timing
is especially noisy for small batches. See the raw samples before drawing
conclusions about small differences.

### Limits and numerical agreement

The limited model deliberately stresses jumps at the payment and hazard
cutoffs. For 8,192 policies, applying all three limits changed annual
occupancy by up to 0.08813 and present value by up to 9,853.76 relative
to unrestricted history. This is a material modelling change. The repeat
also compares with full probability history at the same two callback
cutoffs. The 2.5-year tail then changed occupancy by at most 1.20e-7 and
present value by 0.01368. At this tail, both functions have already
reached their cutoffs. The small residual is consistent with differences
in reduction order. A shorter tail can change the valuation itself.

Across all 132 rows at **identical limits**, the largest absolute errors
against ordinary JAX, including changes to fixed-shape tables, were
1.79e-7 for occupancy and 0.01172 for present value in float32. Float64
errors were at most 2.23e-16 and 1.46e-11 respectively. All executables
changed present value after updating the tables. The automated checks
also compare planned samples and bytes to standalone preparation outputs.

### Uneven batches

Warm medians for 1,025 policies with whole-array preparation are in
milliseconds, first run / repeat.

| Valuation | Precision | Ordinary JAX | Automatic JAX | Manual Pallas | Automatic Pallas |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | f32 | 44.72 / 42.60 | 14.12 / 14.01 | 2.41 / 2.33 | 2.34 / 2.33 |
| Shared | f32 | 47.05 / 38.57 | 15.69 / 15.64 | 2.47 / 2.46 | 2.65 / 2.51 |
| Limited | f32 | 54.43 / 62.01 | 34.98 / 37.41 | 1.68 / 1.67 | 1.87 / 1.68 |
| Original | f64 | 130.26 / 130.02 | 102.85 / 103.37 | 94.34 / 94.71 | 94.34 / 94.77 |
| Shared | f64 | 153.75 / 153.69 | 126.04 / 126.73 | 114.07 / 115.11 | 114.12 / 115.09 |
| Limited | f64 | 89.67 / 84.77 | 57.00 / 60.28 | 61.07 / 60.96 | 61.09 / 61.60 |

Preparation beat in-loop JAX at every measured warm median. The savings
are specific to these interpolations. The cost of the first compilation,
memory budget and batch size matter for a one-off solve. On limited float64
inputs automatic JAX beat automatic Pallas in both runs. Reducing the
number of cells also reduces the work available to parallelize, and these
results give no reason to switch the default engine.

### Regression profiles

The [historical comparison](../../reflections/gpu_stabilization.md) used
JAX 0.7.2 on this GPU. Each profile again emitted four Triton calls.
The largest differences from JAX were 5.97e-8 for occupancy and 1.44e-6
for present value. See the [first](first/profiles.jsonl) and
[repeat](profiles.jsonl) raw timings. All columns are warm medians in ms.

| Profile | Historical JAX | Current JAX | Historical Pallas | Current Pallas |
| --- | ---: | ---: | ---: | ---: |
| Disability probability | 143.22 / 143.32 | 143.37 / 143.38 | 16.84 / 16.93 | 16.32 / 15.88 |
| Disability combined | 123.73 / 123.73 | 123.99 / 123.92 | 20.47 / 20.40 | 19.67 / 19.65 |
| Disability terminal | 121.20 / 121.19 | 121.28 / 121.42 | 19.23 / 19.35 | 19.20 / 19.25 |
| Asymmetric probability | 148.60 / 148.75 | 148.08 / 148.24 | 24.29 / 24.35 | 24.03 / 24.06 |
| Asymmetric combined | 127.44 / 127.31 | 126.52 / 126.70 | 30.60 / 30.64 | 29.78 / 30.18 |
| Asymmetric terminal | 123.41 / 123.52 | 123.23 / 123.30 | 29.60 / 29.79 | 29.14 / 29.56 |

Disability JAX medians increased by less than 0.3%. No Pallas profile
exceeded its historical pair's higher median. Individual samples varied
more. Disability probability spanned 15.34–21.34 ms in the first Pallas
run, so two runs give weak evidence for small speedups.

### Investigating timing differences

The small shared float32 Pallas case showed a 7.3% automatic overhead in
the first sweep and 2.1% in the repeat. I [interleaved](paired.py) manual
and automatic executables in one process with identical resident inputs.
Each pair reversed order on every iteration for 32 samples per executable.
I timed preparation separately the same way. All seven [paired results](paired.jsonl)
had equal executable scratch estimates, preparation scratch estimates and
Triton call counts within each pair. The larger differences did not persist.
This comparison controls for order and process effects without identifying
a single cause of the variation.

| Shared model | Batch | Engine | Manual ms | Automatic ms |
| --- | ---: | --- | ---: | ---: |
| Full | 1,025 | Pallas | 2.500 | 2.482 |
| Limited | 1,025 | Pallas | 1.687 | 1.690 |
| Limited | 1,025 | JAX | 35.554 | 35.856 |
| Limited, blocks | 8,192 | Pallas | 10.699 | 10.736 |
| Limited | 8,192 | JAX | 38.538 | 38.348 |
| Limited, blocks | 8,192 | JAX | 40.553 | 40.503 |
| Limited, float64 | 1,025 | JAX | 55.489 | 55.537 |

### Reproduction

Use Python 3.12 and the [pinned packages](../../../.github/cuda/0.7.2.txt).
From the repository root, use a fresh output directory for each run.

```bash
export PYTHONPATH=src JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
bash tools/benchmark_disability.sh /tmp/disability-1
bash tools/benchmark_disability.sh /tmp/disability-2
for precision in 0 1; do
    PYTHONPATH=benchmarks:src JAX_ENABLE_X64=$precision python notes/measurements/shared/paired.py
done >/tmp/paired.jsonl
JAX_PLATFORMS=cpu python -m pytest -q
python -m pytest -q --require-cuda tests/test_pointwise_compiler.py tests/test_pallas_preparation.py tests/test_pallas_valuation.py tests/test_execution_plan.py
python -m pytest -q --require-cuda tests/test_pallas.py -k 'native_reducers or mixed_cashflow_views or compiled_fitted_parameters or independent_limits or nested_failure or stages_and_waiting or large_hazards_chained or point_cutoff_reuses'
JAX_PLATFORMS=cpu python notes/measurements/output_planning/*/schemas.py > /tmp/schemas.jsonl
wc -l /tmp/schemas.jsonl
sha256sum /tmp/schemas.jsonl
```

The [CPU suite](cpu.log) passed 527 tests with 143 skips.
The [CUDA valuation and planning suite](cuda.log) passed 92 tests.
The [additional manual gradient comparison](manual-gradient.log) passed
on CPU. The output schema comparison matched all 864 records by
[historical SHA-256](../output_planning/c3ca008-20261213T215200Z/schemas.txt).

# Preparing a recurrent disability valuation

On one RTX A4000, automatic preparation with forced Pallas took **15.19 ms**
for 8,192 policies, within 0.4% of hand preparation with the same solver.
Ordinary JAX took 97.74 ms. Preparation also helped JAX alone, reducing
the median to 77.54 ms. The tradeoff is higher memory use and, on Pallas,
a longer compilation. These results cover one model and one GPU.

## What ran

The [model](../../../benchmarks/benchmark_disability.py) starts each policy
80% active and 20% disabled. Disability can recur. Recovery uses a log link
with a nonlinear policy score, interpolated attained age and interpolated
time since disability. The initial disability durations range from 0.01 to
4 years. Income of 12,000 per year starts at a quarter year of disability.
The solver discounts each contribution at 3% continuously. All modes
use 360 monthly midpoint steps, annual state occupancy including time zero
and one discounted terminal total per policy.

The private [pointwise binding](../../../src/jact/_pointwise.py) takes
scalar time and duration, one policy feature vector and shared runtime
tables. Its JAX reference maps policies over the same grid, then pairs
policies with their own exact durations. The automatic path traces this
function and tracks dependencies through Jaxpr instructions. It recognizes
one policy branch, one policy and time branch, and one duration branch.
It leaves the final additions and exponential in the solver. Nested calls
such as interpolation are indivisible. General array callbacks retain their
existing path.

Both preparations produce these float32 arrays in the order reported by
`sample_counts`. Counts describe logical samples before compiler fusion.

| Domain | Samples | Bytes |
| --- | ---: | ---: |
| Risk per policy | 8,192 | 32,768 |
| Attained age per policy and midpoint | 2,949,120 | 11,796,480 |
| Shared duration midpoints | 360 | 1,440 |
| Initial disability duration plus elapsed midpoint per policy | 2,949,120 | 11,796,480 |
| Total | 5,906,792 | 23,627,168 |

The [persistent kernel](../../../src/jact/_pallas.py) indexes these arrays
by policy, step and cohort age. Exact points have their own operands.
No prepared array has all three axes. The experiment assumes an uncompressed
midpoint grid and one source per prepared rate. The automatic split is
private and rejects unsupported dependency patterns. Dispatch is unchanged.

## Measurements

Times are milliseconds for float32 and 8,192 policies. Each row ran in a
fresh process. Compile includes tracing and lowering. Cold is the first
synchronized call after compilation. Warm is the median of ten synchronized
calls on resident inputs, including preparation and dispatch. Prep separately
times the preparation alone and is already included in warm. Peak is the
device allocator high water mark after the cold call, before constructing
the comparison result. Interpolation temporaries contribute to peak memory.

| Method | Compile | Cold | Prep | Warm | Policies/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary JAX | 1160 | 106.64 | — | 97.74 | 83,817 | 36.19 |
| Pointwise JAX | 1173 | 108.79 | — | 99.36 | 82,445 | 36.19 |
| Manual JAX | 1271 | 85.21 | 2.64 | 77.23 | 106,076 | 132.19 |
| Automatic JAX | 1183 | 83.80 | 2.65 | 77.54 | 105,650 | 132.19 |
| Manual Pallas | 2241 | 19.72 | 2.62 | 15.14 | 541,189 | 132.19 |
| Automatic Pallas | 2296 | 20.24 | 2.64 | 15.19 | 539,195 | 132.19 |

All JAX variants agreed exactly at this size. Maximum absolute differences
for both Pallas variants were 1.20e-7 in occupancy and 0.01172 in present
value, rounded up. Each comparison checks all policies and records before
warm timing. Each executable also ran again with changed age rates and a
repeated duration knot at 0.25, creating a jump. Values changed and matched
a fresh ordinary evaluation. [Tests](../../../tests/test_pallas_preparation.py)
compare JAX gradients of the summed present value with respect to features,
initial durations and all table arrays, and check a duration rate change
on a single compiled Pallas executable.

## Reproduction

Use Python 3.12 with the [CUDA pins](../../../.github/cuda/0.7.2.txt).
The [environment](environment.json) records the base revision, source hashes,
driver and initial precision setting. [Packages](packages.txt) lists the
verified versions. The runner switches precision for the last six rows.
See [raw timings and errors](results.jsonl) and [regression profiles](profiles.jsonl).

```bash
export PYTHONPATH=src JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
bash tools/benchmark_disability.sh /tmp/disability
python benchmarks/benchmark_gpu.py --batches 8192 --variants pallas > /tmp/disability/profiles.jsonl
python -m pytest -q --require-cuda tests/test_pallas_preparation.py tests/test_pallas_valuation.py tests/test_execution_plan.py
```

## Controls and interpretation

The uneven batch of 1,025 policies took 2.35 ms with manual Pallas and
2.34 ms with automatic Pallas in float32. In float64 those medians rose to
95.15 and 95.10 ms, compared with 130.70 ms for ordinary JAX. Maximum
float64 differences were below 1.12e-16 for occupancy and 1.46e-11 for
present value. The float64 advantage over ordinary JAX was much smaller
than in float32. The separate automatic JAX preparation samples for
float64 were noisy, spanning 0.76 to 7.76 ms. The full automatic and
manual JAX calls were within 0.04 ms of each other at that precision.

The existing [stabilization profiles](../../reflections/gpu_stabilization.md)
provide a separate check on unchanged workloads. Each forced Pallas
profile emitted four Triton calls. The largest absolute differences from
JAX were below 6e-8 for occupancy and 1.44e-6 for present value. Warm
medians in milliseconds were within 5% of the historical Pallas means.
A single rerun cannot resolve small differences.

| Profile | Output | JAX | Pallas | Historical Pallas runs |
| --- | --- | ---: | ---: | ---: |
| Disability | Probability | 143.67 | 16.51 | 16.84 / 16.93 |
| Disability | Combined | 124.33 | 19.65 | 20.47 / 20.40 |
| Disability | Terminal | 121.58 | 19.23 | 19.23 / 19.35 |
| Asymmetric | Probability | 148.52 | 24.52 | 24.29 / 24.35 |
| Asymmetric | Combined | 126.85 | 30.42 | 30.60 / 30.64 |
| Asymmetric | Terminal | 123.50 | 29.82 | 29.60 / 29.79 |

## Output binding and query implications

The solver binds tasks after validating declarations and views. A premium-only
selection removes the retirement duration task and allows marginal storage
in the retired state. Requesting the benefit restores cohort storage.
The regression test computes the expected crossing stream independently
from the two half-step inflows and checks that premiums and occupancy agree.
The [schema comparison](../output_planning/c3ca008-20261213T215200Z/schemas.py)
reproduced the historical SHA-256 for all 864 descriptions on CPU.

For [public queries](../../design/declarative_query_design.md), the first
candidate is occupancy grouped by reachable state on the existing snapshot
schedule. Its reference is StateProbability including exact points,
compressed tail mass and time zero. Next, payment selection by component
can use the same validated sources as Raw and Group. Preserve contribution
times for weighting, reset interval sums only after emission and keep
terminal sums across records. Both candidates can reuse the current output
requirements. Independent schedules and a public syntax remain open.

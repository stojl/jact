# Callback execution, precision and scale on the RTX A4000

Explicit Pallas now evaluates a wider class of local fitted models, supports
double precision and maps independent scenarios on one GPU. Ordinary
`model.solve` is the reference. The [automatic selection
criteria](../../docs/api_spec.md#experimental-pointwise-gpu-solver) are
unchanged. See the [forward execution matrix](forward_execution.md) for
cashflows, probability outputs, cutoffs and JAX-only cases.

## What runs where

The [native tests](../../tests/test_pallas.py) compare forced execution with
JAX. The shared fixture checks dispatch, state order, tree structure,
shapes, dtypes, finiteness, values and initial totals where applicable.
The [planning tests](../../tests/test_execution_plan.py) also run on CPU.

| Roadmap | Implementation and evidence | Boundary |
|---|---|---|
| B4 | [Sampling](../../src/jact/_sampling.py), [field cache](../../src/jact/_derived.py), [JAX](../../src/jact/solver.py) and [Pallas](../../src/jact/_pallas.py). See `test_grouped_points_share_only_their_own_cutoff_context`, `test_midpoint_point_matches_derived_and_inline_duration` and `test_duration_target_vector_and_contexts`. | Midpoint and left clocks, target tasks and exact points have distinct identities. Both engines form a point midpoint as `d0 + (t + dt/2)`. Compared with adding the three terms left to right, rounding can change which side of a jump the point occupies. |
| E1 | [Initial distributions](../../src/jact/initial_distribution.py) and [binding](../../src/jact/_planning.py). See `test_per_policy_starts_in_author_order`, `test_grouped_mixture_mass_and_reduction`, `test_native_initial_order_and_zero_points` and `test_negative_and_out_of_range_indices_under_jit`. | Shorthand, prior duration, mixtures, declared zero mass and both index spaces. Invalid traced indices require the CPU validation callback. |
| E2 | [Field values](../../src/jact/_field_values.py) and logical grid and point tracing in [Pallas](../../src/jact/_pallas.py). See `test_input_trees_and_broadcast_axes`, `test_scalar_and_empty_trees_do_not_define_batch`, `test_invalid_point_and_compact_grid_broadcasts` and `test_scoped_field_and_input_paths`. | Scalar inputs and empty containers are valid. Nonempty feature leaves retain all axes after batch. A duration target sees a policy vector of samples, independent of the retained grid width. |
| E3–E4 | [Primal lowering](../../src/jact/_gpu_callbacks.py) and [adapter](../../src/jact/_gpu_compat.py). See `test_nested_fitted_activations_and_policy_matrices`, `test_feature_reductions_dynamic_windows_and_clock_branches`, `test_compiled_fitted_parameters`, `test_reject_reduced_precision_dot` and `test_nested_failure_names_payment_before_launch`. | Pure conditionals may evaluate every branch. Nested JIT constants are operands. `custom_jvp` uses the primal only. See the [operation table](forward_execution.md#callback-support-and-gaps). |
| E5 | [Grouped model](../../benchmarks/benchmark_gpu_grouped.py) and [original control](../../benchmarks/benchmark_gpu_fitted.py). See grouped timings and allocator readings below. | Only fused execution is public. Time blocks, policy blocks and lookahead are private hybrid schedules for this graph. |
| F1 | [Dtype checks](../../src/jact/experimental.py) and [precision suite](../../tests/test_gpu_precision.py). All reducers, weighted events, mixed inputs, weak promotion, tiny hazards and a high-precision dot. | Explicit float64 requires x64 and a matching grid. Mismatched grids and unsupported callback dtypes are rejected. Auto uses JAX with x64 enabled. |
| F2, partial | [Resources](../../src/jact/_gpu_resources.py), `test_forward_capacity_boundary`, `test_long_moving_cohorts` and `test_resource_rejection`. | Both sides of the old caps run. Oversized outputs and excessive scalar expansion fail before launch. Estimates and remaining work are described below. |
| F3, partial | [Policy partition](../../src/jact/_gpu_sharding.py) and [sharding suite](../../tests/test_pallas_sharding.py). | One physical GPU, plus three CPU devices running the Pallas interpreter. Multiple physical GPUs still need verification. |
| F4 | [Batching and derivative guard](../../src/jact/_gpu_compat.py), `test_mapped_forward_solves` and `test_reuse_and_forward_only`. | Forward maps use Pallas batching. Nested maps and both JIT orders run on one GPU. Differentiating a cached forced solve still raises. Transformed auto uses JAX. |

The [fitted notebook](../../docs/fitted_nn_notebook.ipynb) uses ordinary
matrix precision and a 32 by 32 hidden matrix. The added rules cover
`softplus` and small full-precision products. General `lax.scan` callbacks,
arbitrary gathers and operations such as `atan` still need JAX. Use
unsharded JAX for a function that needs other policies or duration cells,
even when the output broadcasts to the expected shape.

## Measurement protocol

The [JSONL artifacts](../measurements/callbacks/) were collected on one RTX
A4000, driver 535.183.01, Python 3.12.9 and CUDA 12. Suffixes `0438` and
`072` identify matching JAX, jaxlib, plugin and PJRT versions 0.4.38 and
0.7.2. The revision is the base checkout. Header hashes identify the exact
Python sources used in each process. The grouped, output and profile runs
use a snapshot after the sampling, callback and dtype changes, before the
resource, sharding and batching changes.

The [comparison harness](../../benchmarks/compare_solvers.py) checks every
leaf before timing. Each fresh process uses three warmups and 15 synchronized
samples, alternating variant order. The files retain resident and host
round-trip timings, median, p95, policies/s, tracing, lowering, compilation,
first call, compile break-even, compiler temporary bytes and Triton call
counts. Compiled variants have separate compilation and first execution
times. Eager auto includes compilation in the first call. Break-even uses
extra compilation time divided by the resident median saving against JAX,
rounded up. Allocator peaks in a shared process cover all variants so far.

Run [the CUDA script](../../tools/benchmark_cuda.sh) in each
[wheel environment](forward_execution.md#reproduction). It keeps the original
control and writes separate files for each peak. The retained `peaks` files
combine the rows from fresh processes with identical headers. The `outputs`
files here correspond to the script's `reducers` runs.

## Grouped fitted inference

A four-state model uses 1,025 policies, 360 monthly steps, annual
probabilities and streamed income. A network with three input features
returns two grouped exit intensities and the payment rate. Each fused
executable has four Triton calls. The table gives resident medians in
milliseconds for two independent runs.

| JAX | Hidden width | JAX solve | Fused | Time blocks | Policy blocks | Policy lookahead |
|---|---:|---:|---:|---:|---:|---:|
| 0.4.38 | 4 | 93.99 / 93.77 | 4.30 / 4.31 | 85.16 / 85.14 | 109.94 / 109.61 | 109.59 / 109.55 |
| 0.4.38 | 20 | 158.79 / 158.50 | 15.72 / 15.75 | 148.88 / 148.75 | 191.02 / 190.51 | 190.75 / 190.35 |
| 0.7.2 | 4 | 93.24 / 94.41 | 4.19 / 4.25 | 83.41 / 84.21 | 107.42 / 108.86 | 107.39 / 108.50 |
| 0.7.2 | 20 | 159.76 / 159.89 | 15.70 / 15.69 | 147.34 / 147.64 | 189.15 / 189.49 | 189.07 / 189.54 |

Fused compilation took 2.21–2.35 seconds at width 4 and 5.67–5.90 seconds
at width 20. The measured savings paid for extra compilation after 19–20
or 36–38 calls respectively. A faster warm solve alone does not establish
automatic eligibility for other networks or one-off calls.

Peak bytes in use reported by the device allocator in fresh processes,
converted to MiB, include inputs and results.

| JAX | Width | JAX solve | Fused | Time | Policy | Lookahead |
|---|---:|---:|---:|---:|---:|---:|
| 0.4.38 | 4 | 17.81 | 2.50 | 138.24 | 35.63 | 35.63 |
| 0.4.38 | 20 | 58.98 | 2.50 | 678.76 | 170.63 | 170.63 |
| 0.7.2 | 4 | 51.54 | 2.50 | 221.82 | 82.42 | 82.42 |
| 0.7.2 | 20 | 96.71 | 2.50 | 762.34 | 217.42 | 217.42 |

A 12-step table uses 53,136,000 bytes, with 1.59 GB of logical writes
and 2.27 GB of reads per projection. Blocking into 256 policies reduces
one table to 13,271,040 bytes. Padding to 1,280 policies raises writes to
1.99 GB and reads to 2.84 GB. These are indexing counts before compiler
reuse and caching. Lookahead lets the next table depend only on inputs
while the current step consumes the previous table. Actual GPU overlap
was not measured. The timings show no consistent benefit.

## Output and precision checks

The [output comparison](../../benchmarks/benchmark_gpu_outputs.py) uses 65
policies, 65 steps, a record every five steps, streamed and terminal
cashflows and initial mass from zero to 1.5. Every built-in reducer and
disabled probability ran on forced Pallas. The largest observed absolute
leaf differences from JAX were 1.20e-7 or less in float32 and 5.56e-17 or
less in float64. Full and Tail use compression. The custom integer,
boolean and nested array reducer and the gradient control ran on whole-solve
JAX through auto. They establish fallback behavior only.

## Resources and placement

The planner counts bytes for each output, the largest checkpoint between
stages and the largest per-policy carry. It estimates live cell values
using last consumers, including nested programs. The trace budget of 4,096
scalar operations is a conservative implementation choice. The compiler
can fuse or rematerialize these values. The reported register pressure and
excess bytes above 255 words per thread are estimates. They need calibration
against actual register and spill measurements. Duration tiling and an
adaptive policy chunk planner remain open.

The 4,096-step cycle uses an 8,192-slot final stage with full history.
An explicit probability limit of 0.01 reduces that to 64 slots. Each
case is checked against JAX with the same requested grid. The planner
never injects a cutoff. The compact tests also exercise nine reachable
states and 65 features.

Explicit policy sharding pads features and durations by repeating a valid
row and zeroes padded initial mass. The interpreter used reversed device
order with one and five policies on three devices. Both versions matched
the original ordering for compressed Full, streams and terminal values.
An explicit count and sequence ran on the A4000. Before claiming multi-GPU
coverage, rerun `tests/test_pallas_sharding.py` with multiple local CUDA
devices. Sharded transformations remain open.

## Validation handoff

The 8,192-policy, 360-step runs on 0.7.2 completed twice. Median resident
times in ms for forced Pallas were 16.86 / 17.04 for disability probability,
20.44 / 20.74 for disability combined, 24.28 / 24.33 for asymmetric
probability and 30.74 / 30.63 for asymmetric combined. The prototype was
faster in each case. The first 0.4.38 run completed. The
[partial repeat](../measurements/callbacks/profiles-0438-2-partial.jsonl)
covers disability and asymmetric probability. Asymmetric combined and
terminal were stopped to conserve credits.

The Python 3.12 CPU suite passed 489 tests with 120 skips. Pyright, Ruff,
wheel and sdist checks and installed typing on Python 3.10 and 3.12 passed.
Both CUDA stacks passed 219 forward tests before the precision and scale
changes, followed by separate precision tests and targeted scale, placement
and map runs. The final installed-wheel CUDA suites and full Python 3.10 CPU
rerun were stopped or deferred. Run the [CUDA workflow](../../.github/workflows/cuda.yml)
before treating this as a release candidate.

The [scale controls](../../benchmarks/benchmark_gpu_scale.py) and
[hybrid fitting experiment](../../benchmarks/benchmark_gpu_fitting.py)
still need GPU measurements. The latter uses a private JVP with a
checkpointed JAX reference for tangents and pullbacks. No public Pallas
derivative has been enabled. Keep F2, F3 and F5–F7 open.

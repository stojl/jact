# CPU policy blocks on the JAX solver

18 December 2026 · First M5 comparison on a Xen guest with eight vCPUs
(Intel Xeon Gold 5315Y). JAX and jaxlib 0.7.2, one logical CPU device,
default XLA thread settings, CPUs 0–7 available. No production changes.

## Findings

At 8,192 float32 policies, width 2,048 reduced warm time by 9.1% for
disability and 9.8% for trees. The ranges did not overlap the respective
full runs. The same choice more than doubled care time and slowed the
marginal control by 3.8%. Smaller blocks lost on all four models.
At 1,025 policies the full solve won every comparison in both precisions.

| 8,192 policies | Full ms | Block 2,048 ms | Full scratch MiB | Block scratch MiB |
| --- | ---: | ---: | ---: | ---: |
| Disability | 4,386.52 | 3,985.26 | 116.19 | 31.89 |
| Trees | 4,592.68 | 4,142.97 | 105.16 | 27.16 |
| Care | 202.83 | 462.24 | 19.34 | 6.43 |
| Marginal | 19.66 | 20.41 | 2.13 | 2.02 |

Keep the full solve as the default. Lower scratch alone did not predict
speed. The next comparison should vary available cores and preparation
independently to separate the effects of parallelism and working set.
This experiment does not settle the native CPU question.

All 28 blocked comparisons passed. The largest float32 difference was
0.0001221 in terminal tree income. The largest float64 difference was
2.3e-13. A separate [check](validate.py) ran seven disability policies
in blocks of three and updated a shared interpolation table on the same
executable. The scaled PV changed from 19.42 to 17.84. Occupancy and
payments matched exactly before and after the update. Across features,
initial durations and all four table arrays, the largest absolute gradient
differences were 1.01e-5 in float32 and 1.87e-14 in float64
([raw checks](validation.jsonl)).

## Method

The [benchmark](../../../benchmarks/benchmark_cpu_blocks.py) compiles one
call for the entire portfolio. The baseline solves all policies together.
Each alternative uses a sequential `jax.lax.map` over blocks inside that
call. XLA can still parallelize work within a block. Each block runs the
whole time loop, including any preparation. Shared operands stay whole.
The final block repeats the last policy and drops extra rows before
returning results. At 1,025 policies this means 1,152 rows at width 128
and 1,536 at width 512. The 8,192-policy comparison has no padding.

- **Marginal** uses two states, age-dependent mortality, no duration grid
  history and annual occupancy over 30 years.
- **Care** uses the [nine-state shared model](../../../benchmarks/benchmark_query_scale.py)
  with a 1.5-year limit, five years of occupancy, exposure and counts,
  and a terminal care payment.
- **Trees** uses all eight fitted trees in the [XGBoost fixture](../../../tests/tree_workload.py)
  once, with features drawn over the training range, prepared recovery
  and income, occupancy, exposure, counts and a terminal total.
- **Disability** uses [shared predictors](../../../benchmarks/benchmark_disability.py)
  with automatic JAX preparation, interpolated tables, occupancy and
  discounted income. Both recurrent three-state models use 360 monthly
  steps, annual records and initial disabled durations.

The guest reports 1.25 MiB L2 and 12 MiB L3 per virtual CPU. A single
360-cell float32 array occupies 0.18, 0.70 or 2.81 MiB at widths 128,
512 or 2,048, and 11.25 MiB at full width 8,192. Several arrays can be
live together. XLA scratch includes temporary buffers for joining outputs.
It is an executable estimate. The CPU allocator supplied no peak and the
guest exposes no CPU performance monitoring unit. These timings cannot
establish cache misses, bandwidth or physical cache sharing.

The [comparison harness](../../../benchmarks/compare_solvers.py) checks
tree structure, shapes, dtypes, finiteness and every output against the
unblocked solve before warm timing (rtol 3e-5, atol 1e-6). It synchronizes
each call, alternates variant order, discards three rounds and records
five. Speedup divides the full median by the variant median. Compile
includes tracing and lowering. Max error is the largest absolute difference
across output leaves, whose units differ. Inputs are resident throughout.

## Reproduction

Run from the repository root in the roadmap environment. Use fresh files.

```bash
export JAX_PLATFORMS=cpu PYTHONPATH=src:benchmarks:.
out=notes/measurements/cpu_blocks
JAX_ENABLE_X64=0 python benchmarks/benchmark_cpu_blocks.py > /tmp/blocks32.jsonl
JAX_ENABLE_X64=1 python benchmarks/benchmark_cpu_blocks.py --batches 1025 > /tmp/blocks64.jsonl
python "$out/report.py" /tmp/blocks32.jsonl /tmp/blocks64.jsonl
for precision in 0 1; do
    JAX_ENABLE_X64=$precision python "$out/validate.py"
done
```

Raw [float32](f32.jsonl) and [float64](f64.jsonl) files include environment,
revision, source hashes and samples. [Full timing tables](results.md)
come from the report script.

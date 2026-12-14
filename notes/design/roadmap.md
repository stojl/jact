# Jact development roadmap

**14 December 2026 · Single-GPU baseline `c3ca008` · Output planning `4fe41de`**

**Items 1 and 2 — [experiment results](../measurements/shared/README.md).**
The private compiler shares calculations across three transitions and an
income payment. Preparing 1,024 policies at a time reduced peak memory on
the first valuation from 132.19 to 68.19 MiB. Public dispatch is unchanged.

## What the first valuation established

The [recurrent disability benchmark](../measurements/disability/README.md)
ran 8,192 float32 policies over 360 monthly steps on one RTX A4000. Warm
medians include preparation and dispatch.

| Execution | Warm time | Peak device memory |
| --- | ---: | ---: |
| Ordinary JAX | 97.74 ms | 36.19 MiB |
| Manually prepared JAX | 77.23 ms | 132.19 MiB |
| Automatically prepared JAX | 77.54 ms | 132.19 MiB |
| Manually prepared Pallas | 15.14 ms | 132.19 MiB |
| Automatically prepared Pallas | 15.19 ms | 132.19 MiB |

Automatic Pallas came within 0.4% of manual Pallas on this model. The
original private implementation recognized a specific combination of
policy, attained-age and duration calculations on an uncompressed grid.
The prepared arrays occupied about 22.5 MiB. The [current compiler](../../src/jact/_pointwise.py)
also supports shared expressions and compressed midpoint grids.

[Output planning](../../src/jact/_planning.py) now connects existing
outputs to payment tasks, sampling, exact points, storage and accumulator
lifetimes. All 864 [output schemas](../measurements/output_planning/c3ca008-20261213T215200Z/)
matched the baseline. The [premium-only test](../../tests/test_pallas_preparation.py)
also verifies that selecting a retirement benefit restores its duration
grid and pays at the correct crossing. Keep these as regression checks.

## 1. Generalize preparation on a second valuation

1. **Build the comparison first.** Extend the [existing model](../../benchmarks/benchmark_disability.py)
   with a policy risk predictor shared by disability onset and recovery,
   attained-age interpolations used by several transitions, and duration
   effects on recovery and disabled mortality. Include a shared calculation
   used by a payment. Keep the original monthly discretization, annual
   occupancy and discounted terminal total. Establish ordinary JAX and
   hand-prepared JAX and Pallas results before changing the compiler.
2. **Share calculations across callbacks.** Trace the pointwise model
   together. Identify common pure expressions by their inputs, runtime
   parameters and [sampling context](../../src/jact/_sampling.py). Verify
   reuse with evaluation counts. Distinguish shared duration cells from
   each source's initial duration plus elapsed time. Keep the final hazard
   calculation in the loop.
3. **Support compression.** Add a compressed tail and independent intensity,
   payment and probability limits. Test jumps at cutoffs and different
   initial durations. Compare engines at identical limits, then measure
   compression error separately against full history.
4. **Reduce peak memory.** Measure live arrays and interpolation temporaries.
   Compare computing in the loop, preparing entire arrays and preparing
   blocks of policies. Use measured reuse, execution time and memory to
   choose placement. Avoid a policy × time × duration table.

**Decision to advance.** Show numerical agreement and executable reuse on
both valuations. Compare automatic and manual preparation on each engine
across repeated runs. Demonstrate a lower peak on the first valuation and
report the throughput cost. Investigate any persistent gap to manual
preparation or case where preparation costs more than it saves. Keep
the simpler execution path available for those cases.

## 2. Establish a reusable pointwise compiler

Generalize the [callback trace](../../src/jact/_callback_trace.py) into a
private representation of expressions, dependencies, sampling domains and
consumers. Use the same representation for JAX vectorization and Pallas
validation. Cover runtime tables, grouped predictors and fitted models.
Preserve general array-aware callbacks and custom reducers on JAX.

Define which changes require recompilation. Reuse fixed-shape executables
when parameter values change and recompute affected numerical values.
Explain what the planner prepares, shares, keeps in the loop or rejects,
including estimated bytes and the reason for each choice. Check those
diagnostics against the two measured valuations before expanding the
[compiler architecture](jact_compiler_architecture.md#phase-3--the-jact-compiler).

## 3. Introduce declarative queries incrementally

Start with [occupancy](declarative_query_design.md#51-occupancy) grouped
by reachable state. Reconcile with `StateProbability` at time zero and
each recording boundary, including exact points and tail mass. Then add
[payment selection](declarative_query_design.md#54-payments) and grouping.
Reconcile with existing views, including zero-valued groups, contribution-time
weights and terminal totals. Preserve declaration validation and dynamics
when pruning unselected payments.

Prove equivalence through the private planner before proposing public
syntax and updating the [API specification](../../docs/api_spec.md).
Add transition counts, exposure, duration restrictions and independent
recording schedules one at a time.

## 4. Validate broader workloads

Test larger state spaces and portfolios, multiple shared derived fields,
decomposed XGBoost ensembles and interactions that cannot be separated.
Compare predictions and valuations with the original callbacks. Check
whether the placement decisions from the disability models still hold
as batch size, predictor cost and requested outputs change.

## 5. Expand execution where measurements justify it

Use validated JAX gradients as the reference for accelerated derivatives.
Evaluate multi-GPU scaling with uneven policy batches. Benchmark optimized
JAX on CPU before deciding whether a specialized CPU backend is warranted.

## Verification for each experiment

- Use **JAX 0.7.2 on CUDA 12** with the [pinned packages](../../.github/cuda/0.7.2.txt).
  Force `engine="pallas"` for GPU comparisons because `auto` selects JAX
  on this stack. Keep dispatch and the public API unchanged during compiler
  experiments.
- Run the [paired valuation](../../tests/test_pallas_valuation.py), reducer,
  view and gradient tests. Preserve same-step arrivals and transfers,
  left-endpoint events and midpoint rates. Reduce inside the loops and
  reset only streamed totals at recording boundaries.
- Extend the [benchmark runner](../../tools/benchmark_disability.sh).
  Compare ordinary and pointwise JAX with manual and automatic preparation
  on both engines. Check occupancy and present value before timing. Change
  tables at fixed shape, verify updated results on the same executable
  and compare JAX gradients for features, initial durations and tables.
- Retain the 8,192-policy float32 comparison and 1,025-policy float32 and
  float64 controls. Save source revision and hashes, environment, raw
  timings, sample counts, preparation bytes, allocator peak and numerical
  errors. Separate compilation, cold execution and preparation from warm
  end-to-end measurements that include preparation.
- Recheck disability and asymmetric profiles against the
  [historical baseline](../reflections/gpu_stabilization.md). Report
  regressions and variability alongside speedups.

# Jact development roadmap

**20 December 2026 · Working tree at `f1d05ee` on `perf/gpu-solver-throughput`**

**Phase 3 is active.** [Pallas GPU experiments](#pallas-gpu-optimization)
found gains from mixed warp schedules in float32 and from projecting
independent payment rates onto shared exposure. Forced Pallas now keeps
cohorts in memory and evaluates hazards and payment rates by chunks of
lanes from 16 grid hazards or payment tasks. This cut compilation from
minutes to seconds and made sixteen states 6× as fast. Projection now
keeps an exposure row only where it pays and projects transition lumps per
edge, so it no longer slows chunked solves. Once the cohorts are in
memory the default single warp per stage is fastest, so the mixed warp
schedules no longer apply to the workloads they helped. Whole-plan
tuning pays only through preparation, which can be chosen ahead. The
persistent kernel is full from one wave of about 384 policies, so duration
tiling would only help smaller batches. Cohort traffic costs only 10–20% of
a chunked solve, so several steps per pass did not pay. With the cohorts
in memory one kernel now runs every step, which cut compilation 4–7× and
brought every measured plan within the 20–30 s target. More resident
warps were worth about 2% and ptxas already balances registers against
them, so register pressure is not pursued. Preparation leaves chunked
sweeps unchanged, and tabulating duration factors could gain at most
2–28%. The [GPU track](#pallas-gpu-optimization) has no open step.
The runtime track (A1–A5) is complete. The
[correctness checks](#compiler-correctness) passed. The first [combined placement comparison](#general-placement-and-optimization)
passed on CUDA. Q4 and B2–B4 are implemented in the experimental interface. Q6 now
chooses storage per state, with exact windows under minimum durations on JAX, and
meets its exit gate on the measured workloads. Queries are now stable (Q7). Keep
automatic selection unchanged.

Two detailed plans continue this roadmap: the [compiler implementation
plan](jact_compiler_implementation_plan.md) (milestones M0–M7) and the
[query migration roadmap](jact_query_migration_roadmap.md) (Q0–Q7).
The [mathematical compiler principles](mathematical_compiler.md) govern
how the compiler discovers structure: from computation graphs, never
from model families. [Next steps](#next-steps) fixes the combined order.

## Status

| Phase | Status |
| --- | --- |
| 1. Complete the Triton implementation | Closed with limitations |
| 2. Pointwise mathematical formulations | Implemented and validated in `jact.experimental`. Opt-in, with a residual ordinary-JAX interpolation slowdown (step 7). |
| 3. Jact compiler | Runtime complete for A1–A5. B1–B5 closed. B6 evidence supports the current tuner; keep the current dispatch envelope pending further joint measurements. Queries are stable (Q0–Q7). |

| Phase 3 milestone | Current scope | Remaining work |
| --- | --- | --- |
| C1–C6, M1 | Graph analysis separated from placement (B1). Opt-in preparation inside solves, floating-point policy, nested dependency analysis and duration regions (B2–B5). | Extend evaluation domains. |
| M2, M3 | Persistent kernel sweep complete. Mixed warp schedules, preparation, chunked payments and hazards and exposure projection improved selected workloads on the RTX A4000. | No open [GPU step](#pallas-gpu-optimization); keep compilation within 20–30 s. |
| C7, Q1–Q2, Q4 | Queries and built-in legacy outputs share one IR. Aligned arithmetic and policy reductions are available. | A supported route for custom reducers before retirement (Q7). |
| C8 | Derived-field pruning, output byte checks, scratch bounds and storage chosen per state (Q6). | Further query-driven optimization when a workload needs it. A Pallas window was measured below its 10% threshold, and equal requests share one accumulator. |
| C9, M3 | Duration region tables and optional tuning across three whole-plan candidates (B6). Heuristic placement within 0.6% of best on held-out batches. | Revisit dispatch after further joint measurements. |
| C10, M4, Q5 | Compiled queries, fixed-size batch reuse and bounded aggregate streaming. | Defer caching prepared values until a workload justifies it. |

The Phase 1 results and early compiler evidence below are historical.
The [track notes](#next-steps) cover the work from `dc29d92` through
`eecccb8`.

### Phase 1 outcome

Pallas runs probability output, cashflows, scheduled and duration events,
duration limits and compressed tails in float32 and float64, with JAX as
the fallback and derivative reference. The [pinned CUDA environment](../../.github/cuda/0.7.2.txt)
preserves the Triton stack. Benchmarks record source hashes, environment,
raw samples, scratch, allocator peak and numerical error.

| Execution, 8,192 float32 policies, 360 steps, one RTX A4000 | Warm time | Peak device memory |
| --- | ---: | ---: |
| Ordinary JAX | 97.74 ms | 36.19 MiB |
| Manually prepared JAX | 77.23 ms | 132.19 MiB |
| Automatically prepared JAX | 77.54 ms | 132.19 MiB |
| Manually prepared Pallas | 15.14 ms | 132.19 MiB |
| Automatically prepared Pallas | 15.19 ms | 132.19 MiB |

Preparing 1,024 policies at a time later reduced the peak to 68.19 MiB
([details](../measurements/queries/README.md#disability-comparison-on-one-rtx-a4000)).
Medians include preparation and dispatch. "Automatically prepared" means
the private compiler chose what to prepare; the benchmark binds it to the
solve by hand.

**Limitations carried forward.**

- Physical multi-GPU scaling is unmeasured. Sharding is tested only on
  logical CPU devices. This is now a hardware-dependent track below.
- All validated models are synthetic: recurrent disability with shared,
  compressed and limited variants, an asymmetric profile, a nine-state
  care portfolio and an eight-tree XGBoost fixture. Phase 2 validation
  should add at least one model derived from a real product.
- Automatic dispatch selects Pallas only inside the measured envelope
  (RTX A4000, 8,192 policies, 360 monthly steps). Forced Pallas is needed
  elsewhere. Broader dispatch belongs to C9.
- Native derivative kernels do not exist. The hybrid path runs Pallas
  forward and recomputes a JAX solve for derivatives.
- Prepared float64 tree valuations failed in Triton lowering with mixed
  `f64` and `f32` blocks. Fixed after `1191cda`: Pallas matched weak
  float64 operands to float32 libdevice overloads, so the kernel
  evaluator now keeps scalar operands strong.

### Early Phase 3 evidence at the Phase 1 baseline

| Milestone | Evidence |
| --- | --- |
| C1 Tracing | The [callback trace](../../src/jact/_callback_trace.py) and [pointwise compiler](../../src/jact/_pointwise.py) serve JAX and Pallas. |
| C2 Dependency analysis | All 66 disability rows changed value on the same executable after a table update ([results](../measurements/queries/results.jsonl)). |
| C3–C5 Preparation in persistent kernels | Automatic Pallas came within 0.4% of manual preparation, with the compiler bound to the solve by hand in the benchmark. |
| C6 Cross-callback sharing | Shared risk, age and duration fields across three transitions and a payment ([results](../measurements/shared/README.md)). Eight shared trees made JAX slower (99.13 against 93.28 ms). |
| C7 Query algebra, private | Occupancy with several schedules and minimum durations, payment selection and grouping, transition counts and exposure ([contract](../measurements/queries/README.md#numerical-contract)). |
| C8 Query-driven planning, partial | Pruning of unselected payment tasks and clocks, storage chosen from output requirements, independent recording schedules. |
| C9 Physical planning, early | Memory bounds, policy-block preparation and an interpolation placement heuristic. |
| Reverse mode | Per-step rematerialization cut the twelve-step GPU gradient by 32% and its scratch by 37% ([sweep](../measurements/queries/README.md#ordinary-gradients-and-the-recording-interval)). |

Keep the 864 [legacy output schemas](../measurements/output_planning/c3ca008-20261213T215200Z/),
the [paired valuation](../../tests/test_pallas_valuation.py) and the
[premium-only test](../../tests/test_pallas_preparation.py) as regression
checks throughout Phases 2 and 3.

## Phase 2 — Pointwise mathematical formulations

**Objective.** Users write each intensity, payment, derived field and
weight for one policy at one time and duration. Jact decides how to
evaluate it. The opt-in
[`pointwise` marker](../../docs/api_spec.md#pointwise-functions) provides
this contract alongside existing array-aware callbacks.

**Design questions resolved below.**

- How a model declares pointwise functions: a per-function marker, a
  model-level flag or a separate constructor. Array-aware callbacks must
  stay valid.
- Whether pointwise models become the default evaluation contract or stay
  opt-in through the next release.
- Where input binding rules live: on the model, in an input schema passed
  to the solve, or inferred from the first batch.

**Steps.**

1. **Specify the scalar contract.** Time and duration are scalars. Each
   policy covariate arrives without the batch axis but keeps its intrinsic
   feature axes. Shared tables and runtime parameters arrive whole. Write
   the contract into the [API specification](../../docs/api_spec.md)
   with examples for log-link intensities, interpolated tables, grouped
   predictors, fitted trees and valuation weights. Define what is an
   error, such as reading another policy or branching on grid size.
2. **Define input binding and an input schema.** Classify each input as
   policy-varying, shared or a runtime parameter. Represent shapes and
   dtypes without data so a plan can be compiled before the first batch.
   The schema is also the key for the minimal compiled plan in Phase 3.
   Cover initial states and durations, and keep the reserved names
   `initial` and `initial_duration` rejected.
3. **Apply one semantics to every function kind.** Intensities, payments,
   derived fields, grouped and `exits` intensities, event dates and view
   weights all use the same scalar contract and binding rules.
4. **Generate the reference by vectorization.** Use `jax.vmap` over
   policies and the duration grid to evaluate pointwise functions in
   the ordinary JAX solver, including exact initial points and duration
   limits. Feed the same functions to the existing tracing and Pallas
   lowering. Keep array-aware callbacks on the existing path.
5. **Validate equivalence.** Port the disability, shared, limited,
   nine-state and tree workloads to pointwise form. Compare each leaf and
   JAX gradients with the array-aware version on CPU and GPU in float32
   and float64. Add a model derived from a real product.
6. **Benchmark the interface.** Compare pointwise and array-aware models
   on ordinary JAX, automatically prepared JAX and forced Pallas before
   any new optimization. Report compilation separately. A pointwise model
   should not be slower than its hand-broadcast equivalent.

**Exit criterion.** Equivalent pointwise and legacy models agree on the
reference and supported accelerated execution, including gradients. No
example in the specification manages evaluation axes.

**Decisions taken.**

- *Declaration:* a per-function marker, `jact.experimental.pointwise(fn)`,
  which also accepts a mapping of derived fields. It covers every function
  kind uniformly, including cashflow declarations and solve-time weights
  that no model flag would reach, and leaves array-aware callables valid.
  Pointwise functions receive only the keyword parameters they name.
  An array-aware callable can read a pointwise field; a pointwise function
  reading an array-aware field is an error.
- *Default:* pointwise stays opt-in through the next release, under
  `jact.experimental`.
- *Binding:* rules live with the solve inputs. Plain inputs keep the
  existing rule (scalar leaves shared, other leaves policy-major);
  `jact.experimental.Shared(value)` binds an input whole. An optional
  `InputSchema` passed to `pointwise_solver` or `compile_plan` records the
  same roles with shapes and dtypes, without data. Solve inputs are runtime
  operands; values captured in closures are static.

**Progress.**

1. Done. [Pointwise functions](../../docs/api_spec.md#pointwise-functions)
   in the specification: scalar contract, function-kind table, errors and
   examples for log-link intensities, shared interpolated tables, grouped
   predictors, fitted trees and weights. The experimental solver example
   no longer writes `age[:, None]`; no example manages evaluation axes.
2. Done. `Shared`, `InputSchema` and `InputSpec`, with initial states;
   shared inputs never set the batch size, replicate across JAX and Pallas
   shards, and load whole in Pallas kernels.
3. Done. One evaluator ([`_local.py`](../../src/jact/_local.py)) serves
   intensities, payments and cores, derived fields, grouped and `exits`
   intensities, `Scaled` and view weights, event times and duration targets.
4. Done. Each function is traced once per call site for one cell and
   mapped with `vmap` only over the policy and duration axes its result
   depends on, so duration-independent rates keep marginal storage. Exact
   points and duration limits use the existing contexts. Pallas traces the
   same functions on scalars. Eligible callbacks now enter the
   preparation compiler with `prepare=True` ([3.6](#36-general-mathematical-compiler)).
5. Done. [Contract](../../tests/test_pointwise_contract.py) and
   [workload](../../tests/test_pointwise_equivalence.py) tests compare
   every leaf and JAX gradients (features, initial durations, tables,
   salary, age) for disability, shared, limited, nine-state, tree and a
   [group income protection model](../../tests/product_workload.py) on
   CPU and GPU in float32 and float64, plus forced Pallas where it lowers.
   The income protection model follows a real product's structure with
   illustrative parameters; a model calibrated to real product data is
   still wanted. Prepared float64 trees on Pallas now pass in both forms
   (the expected failure is removed).
6. Done, with one gap. [Measurements](../measurements/pointwise/README.md):
   pointwise matched hand-broadcast models within noise with automatic
   preparation and on Pallas, and on ordinary JAX for the care, tree and
   (within 1.4–2.4%) income protection workloads. On ordinary JAX the
   interpolating disability models were 2–5% slower in pointwise form
   (100.50 against 97.38 ms at 8,192 policies, non-overlapping ranges).
   Pointwise compilation took up to 25% longer on ordinary JAX.
7. Gap attributed ([details](../measurements/pointwise/README.md#attributing-the-ordinary-jax-gap)).
   Kernel profiles showed identical heavy kernels and about six extra
   launches per step. The benchmark bound its tables as a plain tuple,
   which is stacked into one array and sliced every step; it now binds a
   named tuple, and the specification says so. The rest is XLA copying
   `jnp.interp`'s search-loop buffers after merging them with vmapped
   index constants: with the loop-free `compare_all` search the forms
   matched (76.04 against 76.15 ms) and both ran 22% faster. Remaining
   ratios are 1.01–1.06 on ordinary JAX, an upstream issue rather than a
   jact defect. Evaluation now traces each function once per cell
   signature (26 to 6 traces per disability solve).

## Phase 3 — Remaining compiler milestones

The minimal compiled plan established the execution boundary used by the
cost optimizer. The sections below pair each original goal with its progress.

### 3.1 Minimal compiled plan (start of C10)

Compile a plan from a
model, output request, schema, horizon, grid, dtype, batch size and
engine. Execute fixed-size batches on that executable. Pad the final
batch with valid inputs and zero initial mass, and mask its outputs.
Keep policy order, and aggregate terminal totals across batches. Prove
reuse by compilation counts. Show that a changed table updates results
without recompiling and that a changed topology or grid is rejected.

**Progress.** Done as `jact.experimental.compile_plan`
([spec](../../docs/api_spec.md#compiled-plans), [tests](../../tests/test_compiled_plan.py)).
One executable per plan on JAX or Pallas. `run` transfers inputs once,
pads with copies of the last policy at zero mass, slices valid rows in
policy order and sums terminal leaves into `totals`. Tests assert one
compilation across batch sizes, table updates and repeated runs, and
reject a changed initial-state set, input shape, dtype or structure, and
grid or output arguments at run time.

### 3.2 Public queries (C7)

The [query binder](../../src/jact/_queries.py) became public through
`PointwiseSolver.query` after the following design decisions.

- The public result layout for named occupancy snapshots, and how payment
  totals stay separate from counts and exposure.
- How queries interact with custom reducers, legacy `cashflow_views` and
  model covariates.
- Whether the public solver offers a reverse-mode checkpoint interval.
  Use the [recording](../measurements/queries/README.md#ordinary-gradients-and-the-recording-interval)
  and [group](../measurements/queries/README.md#checkpoint-groups) sweeps.
  A one-step interval is the fastest gradient and needs the most scratch.
- Whether duration thresholds are expressed in steps or in time units.

Keep [occupancy](declarative_query_design.md#51-occupancy) and
[payment](declarative_query_design.md#54-payments) equivalence with
legacy outputs as regressions. Add composition and nonlinear results
only after the linear measures are public.

**Decisions taken.** `PointwiseSolver.query` returns a `QueryResult` with
separate `occupancy`, `payments` and `measures`, so payment totals never
include counts or exposure. Queries replace `probability` and
`cashflow_views` (both rejected); custom reducers stay on `solve`;
covariates, `derived`, limits, devices and schemas pass through. The
checkpoint interval is public as `checkpoint_every` on queries only, with
the measured trade-off documented. Duration thresholds are in time units
(`minimum_duration`) and must lie on the grid, like duration limits and
duration events.

**Progress.** Public in `jact.experimental` ([spec](../../docs/api_spec.md#queries),
[tests](../../tests/test_public_queries.py)), with occupancy, payment,
count and exposure equivalence to legacy outputs as regressions, JAX and
Pallas. Aligned arithmetic and ratios on occupancy or ungrouped
flows are available on individual results and portfolio sums. Duration
weights require an uncompressed grid.

### 3.3 Query-driven numerical planning (C8)

Let the requested measures choose state storage, sampling and
accumulators jointly with the dynamics. Extend pruning beyond payment
tasks to states and fields that no requested measure needs. Check output
bytes and scratch against the requirements and avoid dense histories.

**Progress.** Plans now prune derived fields that no consumer can read:
pointwise functions name their inputs, so an unused field (even one Pallas
cannot lower) is never traced; any array-aware consumer keeps the graph
whole. Query measures use a pointwise unit payment so they do not block
pruning. Tests check that each query executable returns exactly the
requested bytes (plus XLA's tuple pointers) and that scratch stays below
1/20 of a dense duration history. Pruning states beyond the existing
empty and marginal storage is not done: unobserved sinks already cost one
marginal vector.

### 3.4 Cost-based physical planning (C9)

Replace the interpolation heuristic with measured costs for preparing,
sharing or keeping each expression in the loop. The tree evidence shows
the heuristic does not transfer.

- Keep the existing tree ensembles and fixed-topology leaf updates as
  regression checks for general placement changes. See the
  [GPU priorities](#pallas-gpu-optimization).
- Rerun the [scale comparison](../../benchmarks/benchmark_query_scale.py)
  and [tree comparison](../measurements/queries/tree_cost.py) before
  reusing a placement rule. Compare preparation bytes, scratch and medians.
- Report each decision and its estimated bytes through `explain`.
- Widen automatic dispatch only where these measurements support it.

**Progress.** The [ensemble measurements](../measurements/trees/README.md)
are done. From 8 to 32 trees ordinary JAX barely changed (86.52 to 88.20
ms at 8,192 policies) while prepared storage grew linearly to 331 MB and
prepared JAX fell 23% behind ordinary JAX; Pallas still gained from
preparation (22.23 ms). Leaf updates at fixed topology reused every
executable. Grouping trees by dependency in user code saved six of 51
prepared arrays but no bytes, because the heuristic cuts inside each tree.
Grouping is now a compiler decision ([results](../measurements/trees/README.md#grouping-as-a-compiler-decision)):
sums are reassociated into one partial sum per dependency class and cut
once per class. At 32 trees and 8,192 policies prepared storage fell from
331 to 118 MB and Pallas from 23.74 to 15.91 ms. A physical heuristic for
ordinary JAX prepares time- and duration-dependent values only when they
contain a lookup, so the trees stay in the loop (87.76 against 88.14 ms
ordinary) while interpolation is still prepared. The [tree comparison](../measurements/queries/README.md#after-grouping-by-dependency)
improved the combined Pallas solve from 17.29 to 14.82 ms, and the scale
comparison was unchanged. `explain` reports each prepared value, its
consumers and bytes through `Decision.preparation`. The duration-dependent
candidates inside joint expressions, once 106 of the 118 MB, are now
evaluated by region (B5), leaving 11.84 MB. B6 now times whole plans
with `tune=True`. Placement within each plan remains heuristic and
automatic dispatch is unchanged.

### 3.5 Reuse across solves (rest of C10)

Cache prepared values separately from executables, keyed on parameter
identity. Invalidate only the values that depend on a changed parameter.
Stream large portfolios through a session and keep shared data resident
on the device. Combine sufficient statistics across batches before any
nonlinear result.

**Progress.** The compiled plan runs batches through one executable and
sums every output under a valid-row mask before any nonlinear result.
`stream` keeps shared inputs resident and transfers one host batch at a
time; with `policy_results=False` device memory no longer grows with the
portfolio (A4). A cache of prepared values keyed on parameter identity is
not built: none of the current workloads has an expensive
parameter-only expression, and XLA already hoists loop invariants within
a batch. Build it with the first workload that needs it, for example a
table derived from fitted parameters.

### 3.6 General mathematical compiler

The compiler must discover computational structure in traced graphs,
independently of the statistical model family, as set out in the
[principles](mathematical_compiler.md). The detailed stages are M1 in the
[compiler implementation plan](jact_compiler_implementation_plan.md#6-m1--generalize-mathematical-compilation).

**Current state.** The preparation compiler ([`_pointwise.py`](../../src/jact/_pointwise.py),
with [`_analysis.py`](../../src/jact/_analysis.py) and
[`_rewrite.py`](../../src/jact/_rewrite.py)) runs inside `pointwise_solver`
and `compile_plan` with `prepare=True` (B2); benchmarks and tests may still
bind `compile_rates` by hand as comparators.

| Principle | In place | Missing |
| --- | --- | --- |
| Computation graphs | Several callbacks traced into one Jaxpr; every value annotated with dependency class, parameters, shape, dtype, depth, operation count, consumers and sampling contexts ([`_analysis.py`](../../src/jact/_analysis.py)) | Measured rather than structural cost |
| Dependency classes | All eight classes of time, duration and policy annotated, with parameter leaves | Individual policy input leaves; placement for global, TD, PD and PTD beyond the private evaluator |
| Subexpression extraction | Explicit slice boundaries and local vector cuts on JAX | Multi-output cuts and non-scalar operands in persistent kernels |
| Algebraic rewrites | [`_rewrite.py`](../../src/jact/_rewrite.py) under an explicit `FloatPolicy`: interning, exact constant folding, grouping of sums and products by dependency class when reassociation is permitted | Factorization, broadcast and reduction simplification, exponential and product rewrites with their overflow preconditions |
| Nested programs | Dependencies through nested calls (each output reads only what its body reads) and pure conditionals, with call boundaries kept; ordinary jit bodies can be opened individually for local JAX evaluation | Loops and scans (opaque), arbitrary PyTree values and automatic selection of nested cuts |
| Model-wide sharing | Eligible pointwise intensities, payments, derived fields, event dates, targets and weights in one graph inside the solve (`prepare=True`) | Array-aware callbacks remain outside the graph |
| Evaluation domains | Values that read duration only through comparisons are evaluated once per region in prepared JAX and Pallas solves; detection also covers time | Time regions and policy thresholds: measured at most 1.3%, not built |
| Sampling awareness | Midpoint grid, exact points, arrivals, chained transfers; `SolverPlan.contexts()` records every context of a plan, including event clocks, duration targets and weights | Further placement decisions by context |
| Analysis and execution | Analysis emits candidates and decides nothing; `_physical.place` holds the baseline heuristic | Decisions from measured costs (B6) |
| Validation | Workloads, [structure tests](../../tests/test_compiler_structure.py) and [single-cut comparisons](../measurements/compiler/README.md) | Multi-cut choices in the solve |

## Next steps

**Direction from 20 December: compute less.** Further performance work
comes from the mathematical compiler reducing the work a solve needs, with
the persistent Pallas kernel as the mature baseline. The [compute-less
roadmap](compute_less_roadmap.md) inventories the compiler's capabilities
and orders the work. It starts with exact minimal duration domains: in a
first [controlled experiment](../measurements/compute_less/README.md) an
exact 10-year domain, set by hand, saved 20% on Pallas and 46% on JAX on
income protection.

**Other open work, 20 December.** The GPU track has no open step (items
13–16 below). The [placement track](#general-placement-and-optimization) waits on
maintainer decisions: widening automatic dispatch, replacing whole-plan
tuning and deprecating legacy outputs. Its runtime counters need a
profiler with counter access. The next CPU experiment is on hold by
request. Multi-GPU needs a host with at least two GPUs.

### Pallas GPU optimization

**19 December experiments.** The [validation report](../measurements/kernel_limits/validation.md)
follows the [initial measurements](../measurements/kernel_limits/alternatives.md).
The [projection report](../measurements/kernel_limits/projection.md) covers
items 5 and 6, the [hazard report](../measurements/kernel_limits/hazards.md)
item 7, the [projection cost report](../measurements/kernel_limits/projection-cost.md)
item 8, the [warp rule report](../measurements/kernel_limits/warp-rule.md) items 9 and 11, the
[tuning reuse section](../measurements/tuning/README.md#cost-of-tuning-over-many-batches) item 10,
the [batch limits report](../measurements/kernel_limits/batch-limits.md) item 12,
the [steps-per-pass report](../measurements/kernel_limits/steps-per-pass.md) item 13,
the [one-stage report](../measurements/kernel_limits/one-stage.md) item 14,
the [occupancy report](../measurements/kernel_limits/occupancy.md) item 15
and the [prepared-sweeps report](../measurements/kernel_limits/prepared-sweeps.md) item 16. Keep automatic dispatch and production tuning unchanged.

1. [x] **Validate per-stage warp schedules.** [Sixteen comparisons](../measurements/kernel_limits/validation-tables.md#schedules)
   on the RTX A4000. At six states and sixteen components, 1124 cut
   float32 time from 363.03 to 111.64 ms against 366.02 ms on JAX.
   The rule kept the default on both small controls, disability and
   asymmetric. It saved 52–80% on five changed float32 schedules,
   including 720 steps and uneven batches. The float64 rule regressed
   by 40.4% on the joint case and lost to JAX.
2. [x] **Evaluate preparation candidates independently.** The
   [kernel sweep](../../benchmarks/benchmark_kernel_limits.py) now
   records rejection reasons per candidate. Both 160-tree ensembles
   exceeded the unchanged 4,096-operation guard without preparation.
   At 8,192 policies [prepared Pallas](../measurements/kernel_limits/validation.md#preparation-and-routing)
   took 41.09 ms for repeated routes and 57.43 ms for distinct ones.
   Updated runtime leaves passed on each executable. Folding exact
   fixture repetitions requires explicit reassociation permission.
3. [x] **Reduce the cost of many payment outputs.** [At 72 components](../measurements/kernel_limits/validation.md#many-payment-components),
   grouping improved full Pallas at both matched schedules but lost
   to JAX. The specialized exposure prototype took 48.18 ms against
   274.03 ms on JAX, with 69.04 MB scratch against 41.05 MB.
   Every component and occupancy passed, including a nonzero initial
   point duration and surviving half-step arrivals.
4. [x] **Account for plan reuse.** [Six fresh processes](../measurements/kernel_limits/validation.md#reuse)
   included compilation, first execution and candidate search. The
   16-batch cost estimates were within 3.1% of measured totals. The
   six-state schedule was estimated to beat JAX at batch 17 when
   preselected and at batches 103–105 with search. Projection won at
   batch one when preselected and needed 88–89 batches with search.
5. [x] **Generalize exposure projection.** [The report](../measurements/kernel_limits/projection.md)
   uses a private `reassociate` hook of `_pallas.solve` with the
   kernel's own transitions and sampling. Eligibility comes from traced
   clock dependencies, one shared terminal view weight and explicit
   permission. With per-policy initial points at 8,192 policies, two
   states and 72 components took 24.63 ms against 282.88 ms on JAX and
   155.57 ms on chunked Pallas, with 23.8 MB more scratch. The generic
   path beat the two-state prototype (24.56 against 44.40 ms). At eight
   states hazards dominated: 388.42 ms, or 137.74 ms with warps 1124.
   Rates that read time stay in the loop at no cost.
6. [x] **Chunk payment rates inside each step.** Full-width evaluation of
   every rate made Triton compile for 149–337 s at 72 components. From 16
   grid payment tasks, forced Pallas now stages one weight row per state
   and edge and evaluates rates by chunks of `32 × warps` lanes. At two
   states and 72 components compilation fell from 148.9 to 20.6 s and the
   warm median from 1,743 to 156 ms. All measured default compilations
   now take at most 39 s. The staging buffer costs 24–103 MB at 8,192
   policies. Dispatch is unchanged.
7. [x] **Chunk hazard evaluation.** From 16 grid hazards or 16 grid
   payment tasks, forced Pallas keeps one cohort row per grid state in
   memory. Each step loops over chunks of `32 × warps` lanes to evaluate
   hazards, payment rates and event masses and store survivors, then
   adds arrivals and the ring tail between two barriers. At 8,192 float32
   policies sixteen states with sixteen components took 268.67 ms against
   1,603.49 ms before and 1,039.50 ms on JAX; eight states took 109.01
   against 345.26 ms. Spills at sixteen states fell from 6,348 to at most
   28 bytes per thread and compilation from 30.5 to 20.3 s. Rings of
   64–128 lanes at eight states were about 5% slower. Without payment
   staging to replace, the rows double scratch. Dispatch is unchanged.
8. [x] **Reduce projection cost.** With chunked hazards the exposure
   store accounted for the whole 2.2× loss. The sweep now issues every
   load of a chunk before its first store, and with the cohorts in memory
   keeps an exposure row only from `PROJECTED_TASKS = 8` rates. Across
   eight threshold cases the default was within 0.9% of the faster plan.
   At sixteen states and 128 components it took 434 against 962 ms.
   Exact initial points are contracted every `32 × warps` steps inside the
   flat step loop, which saved 12–24 MB of scratch. Lumps are projected
   per edge. At 8,192 policies four states with 72 lumps took 80.35
   against 141.19 ms, and eight states with 128 chunked lumps 274.98
   against 576.40 ms. Dispatch is unchanged.
9. [x] **Validate warp scheduling after chunking.** With the cohorts in
   memory the default single warp per stage was fastest in all eight
   cases without projection, in float32 and float64. The stage rule cost
   25–108%: at six states and sixteen components 1124 took 124.54
   against 72.42 ms, and the held-out 720-step case 74.56 against
   35.88 ms. Its float64 choice of 1248 cost 86–90%, which explains the
   earlier float64 regression. The chunked float64 default now beats JAX
   (529 against 562 ms at six states). With projection, two or four
   warps in the widest stages saved 21–24% at eight states but lost
   13–24% at sixteen, so no projected rule was adopted. The default
   schedule is unchanged.
10. [x] **Account for reuse in whole-plan tuning.** In fresh processes
   `tune=True` cost 1.8–8.3 s more than compiling one candidate. On JAX
   either prepared candidate beat ordinary execution from 1–10 batches of
   8,192 policies; tuning needed 128–195. The two placement rules differed
   by at most 5% within a pass, less than one candidate varied between
   passes (12%), so tuning needed 2,669 batches or more, or never paid,
   against preselecting the faster one. Reuse matters for whether to
   prepare, not for the rule. Selection and defaults are unchanged.
11. [x] **Check registers and occupancy of projected sweeps.** Every
   stage kernel used 249–255 registers, so occupancy stayed at eight
   warps per multiprocessor whatever the schedule. Spills grew with warps
   at sixteen states, which fits its loss, but the lump plan gained while
   its spills grew 2.6×. The [warp rule report](../measurements/kernel_limits/warp-rule.md#registers-and-occupancy)
   leaves the projected gains unexplained; projection keeps the default.
12. [x] **Find where the persistent kernel stops filling the device.**
   With one program per policy and eight resident per multiprocessor, one
   wave is 384 policies. Below it the solve time was flat: 0.94–0.99 ms
   at two states and 3.49–3.53 ms at eight states with sixteen components
   from 48 to 192 policies, 8–12× as fast as JAX. From 384 policies the
   cost per policy was constant at 2.3 and 11.6 µs. Splitting durations
   across programs could therefore only help batches under one wave, and
   would add a cross-program sum of arrivals at every step.
13. [x] **Advance each cohort several steps per memory pass.** A
   prototype hook loaded each chunk of cohorts once per k steps and
   advanced the cohorts born in the block in a short vector of lanes. No
   k of 2, 4 or 8 reached the 1.5× gate on the eight- and sixteen-state
   rings. The best, k = 8 at eight states with one component, was 0.6%
   faster. The others were slower, and the 5-year ring 70% slower.
   Through the same path, an eighth of the cohort bytes saved 14–18 ms
   of 97–125 ms and nothing on the ring. Cohort traffic is therefore
   10–20% of a chunked solve, mostly in the L2 cache. Compilation
   doubled, to 49 s at sixteen states. The hook was removed.
14. [x] **Compile one kernel for all stages.** When every stage keeps
   its cohorts in memory, `_pallas.solve` now runs all steps in one
   kernel at the widest stage's width; each step still visits only the
   occupied chunks. Across eleven rings at 8,192 policies compilation fell
   4–7×: sixteen states with 128 components from 105.7 to 14.6 s, eight
   states with 96 from 40.6 to 7.9 s. Every case now compiles within the
   target, and scratch fell by 30%. Warm time changed by −2.5% to +4.7%
   in one process and was 1.3–2.4% faster in alternating processes. Plans
   with any stage in registers are unchanged.
15. [x] **Lower register pressure for many components.** Edited PTX
   capped registers or padded shared memory with nothing else changed.
   ptxas gives the eight-state rings with up to sixteen components 128
   registers, the most that keeps 16 one-warp programs resident, and
   uses up to 255 only where 128 would spill. Every cap that forced more
   resident warps was slower, by 5–53%. Halving the resident warps of
   the eight-state ring with sixteen components cost only 2.0%. More
   warps do not hide the evaluation the sweep is bound by, so grouping
   payment rates to bound live registers is not pursued. Spills reach
   1,388 bytes per thread only at sixteen states with 128 components,
   where projection already applies.
16. [x] **Measure preparation in chunked sweeps.** On the eight- and
   sixteen-state rings with 16–64 components, `prepare=True` kept every
   payment rate and weight in the loop ("cheap or inseparable"). The
   kernel was unchanged and timings stayed within their sample ranges.
   As a ceiling, replacing every duration-only `exp` by one fused
   multiply-add saved 1.8% at one component, 5.3–12.6% at two rates per
   state and 28.2% at eight. That overlaps with exposure projection
   (18% at eight states with 64 rates), so no GPU-specific placement
   change is proposed.

**No open GPU step.** Chunked solves are bound by the work each lane
does per step (items 13, 15 and 16), not by cohort traffic or resident
warps. Every measured chunked plan compiles in 2–15 s (item 14); any
further change must stay within 20–30 s. The measured levers that remain
are small or already covered: tabulating duration factors of many
payment rates (at most 28%, overlapping with exposure projection) and the
spills of sixteen states with 128 components (projection applies).

**Duration tables for payment rates are on the backlog.** Revisit with the
compiler's cost-based placement (C9) if a workload with many payment
rates per state cannot use exposure projection.

**Duration tiling is on the backlog.** Pursue it only for latency-bound
batches below one wave, such as single-policy pricing, or for a program
that exceeds the register file. Preserve same-step arrivals and chained
transfers.

**Projected warp schedules are on the backlog.** Eight-state projected
sweeps gained 21–24% from more warps in their widest stage for reasons
registers and occupancy do not show. Revisit with a profiler that attaches
to the CUDA 12 runtime, or if projection becomes a default.

**Tree optimization is on the backlog.** Keep the existing ensembles
as regression workloads. Revisit tree-specific optimization only when
a concrete workload demonstrates a performance bottleneck.

CPU policy blocking continues on its parallel track.

### General placement and optimization

**Progress.** The private JAX [step evaluator](../../src/jact/_pointwise.py)
can recompute or cut one expression in all eight classes, including
vectors inside an explicitly opened ordinary jit call. The [physical
layer](../../src/jact/_physical.py) enumerates policy tiles, unique
evaluations, reuse and logical traffic for shared grids and exact points.
[Tests](../../tests/test_compiler_structure.py) also cover arrival and
chained durations. A [limited solve](../../tests/test_compiler_workloads.py)
uses a joint vector in transitions and both kinds of midpoint payment.
The [full-solve comparison](../measurements/compiler/README.md#applying-step-choices-to-full-solves)
uses the selected single cut through a benchmark adapter. Production
preparation still uses the three original classes.

**Keep whole-plan tuning and automatic dispatch unchanged.** On CUDA,
the neural network took 11.13 ms with the placement chosen from one
step and 8.33 ms with whole-plan tuning, a 33.5% slowdown. Its hidden
layer depends only on policy. Computing it once per step misses reuse
across all 360 steps. The [whole-plan comparison](../measurements/tuning/README.md#keeping-pointwise-callbacks-without-cuts)
met the 10% target on all six workload and engine combinations.

**16 December checkpoint.** Steps 1–3 passed for four workloads on both
engines in the [combined comparison](../measurements/compiler/README.md#combining-policy-preparation-with-local-evaluation).
The private cost model counts logical evaluations, traffic and live bytes
across steps, contexts and consumers. A benchmark adapter prepares one
policy cut and evaluates the residual on demand or in JAX tiles. At 1,025
policies the network took 8.04 ms on JAX against 10.50 ms ordinary and
22.78 ms tiled. Ordinary Pallas won at 1.54 ms. All eight held-out
selections were within 0.3% of best. Fixed-shape updates and short JAX
gradient comparisons passed. Production tuning and dispatch are unchanged.

Step 4 started. Preparation now includes pointwise groups and exits with
original vector slots. Exact layout rewrites compose broadcasts and recover
stacked scalars. Q4 adds `QueryResult.ratio(..., zero=...)` on aligned
ungrouped flows, including `portfolio.sums` after streaming. Q6 shares
one JAX snapshot history per duration minimum across schedules.

**17 December checkpoint.** The regressions at `d9746d8` passed on CPU
(687), CUDA (184) and float64 CUDA (66). The [Q4 valuation](../../tests/test_public_queries.py)
now checks annual income, incidence, conditional duration and portfolio PV.
`QueryResult` carries static recording grids and labels through JIT and
streaming, with aligned arithmetic and explicit zero handling. On JAX and
Pallas, `Occupancy(weight="duration")` uses retained cell durations and
exact initial points. Binding rejects a compressed grid. JAX shares a
history across schedules only when the minimum and weight agree.
[Measurements](../measurements/queries/README.md#shared-snapshot-histories)
showed identical forward scratch and 47.45 MB less gradient scratch for
coprime schedules at 8,192 policies. The largest slowdown was 2.0%.
The updated tests passed on CPU (691), CUDA (186 plus the annual
valuation run separately) and float64 CUDA (66). Logical sharding and
the 864 legacy schemas passed. At [8,192 policies](../measurements/compiler/README.md#placement-at-8192-policies),
all eight selections were within 0.6% of the best held-out median.
The compiler also cancels redundant reductions over nonempty broadcast
axes for integer and Boolean inputs, retaining sums and products unless
each reduced axis is a singleton.

**Q4 and B2.** The [query API](../../docs/api_spec.md#queries) now
includes cumulative flows, duration-weighted exposure and transition
counts, payment filters and joint groups, aligned arithmetic, policy
reductions and host records. The [annual valuation](../../tests/test_public_queries.py)
and [streamed joint payments](../../tests/test_pointwise_compiler.py)
cover the two milestones together. Preparation includes eligible
pointwise dates, targets, event payments and weights. Time lookups use
separate left and midpoint samples, including on forced Pallas.

The [B2 comparison](../measurements/pointwise/README.md#preparation-after-adding-events-and-weights)
retained identical scratch and overlapping timing ranges across 18
comparisons. The CPU suite passed 697 tests, the main CUDA suite passed
194 and the float64 CUDA suite passed 66. The streamed joint payment
regression was also run separately on both engines. All 864 legacy
schemas retained their digest.

B3 passed the full CPU run (704 passed, 178 skipped), the main CUDA
run (198 passed, six skipped) and the float64 CUDA run (66 passed).
Additional precision boundary checks passed on CPU and CUDA. The
[bounded products comparison](../measurements/compiler/README.md#bounded-products)
removed two multiplications and one exponential per scalar evaluation.
The prepared timing ranges overlapped on both engines.

**Q6 storage per state.** [`_physical.storage`](../../src/jact/_physical.py)
now derives each state's duration needs from the requests and the dynamics.
It no longer gives up compact storage for the whole query when one request
reads durations. States without inflow stay empty under minimum-duration
occupancy on both engines. On JAX a state keeps the cells below the largest
minimum and one overflow cell when the overflow is exact. This applies to
absorbing states, whose mass only shifts, and to states whose intensities
and payments are proven independent of duration while tracing, whose cells
share one hazard. Duration weights and layouts that expose cells or tail
keep the grid. On the schedule model with a three-month minimum, JAX
forward medians fell by 60–67% and gradients by 51–54% against the grid.
Gradient scratch fell by about two thirds ([measurements](../measurements/queries/README.md#window-storage-under-minimum-durations)).
At 8,192 policies the monthly query took 86.59 ms against 73.92 ms for all
mass alone. Pallas values for states without inflow were bit-identical to
the grid in both precisions. The CPU suite passed 718 tests (180 skipped),
the main CUDA suite 208 (six skipped) and the float64 CUDA suite 66.
Logical sharding and the 864 legacy schemas passed.

**Q6 exit gate.** The [parity benchmark](../measurements/queries/README.md#legacy-parity)
compared equivalent query and legacy requests on JAX and forced Pallas.
It covered occupancy, payments by component, a discounted total and all
of these with exposure, at 1,025 and 8,192 policies. All 16 pairs were
bit-identical with identical scratch and median ratios of 0.998–1.004.
The combined query took 75.31 ms against 196.92 ms for separate solves
on JAX and 12.47 against 32.44 ms on Pallas. With the window reductions,
both parts of the gate are met on the measured workloads.

**Q7 started.** The [specification](../../docs/api_spec.md#from-probability-and-cashflow_views-to-queries)
maps every built-in reducer and cashflow view to a query. A [table test](../../tests/test_public_queries.py)
proves all 19 rows on JAX and forced Pallas. The diagnostic reducers are
now reached through [`Occupancy(part=...)`](../../docs/api_spec.md#occupancy-parts),
which also allows named combinations no single reducer offered, such as
continuous mass with the tail. Custom callables stay on `solve`.
**Decision:** queries stay experimental until the open Q0 and Q1 items
are closed.

**Q0 and Q1 closed.** The Q0 inventory, schemas, timings, analytical
tests and test split are each backed by existing evidence, listed in
the [migration roadmap](jact_query_migration_roadmap.md). `explain` and
`explain_query` now report each output as bound in `Decision.outputs`,
including shared snapshot histories, shared payment contributions and
duplicates. Result-expression IR nodes stay open by design: composition
is a `QueryResult` method over evaluated quantities (Q4). With occupancy
parts, the mapping table and `Decision.outputs` in place, the CPU suite
passed 742 tests (201 skipped), the main CUDA suite 253 (six skipped) and
the float64 CUDA suite 66. Logical sharding and the 864 legacy schemas
passed.

**Q3 design.** **Decision:** design Q3 before promoting queries. The
[payment definitions note](payment_definitions.md) finds that
`CashflowDeclaration` already meets most Q3 items. It proposes no new
container and four decisions: reuse across equal topologies,
keeping the `cashflows` names, callable weights on measures, and
validating pruned components when a plan is compiled.

**Q3 done.** All four recommendations in the [payment definitions
note](payment_definitions.md) were accepted and implemented. Declarations
are reusable across equal topologies, and the `cashflows` names stay.
Measures take inline payment callables as weights. `compile_plan`
validates every declared payment, including pruned ones. The CPU suite
passed 745 tests (202 skipped), the main CUDA suite 256 (six skipped) and
the float64 CUDA suite 66. Logical sharding and the 864 legacy schemas
passed.

**Q7 promotion.** After the [syntax review](query_promotion.md), queries
are stable: `jact.queries`, `Model.query` and `jact.query` on the JAX
reference. The cells part is renamed `"cells"`. Engine selection,
preparation, compiled plans and `explain` stay experimental, and the
experimental module re-exports the same query objects. Legacy outputs are
unchanged and emit no warnings.

The notebooks in `docs/`, the README, the release notes and the shipped
agent skill now use queries. The re-executed notebooks print the same
values as their legacy versions on the same code.

**Optional work closed (17 December).** Equal payment and measure
requests in one query now share one accumulator. `CompiledPlan.diagnostics`
reports reuse, compiled sizes, transfers and the allocator peak. Compiled
plans reject tracers with a clear error, while queries differentiate on JAX
with gradients equal to legacy requests. A Pallas window was measured
rather than built: the absorbing grid costs about 1.1 ms (9%) of a forced
Pallas minimum-duration query at 8,192 policies, below the 10% threshold
([probe](../measurements/queries/README.md#window-storage-under-minimum-durations)).

**Decisions (17 December).** The release that promotes queries emits
no deprecation warnings, and the legacy adapters stay. Warnings and removal
are revisited after users have had one release on queries. Result
expressions stay `QueryResult` methods; IR result nodes are not built.

**B5 closed (17 December).** The two remaining region capabilities were
measured, not built. A per-policy deferred period cost at most 0.6%, and
evaluating a time threshold that depends on the policy cost at most 1.3%
([thresholds](../measurements/compiler/README.md#thresholds-that-depend-on-the-policy)).

**17 December checkpoint.** The query migration is done for this release, and B1–B5
are closed. B6 has its evidence: within each plan, heuristic placement was
within 0.6% of the best held-out candidate on all eight workload and engine
combinations ([placement at 8,192 policies](../measurements/compiler/README.md#placement-at-8192-policies)).
Its remaining actions, widening automatic dispatch or replacing whole-plan
tuning, need a maintainer decision under the standing rule below. The M2 sweep
is done for states, steps, predictor width, batch size, cashflow
components and float64 ([kernel limits](../measurements/kernel_limits/README.md)).
**Decision (17 December):** dispatch waits for the complete sweep. The
float32 operating region measured so far is at least 2.2× up to eight
duration-resolved states, sixteen separate components and width 32, at
any measured step count and batch size. Warps, trees and
interacting pairs are now measured as well. With two or four warps, 16
states reached 2.86× and 32 components 1.46× (default one warp: 0.89×
and 0.68×), so warps should follow register pressure. Trees reached 8.1×
at 8 and 4.3× at 80; 160 trees exceed the tracing budget. Eight states
over 720 steps reached only 1.19×. Actual `ptxas` counts confirm spilling
as the cause. The losing points spilled 1,252–5,900 bytes per thread with
one warp, and the rescuing warp counts brought that down to 308–384
([report](../measurements/kernel_limits/README.md)).

**18 December — M2 [held-out validation](../measurements/kernel_limits/README.md#held-out-warp-validation).**
On the RTX A4000 the first of 1, 2 and 4 warps with at most 400 bytes
of spill stores per thread in every stage was fastest on all three new
shapes. Six states selected one warp, twenty components and width 40
selected two. At width 40 the median fell from 322.35 to 172.26 ms.
All nine configurations passed the JAX comparison.

**18 December — dispatch decision.** Keep the current automatic
selection criteria in [`_pallas.py`](../../src/jact/_pallas.py), including
the topology, callback and output checks. Revisit only with more evidence
on interacting workloads. A speedup from changing one axis does not
establish a safe range for combinations. Spill counts require compilation
and stay separate from dispatch. Whole-plan tuning remains unchanged.
Q7 deprecation remains deferred.

**M2 follow-up.** In the [joint sweep](../measurements/kernel_limits/README.md#states-and-payment-components-together)
six states with sixteen components tied within the observed ranges.
Eight with sixteen took 689 ms on forced Pallas against 480 ms on JAX.
The single-axis bounds cannot be combined. In the [warp search study](../measurements/kernel_limits/README.md#warp-search-and-plan-reuse)
the estimated cost of compiling and inspecting candidates took 90
additional calls to recover at predictor width 40 and 1,322 at twenty
components. At 72 components all three counts exceeded the spill bound
and JAX beat even the fastest Pallas candidate.

**18 December — batch size and step count.** The [dispatch sweep](../measurements/kernel_limits/README.md#batch-size-and-step-count)
crossed 256, 1,025 and 8,192 policies with 120, 360 and 720 monthly
steps on both recurrent profiles and all three output layouts. All 54
comparisons passed on the RTX A4000. Forced Pallas was 3.85–12.14×
faster warm with no overlap in paired ranges. At 360 steps, recovering
extra compilation took an estimated 73–138 calls at 256 policies,
55–113 at 1,025 and 7–15 at 8,192.

**18 December — compilation and reuse.** The [reuse estimates](../measurements/kernel_limits/dispatch.md#estimated-cost-with-repeated-calls)
use the existing JAX 0.7.2 sweep. Including compilation and first execution,
forced Pallas won 4 of 54 single calls. With one executable per workload
it would win an estimated 48 of 54 comparisons at 100,000 policies and
54 at one million. The JAX 0.4.38 comparison was dropped by request.

**18 December — M2 [runtime stage traces](../measurements/kernel_limits/README.md#runtime-stage-traces).**
All nine held-out configurations passed against JAX. At predictor width
40, two warps reduced the final stage median from 214.06 to 70.57 ms
with the same theoretical occupancy. Nsight Compute reported
`ERR_NVGPUCTRPERM` on this host. The [counter run](../measurements/kernel_limits/profile_counters.sh)
needs a CUDA 12 compatible profiler with access to hardware counters.

**19 December — [Pallas follow-up](../measurements/kernel_limits/alternatives.md).**
Choosing warps per stage brought the eight-state, sixteen-component case
from 694 to 158 ms against 480 ms for JAX. Increasing warps slowed both
small controls. Grouping 72 independent payment outputs into separate
solves beat JAX warm but needed hundreds of calls to recover compilation.
The 160-tree rejection applied to the unprepared candidate. Preparation
passed within the existing tracing budget. The [validation](../measurements/kernel_limits/validation.md)
covers the subsequent held-out comparisons.

**Dispatch and profiling.** Keep the current dispatch envelope and leave warp
search outside production tuning. Automatic selection still requires
JAX 0.4.38. The 0.7.2 estimates inform explicit engine choices only.
Any change to automatic selection requires a maintainer decision.
The initial M2 sweep is complete. Defer runtime spill traffic, achieved
occupancy and DRAM traffic until hardware counters are available.
The [Pallas experiments](#pallas-gpu-optimization) use end-to-end times.

**18 December — M5 [CPU policy blocks](../measurements/cpu_blocks/README.md).**
At 8,192 float32 policies, solving blocks of 2,048 inside one JAX call
cut the prepared disability median from 4.39 to 3.99 s and fitted trees
from 4.59 to 4.14 s. Both used about a quarter of the full scratch.
The same width slowed nine-state care from 203 to 462 ms and marginal
occupancy from 19.66 to 20.41 ms. Keep blocking experimental.

**Next CPU experiment.** Repeat the full and 2,048-policy cases with
fixed CPU affinity at 1, 2, 4 and 8 available cores. Include preparation
on and off for disability and trees, and shared and inline care fields.
Keep the same outputs and precision. Compare scratch and throughput before
considering a CPU rule or native code.

**Decision.** Queries replace the old-style output requests: built-in
`probability` reducers and `cashflow_views`. The legacy surfaces keep
working through adapters until the replacement meets its gates, and are
then retired through Q7. Custom reducers need a supported route before
their public name goes.

**Milestone names.** Q1 is the canonical form of C7. M4.1 and Q5 are the
same work and complete C10's compiled plan. M1 generalizes C1–C6 (3.6);
M3 is C9's cost model.

## Completed checks and measurements

### Compiler correctness

**Completed on the working tree after `eecccb8`.** The public
[regression](../../tests/test_pointwise_compiler.py) exercises a constant
rate alongside a computed rate and a payment. Both precisions agree with
ordinary execution on the adjacent representable values and at 0.5 and 1.
Only a direct axis binding reaches the nested comparison as a coordinate.
The scaled argument uses exact samples. Tracing and regional and fixed
samples use the solve clock dtype. Literal outputs stay in the result and
only variables enter the final-value set. In the [final repeat](../measurements/tuning/README.md#keeping-pointwise-callbacks-without-cuts)
all three tree plans compiled on both engines. The largest selected/best
ratio over all six comparisons was 1.0055 rounded up.

The CPU suite passed 676 tests, the main CUDA suite passed 178 and
the CUDA precision suite passed 66. The 864 legacy output schemas
retained their expected hash. Pyright, Ruff and `git diff --check` passed.

The original reproduction steps follow.

1. **Preserve the original axis through nested calls.** In a CPU trace,
   [`regions`](../../src/jact/_analysis.py) reported a threshold of 1 for
   both `f(d)` and `f(2 * d)` with `f(u) = u < 1`. The latter changes at
   0.5. Replaying the original region analysis with just the literal and
   dtype fixes changed 12 of 90 probability entries in the new regression.
   The maximum absolute error was 0.06354 in both precisions.
   Fall back to pointwise evaluation unless the
   threshold is proven in the original coordinates. Compare prepared and
   ordinary values immediately below, at and above both thresholds.
2. **Handle dictionary inputs in regional preparation.** A CPU regression
   case with policy inputs wrapped in a dictionary reproduced
   `AttributeError: 'dict' object has no attribute 'dtype'` in
   [`compile_rates`](../../src/jact/_pointwise.py). Use the solve
   dtype for thresholds and fixed durations. Test the public preparation
   path in float32 and float64.
3. **Fix literal outputs in compiler analysis.** Reproduced on CPU at
   `eecccb8` with the public [32-tree workload](../measurements/tuning/tune.py)
   and `compile_plan(..., engine="jax", prepare=True)`. The model combines
   constant rates (0.25 and 0.03) with a tree-based rate. In
   [`analyze`](../../src/jact/_analysis.py),
   `finals = set(outputs.values())` attempts to hash a JAX literal and
   raises `TypeError: unhashable type: 'Literal'` before region analysis.
   Preserve constant outputs while tracking which computed variables
   are final. Add a regression test with both constant and computed rates
   and check prepared results against an ordinary solve.
4. **Repeat the held-out comparison.** Run the [tuning benchmark](../measurements/tuning/README.md)
   on JAX and forced Pallas. Check that both prepared tree candidates
   compile and agree with the reference before comparing timings. Save
   fresh results and check the existing target of at most 10% above the
   best held-out median. With `tune=True`, a failed candidate is recorded
   in `plan.tuning` and excluded, so a successful run alone cannot verify
   the fix.

### Validation and performance

The [compiler suite](../measurements/compiler/README.md) includes native
XGBoost probes for 80 fitted trees, gradient and parameter updates, and
a public valuation benchmark across eight computational structures.
[Experiment C](../measurements/streaming/README.md#final-streaming-comparison)
now includes ordinary JAX, prepared JAX and forced prepared Pallas.
All three modes matched aggregate checks and reused one executable
after recovery rates changed. Peak memory stayed nearly flat as the
portfolio grew from 100,000 to one million policies at a batch size of
8,192. The following medians cover three end-to-end streams on one RTX
A4000. Device peaks include the reference probe.

| One million policies | Median stream time | Peak device memory |
| --- | ---: | ---: |
| Ordinary JAX | 12.25 s | 39.61 MB |
| Prepared JAX | 9.20 s | 69.64 MB |
| Forced prepared Pallas | 2.21 s | 70.46 MB |

## Track progress

### Track A — runtime (A1–A5 complete)

A1. **Fast test loop (M0, Q0 test split).** Verification is too slow for
    the edit loop: the CPU suite takes about 2.2 min on four workers and
    6.5 min in one process (785 tests), and the two GPU lists another 3.5
    min, mostly XLA compilation of full 30-year, 360-step solves. Measure
    `--durations` once, shorten horizons where a test checks structure
    rather than long-run numerics, share compiled solves through
    module-scoped fixtures, trim redundant parametrizations and mark long
    workloads `slow`, so a fast CPU subset runs in under 30 s. Keep the
    full lists, the 864 schemas and CUDA-required checks for commits.

    **Progress.** Done ([measurements](../measurements/test_loop/README.md)).
    A `SLOW` table in `tests/conftest.py` marks 246 of 785 cases `slow`,
    keeping one or two parametrizations of each repeated test in the fast
    loop, and fails collection if an entry stops matching. The fast subset
    (430 run on CPU) takes 23–25 s on eight workers and 32 s on four;
    `--compile-cache=DIR` reruns it in 10.5 s. Most test time is tracing,
    lowering and XLA compilation of many small programs, so shorter
    horizons would save little; the compiled plan tests now share one
    setup. Small-Jaxpr compiler tests move to B1.

A2. **Canonical query IR (Q1).** Introduce the smallest typed IR that
    covers the current `Occupancy`, `Payments`, `Exposure` and
    `TransitionCount`, then route one legacy reducer (`StateProbability`)
    and one legacy view (`Raw` or `Total`) through it with their existing
    result adapters. Record the sampling contexts each request needs:
    expressions are shared only with equivalent bindings and contexts, and
    track B takes its contexts from here rather than building a second
    representation.

    **Progress.** Done. [`_query_ir.py`](../../src/jact/_query_ir.py) holds
    typed measures (occupancy with a minimum duration, payments with
    selection, grouping and weight, exposure, transition counts) and
    evaluations (snapshot, interval, terminal). Public and private queries
    and the legacy frontend (`StateProbability` and every cashflow view)
    lower to one `LogicalQuery`, and `_planning.bind_outputs` is now the
    only output binder: the separate view binder, payment pruning and query
    rebinding are gone. Payments over all components use the aggregate
    sources that the views use unless count or exposure measures are present,
    so equal query and view requests bind identically. A5 lowered the other
    built-in reducers.
    `SolverPlan.contexts()` records the sampling contexts of every intensity,
    payment task and output (grid, exact point, arrival, chained transfer,
    duration target, and weight clocks), and the Pallas callback trace now
    reads its contexts from it. Small binding tests run in about a second
    ([tests](../../tests/test_query_ir.py)); the 864 schemas are unchanged.
    Result-expression nodes and `explain` for normalized requests remain
    for Q4.

A3. **Queries in compiled plans (M4.1, Q5).** Bind the canonical query,
    keep fixed-shape reuse, valid padding and explicit masks, and show table and coefficient
    updates on the same executable.

    **Progress.** Done. `compile_plan` takes `occupancy`, `payments`,
    `measures` and `checkpoint_every` instead of the legacy outputs (mixing
    the two is a `TypeError`) and runs every batch through the canonical
    query; `run` returns a `QueryResult` for every policy. The executable
    now takes a valid-row mask and sums terminal payments, measures and
    views over valid rows on the device, and `run` adds these batch totals.
    [Tests](../../tests/test_compiled_plan.py) update a recovery table and
    the occupation coefficients on one executable and match fresh queries
    on JAX and forced Pallas.

A4. **Aggregate-only streaming (M4.2, Q5).** `run` moves the whole input
    tree to the device and concatenates every per-policy result. Accept an
    iterator of host batches, keep shared inputs resident, combine sums
    without retaining per-policy results, and show that peak device memory
    does not change between two portfolio sizes 10× apart at a fixed batch
    size. Gate: Experiment C, one million policies through one executable
    with portfolio present value and aggregate occupancy, compilation,
    transfer, compute and aggregation reported separately. A follow-up
    comparison of selected against no preparation is now possible with B2.

    **Progress.** Done ([measurements](../measurements/streaming/README.md)).
    Every compiled executable returns `sums`, each output summed over valid
    rows under the mask; `policy_results=False` returns only these.
    `stream(chunks, **shared)` takes host chunks, keeps shared inputs
    resident and transfers one batch at a time. Experiment C streamed one
    million income protection policies (30 years, monthly steps) through
    one executable in 12.1–12.2 s: compilation 1.1 s, compute 12.0–12.4 s,
    transfer 0.10–0.14 s, host slicing 0.18–0.19 s and aggregation 0.03 s.
    Peak device memory was 39.4 MB at both 100,000 and 1,000,000 policies.

A5. **Legacy coverage (Q2).** Lower the commonly used outputs first:
    `StateProbability`, `Raw`, `Group`, `Total`, `ByState`, `ByKind`,
    terminal views and view weights. The diagnostic outputs (`Density`,
    `DensityProbability`, `PointMass`, `MarginalComponents`, `Tail`,
    `Full`) need canonical lowering or a supported route before Q7 removes
    the legacy names.

    **Progress.** Done. The ordinary outputs were lowered in A2. Each
    diagnostic reducer is now a layout of named occupancy parts in the IR:
    the continuous marginal with tail mass, the retained density cells,
    exact points by state, and the tail's mass and duration (`Full` is
    density, points and, with compression, tail). The plan stores the bound
    parts, and `probability_requirements()`, Pallas and the physical
    planner read leaves and result paths from them instead of the output
    type; the reference reducers remain the JAX implementation of each
    layout. `Tail` keeps its legacy tree; no output is replaced by lossy
    duration bins. Custom callables are the one passthrough, on the JAX
    reference only. The 864 schemas and all output tests on CPU and forced
    Pallas are unchanged.

### Track B — general mathematical compiler

Stages are general capabilities, not workloads. Before adding any
optimization, check it against the questions in the
[principles](mathematical_compiler.md#12-implementation-approach).

B1. **Separate analysis from placement (M1 §6.1).** The analysis layer
    annotates every intermediate expression with its dependency class (all
    eight), parameter and input-leaf provenance, shape, dtype, estimated
    cost, consumers and sampling contexts, and emits candidate partitions.
    The current heuristic moves unchanged into the physical layer as the
    baseline. Seed the validation suite (§6.7) here. Gate: identical
    decisions, results and prepared bytes on current workloads.

    **Progress.** Done. [`_analysis.py`](../../src/jact/_analysis.py)
    annotates every value of a traced program (dependency class among all
    eight, parameter leaves, shape, dtype, depth, operation count, heavy and
    lookup flags, consumers, sampling contexts) and marks candidate cuts;
    it decides nothing. The unchanged heuristic is `_physical.place`, which
    reads only annotations. Gate: on 48 workload variants (disability with
    and without sharing, limits and blocks; 8 and 32 tree ensembles with
    and without grouping; the tree workload alone and with a payment; the
    grouping test's sum; each with every engine rule) the 546 placement
    records, prepared operand hashes and grid and point values are byte
    identical before and after. The [structure suite](../../tests/test_compiler_structure.py)
    starts with additive and multiplicative forms, all eight classes,
    sharing across outputs, nested programs, inseparable functions,
    contexts and cone size.

B2. **One graph per model in the solve path (§6.2).** Trace all pointwise
    functions of a model into one graph with named input leaves from the
    schema and sampling contexts from the plan, and prepare inside
    `pointwise_solver` and `compile_plan`. Gate: a public pointwise model
    with no hand wiring matches today's hand-wired automatic preparation
    within noise; legacy outputs are unchanged; table updates reuse the
    executable.

    **Progress.** Gate met for intensities and midpoint payments
    ([measurements](../measurements/pointwise/README.md#automatic-preparation-in-the-solve-b2)).
    `pointwise_solver(..., prepare=True)` and `compile_plan(...,
    prepare=True)` trace every eligible pointwise intensity and state-rate or
    transition-lump payment into one program, with all policy inputs as one
    row of named leaves and `Shared` inputs as parameters, take sampling
    domains from the plan, and replace each function by its prepared rate
    inside the solve. On the public disability models the decisions,
    prepared bytes and scratch equal the hand-wired binding; times matched
    within noise on JAX and forced Pallas (paired limited JAX: 38.43 against
    38.50 ms); new tables reuse the executable; ordinary and legacy solves are
    unchanged. Preparation stays opt-in until
    B6 decides from measured costs. Pointwise derived fields are now traced
    inline, so the income protection model is prepared without hand wiring:
    at 8,192 policies prepared JAX took 84.06 ms against 108.19 ms ordinary,
    and with its interpolation prepared it now runs on forced Pallas in
    15.70 ms ([measurements](../measurements/pointwise/README.md#derived-fields-in-the-prepared-graph)).
    Grouped and `exits` intensities keep their original slots. Scheduled
    and duration events, `Scaled` weights and query or view weights now
    participate in the same graph. The plan supplies the sampling contexts.
    `explain_query` reports the selected query's storage and preparation.
    The [event tests](../../tests/test_pointwise_compiler.py) check
    gradients, exact point clocks, time-only lookups without policy
    inputs, duration cutoffs and table updates at a fixed shape.

B3. **Numerical policy and general rewrites (§6.3).** An explicit
    floating-point policy that every rewrite respects, including the
    existing sum grouping. Decide its default here. Then general rules:
    constant folding of global expressions, grouping of associative
    operations, factorization, simplification, and exponential or product
    rewrites wherever their preconditions hold.

    **Implemented for scalar graphs.**
    [`_rewrite.py`](../../src/jact/_rewrite.py) defines `FloatPolicy`:
    exact rules always apply (interning only with equal primitives,
    operands, typed constants and parameters; constant folding of
    literal-only equations, NaN and infinity included), and reassociation
    must be permitted. **Decision:** ordinary and unprepared solves are
    strict; automatic preparation (`prepare=True`, itself opt-in) permits
    reassociation by dependency class by default, as the measured grouping
    of tree ensembles did, and `reassociate=False` keeps the written order.
    Grouping covers sums and products. Static bounds also allow shared
    factors to move outside non-cancelling sums and differences, and
    products of exponentials to share one exponential. Unknown ranges
    retain the original products. Strict rules eliminate dead expressions,
    compose broadcasts, resolve stacked scalar indexing and remove
    redundant squeezes and eligible integer and Boolean reductions.
    Parameter-only scalar calculations can run once per solve on either
    engine and remain differentiable on JAX. See the [product checks](../measurements/compiler/README.md#bounded-products).

B4. **Nested programs and non-scalar values (§6.4).**

    **Implemented in opt-in preparation.** Dependency analysis follows
    individual PyTree leaves through calls, pure conditionals and static
    scans (including fixed-bound `fori_loop`). It composes scan dependencies
    by squaring, tracking the final carry separately from the history of
    stacked outputs. Dynamic loops and custom derivatives stay opaque.

    Placement opens ordinary mixed-axis `jit` calls only when it selects
    an internal cut. Calls already prepared as a whole keep their boundary.
    Branches and scans retain their control flow and can supply independent
    outputs. JAX can prepare global and per-policy arrays. Sampled tables
    and Pallas kernel inputs for prepared values remain scalar per sample.
    Structure and solve tests cover carry replacement, zero-length and
    reverse scans, grouped leaves, nested cuts, table updates and gradients.
    The targeted CPU suite passed (100 passed, 17 skipped), as did 18
    focused CUDA checks with 64-bit mode enabled. Automatic dispatch and
    whole-plan tuning are unchanged.

B5. **Exact evaluation-domain compression (§6.5).**

    **Progress.** Detection done. `_analysis.regions` finds values that
    depend on an axis only through comparisons of that axis with operands
    independent of it (literals, parameters, other axes), through nested
    calls and NaN tests, and records the thresholds; such a value is exact
    when evaluated once per region. In the 32-tree fixture all 9 prepared
    duration cuts are regional, with 3 distinct split thresholds among
    them, so the 106 MB of exact-point arrays (8,192 policies by 360 steps
    each) could become at most 7 values per cut. Region evaluation is now
    done too: a regional duration cut with constant or parameter thresholds
    stores its sorted thresholds and one value per interval and per
    threshold, and an exact point counts the thresholds below its duration,
    on JAX and in the Pallas kernel. Exact at and around every threshold.
    Remaining capabilities measured, not built ([thresholds](../measurements/compiler/README.md#thresholds-that-depend-on-the-policy)):
    on the income protection workload a per-policy deferred period cost at
    most 0.6%, and evaluating the coverage time threshold at most 1.3%,
    which bounds any saving from time regions. Both stay in the loop until
    a workload with an expensive regional value exceeds the 10% threshold.

B6. **Physical decisions from measured costs (M3).** Per backend, decide
    whether to prepare or recompute each candidate, starting with the
    duration-dependent candidates that hold 106 of 118 MB in the 32-tree
    fixture. Widen automatic dispatch only where measurements support it.

    **Progress.** First decision made from measurements
    ([trees](../measurements/trees/README.md#duration-splits-evaluated-by-region-b5-b6)):
    regional duration cuts are evaluated by region rather than stored per
    policy and step. At 32 trees and 8,192 policies prepared storage fell
    from 118.01 to 11.84 MB, the grouped Pallas solve was unchanged (15.52
    against 15.91 ms) and grouped preparation on JAX now matches ordinary
    JAX (88.98 against 88.41 ms). One cut per tree on Pallas first regressed
    (23.74 to 27.33 ms); sharing threshold arrays, counted once per point,
    brought it to 25.00 ms (23.50–26.47), overlapping the original range.
    Bounded selective tuning is in place: `compile_plan(..., tune=True)`
    compiles no preparation and preparation under each placement rule,
    rejects candidates that fail or differ, times the rest on the first
    batch, keeps the fastest and caches it by structural key. On held-out
    income protection and disability batches, selections were within 1%
    of the fastest viable candidate ([measurements](../measurements/tuning/README.md)).
    Both prepared candidates initially failed on the public 32-tree model.
    After the [correctness fixes](#compiler-correctness), ordinary JAX
    won by over 56 ms in the first comparison. Retaining pointwise
    callbacks without cuts brought the JAX-rule median to 87.86 ms
    against 88.61 ms ordinary on JAX, and 14.77 ms against 15.68 ms
    ordinary on Pallas.

Extend the [permanent suite](#validation-and-performance) at each stage
with small tests for all eight dependency classes and sharing across
transitions and payments.

### Later

Persistent-kernel limits (M2), narrowed for one GPU with serial timings.
The sweep of states, steps, predictor width, batch size, cashflow
components and float64 is done ([report](../measurements/kernel_limits/README.md)).
In float32 forced Pallas stayed at least 2.2× faster up to eight
duration-resolved states, sixteen separate components and width 32, at
every measured step count (120–1,440) and batch size (256–32,768). It lost
at sixteen states (0.89×) and thirty-two components (0.68×). In float64 on
this GPU it was at most 3.1× faster and often slower. The static register
estimate did not predict the crossover across axes. Warps, tree
ensembles and interacting combinations are covered above. Hardware
counter measurements are deferred.

Deferred: native CPU code (M5), Mosaic and multi-GPU (M6),
new query algorithms (M7); a prepared-value cache keyed on parameter
identity; promoting `jact.experimental` names to the stable surface (a
release decision); and a model calibrated to real product data (no data
is available; the [income protection model](../../tests/product_workload.py)
has a real product's structure with illustrative parameters).

## Parallel and deferred tracks

- **Multi-GPU (hardware-dependent).** On a host with at least two GPUs,
  run the native [sharding suite](../../tests/test_pallas_sharding.py),
  then compare one GPU and all devices at the same uneven batch size.
  Check per-policy order, padding and terminal axes against JAX before
  timing, and separate device-resident execution from host transfers.
- **Differentiation.** Keep JAX as the reference. After rematerialization
  the fitting benchmark's three updates took 28.25 ms for the hybrid and
  29.30 ms for JAX, so native derivative kernels are not yet justified.
- **CPU.** Sharing fields cut the nine-state CPU combined median from
  1,054 to 459 ms. The [first block comparison](../measurements/cpu_blocks/README.md)
  found gains on two prepared workloads. CPU scaling remains open.
- **Mosaic GPU.** Start only after Phase 3 stabilizes the numerical IR.
  Compare against the frozen Triton baseline.

## Environment and verification

Use the isolated Python 3.12 environment. The system Python has
mismatched JAX plugins. If the RAM-backed environment has disappeared,
recreate it with the commented commands. The pinned install does not
fit on the root filesystem. Only regenerating the XGBoost fixture needs
`xgboost-cpu==3.4.1`.

```bash
# python3.12 -m venv --without-pip /dev/shm/jact
# TMPDIR=/dev/shm python3.12 -m pip --python /dev/shm/jact install --no-cache-dir -r .github/cuda/0.7.2.txt typing_extensions pytest-xdist
export PATH=/dev/shm/jact/bin:$PATH PYTHONPATH=src JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0
out=notes/measurements/queries
```

During edits run the fast loop; it skips the cases marked `slow`
([details](../measurements/test_loop/README.md)).

```bash
JAX_PLATFORMS=cpu python -m pytest -q -n auto -m "not slow" --compile-cache=/dev/shm/jact-xla-cache
```

Run the regression suites after every change. Parallel workers
(pytest-xdist) bring each list to about two minutes; they are for
correctness only. Keep timing runs serial.

```bash
JAX_PLATFORMS=cpu python -m pytest -q -n 4  # pytest-xdist; one process takes 5+ min
python -m pytest -q -n 3 --require-cuda tests/test_tree_queries.py tests/test_queries.py tests/test_pallas_valuation.py tests/test_pallas_sharding.py tests/test_pointwise_compiler.py tests/test_pointwise_contract.py tests/test_pointwise_equivalence.py tests/test_compiled_plan.py tests/test_public_queries.py tests/test_pallas_payments.py -k 'not test_shared_gradients'
JAX_ENABLE_X64=1 python -m pytest -q -n 3 --require-cuda tests/test_pointwise_contract.py tests/test_pointwise_equivalence.py tests/test_gpu_precision.py tests/test_pallas_payments.py
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=3 python -m pytest -q tests/test_pallas_sharding.py
JAX_PLATFORMS=cpu python notes/measurements/output_planning/*/schemas.py | sha256sum  # a0ddc067…
pyright --pythonpath /dev/shm/jact/bin/python
ruff check src tests benchmarks/benchmark_disability.py benchmarks/benchmark_query_scale.py benchmarks/benchmark_pointwise.py tools/fit_tree_fixture.py notes/measurements/queries notes/measurements/trees
git diff --check
```

Reproduce measurements into fresh files. Keep GPU timings serial and
report ranges as well as medians. Use the [paired comparison](../measurements/queries/paired.py)
before attributing timing differences between runs to a change.

```bash
python benchmarks/benchmark_pointwise.py --batches 8192 1025
JAX_ENABLE_X64=1 python benchmarks/benchmark_pointwise.py --batches 1025
python notes/measurements/trees/ensemble.py
python benchmarks/benchmark_query_scale.py
JAX_PLATFORMS=cpu python benchmarks/benchmark_query_scale.py --cpu
python benchmarks/benchmark_gpu_fitting.py --batch 1025 --repeats 10
python benchmarks/benchmark_kernel_limits.py --batch 8192 > notes/measurements/kernel_limits/sweep-new.jsonl
PYTHONPATH=src:benchmarks:. python "$out/tree_cost.py"
for precision in 0 1; do
    PYTHONPATH=benchmarks:src JAX_ENABLE_X64=$precision python "$out/paired.py"
done
export PYTHONPATH=src:benchmarks:notes/measurements/queries:.
python "$out/occupancy_schedules.py" > "$out/schedules-new.jsonl"
python "$out/checkpoint_groups.py" > "$out/checkpoint-groups-new.jsonl"
python "$out/storage_windows.py" > "$out/storage-windows-new.jsonl"
python "$out/legacy_parity.py" > "$out/legacy-parity-new.jsonl"
python "$out/record_gradients.py" > "$out/record-gradients-new.jsonl"
```

**Measurement rules.**

- Use JAX 0.7.2 on CUDA 12 with the pinned packages. Force
  `engine="pallas"` for GPU comparisons because `auto` selects JAX
  outside the measured envelope.
- Compare ordinary JAX, manually prepared and automatically prepared
  execution on both engines. Check occupancy and present value before
  timing.
- Change tables at a fixed shape and verify updated results on the same
  executable. Compare JAX gradients for features, initial durations and
  tables.
- Retain the 8,192-policy float32 comparison and the 1,025-policy float32
  and float64 controls. Save source revision and hashes, environment,
  raw timings, sample counts, preparation bytes, allocator peak and
  numerical errors. Separate compilation, cold execution and preparation
  from warm end-to-end time.
- Recheck disability and asymmetric profiles against the
  [historical baseline](../reflections/gpu_stabilization.md). Report
  regressions and variability alongside speedups.
- Preserve same-step arrivals and transfers, left-endpoint events and
  midpoint rates. Reduce inside the loops and reset only streamed totals
  at recording boundaries.

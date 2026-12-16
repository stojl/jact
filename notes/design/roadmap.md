# Jact development roadmap

**16 December 2026 · Baseline `0af6ff5` on `perf/gpu-solver-throughput`**

This roadmap follows the three phases of the [compiler architecture](jact_compiler_architecture.md#12-development-roadmap).
Phase 1 is closed with the limitations listed below. Phase 2 is the active
phase. Phase 3 milestones C1–C6 already exist as private code on the
Phase 1 execution path. The remaining Phase 3 milestones follow Phase 2,
except for the minimal compiled plan, which starts as soon as Phase 2
defines an input schema.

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
| 2. Pointwise mathematical formulations | **Implemented, opt-in** in `jact.experimental`; one open performance gap |
| 3. Jact compiler | C1–C6 private; C7 public in `jact.experimental`; C8 adds field pruning and byte checks; C9 tree measurements done, cost model not started; general mathematical compiler private and wired by hand ([3.6](#36-general-mathematical-compiler)); C10 minimal plan and fixed-size batching done, bounded streaming next, prepared-value cache not started |

Progress notes below each section record what was done on 15 December
2026 after `c63b973`.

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

### Phase 3 work already in place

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
evaluate it. The current opt-in [`pointwise_solver`](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
promises locality but still takes array-aware callbacks. Its own example
writes `age[:, None]`.

**Decisions needed before public syntax.**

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
   same functions on scalars. The private preparation compiler accepts
   them, but no solve calls it yet ([3.6](#36-general-mathematical-compiler)).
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

Follow this order. The minimal compiled plan comes first because the
architecture requires plan boundaries before the cost optimizer.

### 3.1 Minimal compiled plan (start of C10)

Start once Phase 2 defines the input schema. Compile a plan from a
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

Promote the [private query binder](../../src/jact/_queries.py) only
after these decisions:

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
Pallas. Composition and nonlinear results are not started.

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

- Measure larger ensembles, leaf updates at fixed topology, and grouping
  trees with identical dependencies against preparing each tree.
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
consumers and bytes through `Decision.preparation`. Remaining: in this
fixture, duration-dependent candidates inside joint expressions are still
prepared one per exact-point array (106 of 118 MB); measured costs, not the
heuristic, should decide whether to recompute them. Automatic dispatch is
unchanged.

### 3.5 Reuse across solves (rest of C10)

Cache prepared values separately from executables, keyed on parameter
identity. Invalidate only the values that depend on a changed parameter.
Stream large portfolios through a session and keep shared data resident
on the device. Combine sufficient statistics across batches before any
nonlinear result.

**Progress.** The compiled plan runs batches through one executable,
transfers inputs once per run and sums terminal totals before any
nonlinear result. This is batching, not bounded streaming: `run` moves
the whole input tree to the device and concatenates every per-policy
result, so device memory grows with the portfolio (next step A4). A
cache of prepared values keyed on parameter identity is not built: none of the current workloads has an expensive
parameter-only expression, and XLA already hoists loop invariants within
a batch. Build it with the first workload that needs it, for example a
table derived from fitted parameters.

### 3.6 General mathematical compiler

The compiler must discover computational structure in traced graphs,
independently of the statistical model family, as set out in the
[principles](mathematical_compiler.md). The detailed stages are M1 in the
[compiler implementation plan](jact_compiler_implementation_plan.md#6-m1--generalize-mathematical-compilation).

**Current state.** The private preparation compiler
([`_pointwise.py`](../../src/jact/_pointwise.py)) is a general foundation
in places, but no solve calls it: benchmarks and tests bind
`compile_rates` by hand, building each sampling domain and passing only
`features` and `tables`.

| Principle | In place | Missing |
| --- | --- | --- |
| Computation graphs | Several callbacks traced into one Jaxpr; dependencies and consumers for every variable | Shape, cost and sampling domain as properties of each expression |
| Dependency classes | Transitive dependencies on time, duration, policy row and each parameter leaf | Individual policy input leaves; only P, PT and D can be prepared, not global, T, TD, PD or PTD |
| Subexpression extraction | Slicing of any subexpression with explicit boundaries | Non-scalar and multi-output intermediates |
| Algebraic rewrites | Interning of identical pure equations; dependency grouping of any scalar sum | Constant folding of global expressions, factorization, broadcast and reduction simplification; a floating-point policy (sums are regrouped unconditionally) |
| Nested programs | Primitive names read inside nested programs | Analysis inside `jit`, `cond`, `scan` and `while`, which are opaque |
| Model-wide sharing | Within one hand-wired `compile_rates` call | Across a model's intensities, payments, derived fields, events and weights |
| Evaluation domains | None | Exact compression over regions where an expression is constant |
| Sampling awareness | Midpoint grid, exact points, arrivals, chained transfers | Left-endpoint event clocks, duration targets, weights |
| Analysis and execution | None | `Expressions.placements` discovers candidates and decides with a heuristic in one step |
| Validation | Disability, tree, nine-state and income protection workloads | A suite organized by computational structure |

## Next steps

Agreed on 16 December 2026 at `b7467a3`. The previous next steps are
closed: the ordinary-JAX gap is attributed (Phase 2 step 7), grouping by
dependency and prepared float64 trees on Pallas are done (3.4 and Phase 1
limitations), and the XLA CPU crash was dropped after two clean runs.
The detailed steps and gates are in the [compiler implementation
plan](jact_compiler_implementation_plan.md) and the [query migration
roadmap](jact_query_migration_roadmap.md), and the [mathematical compiler
principles](mathematical_compiler.md) govern the compiler track; this
section fixes their order. Work runs in two tracks. Track A has priority;
track B starts once A2 has settled the shared representation.

**Decision.** Queries replace the old-style output requests: built-in
`probability` reducers and `cashflow_views`. The legacy surfaces keep
working through adapters until the replacement meets its gates, and are
then retired through Q7. Custom reducers need a supported route before
their public name goes.

**Milestone names.** Q1 is the canonical form of C7. M4.1 and Q5 are the
same work and complete C10's compiled plan. M1 generalizes C1–C6 (3.6);
M3 is C9's cost model.

### Track A — runtime

A1. **Fast test loop (M0, Q0 test split).** Verification is too slow for
    the edit loop: the CPU suite takes about 2.2 min on four workers and
    6.5 min in one process (785 tests), and the two GPU lists another 3.5
    min, mostly XLA compilation of full 30-year, 360-step solves. Measure
    `--durations` once, shorten horizons where a test checks structure
    rather than long-run numerics, share compiled solves through
    module-scoped fixtures, trim redundant parametrizations and mark long
    workloads `slow`, so a fast CPU subset runs in under 30 s. Keep the
    full lists, the 864 schemas and CUDA-required checks for commits.

A2. **Canonical query IR (Q1).** Introduce the smallest typed IR that
    covers the current `Occupancy`, `Payments`, `Exposure` and
    `TransitionCount`, then route one legacy reducer (`StateProbability`)
    and one legacy view (`Raw` or `Total`) through it with their existing
    result adapters. Record the sampling contexts each request needs:
    expressions are shared only with equivalent bindings and contexts, and
    track B takes its contexts from here rather than building a second
    representation.

A3. **Queries in compiled plans (M4.1, Q5).** `compile_plan` takes only
    legacy outputs. Bind the canonical query, keep fixed-shape reuse,
    valid padding and explicit masks, and show table and coefficient
    updates on the same executable.

A4. **Aggregate-only streaming (M4.2, Q5).** `run` moves the whole input
    tree to the device and concatenates every per-policy result. Accept an
    iterator of host batches, keep shared inputs resident, combine sums
    without retaining per-policy results, and show that peak device memory
    does not change between two portfolio sizes 10× apart at a fixed batch
    size. Gate: Experiment C, one million policies through one executable
    with portfolio present value and aggregate occupancy, compilation,
    transfer, compute and aggregation reported separately. Ratios of
    portfolio sums (Q4) follow once the sums exist; the comparison of
    selected against no preparation waits for B2.

A5. **Legacy coverage (Q2).** Lower the commonly used outputs first:
    `StateProbability`, `Raw`, `Group`, `Total`, `ByState`, `ByKind`,
    terminal views and view weights. The diagnostic outputs (`Density`,
    `DensityProbability`, `PointMass`, `MarginalComponents`, `Tail`,
    `Full`) need canonical lowering or a supported route before Q7 removes
    the legacy names.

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

B2. **One graph per model in the solve path (§6.2).** Trace all pointwise
    functions of a model into one graph with named input leaves from the
    schema and sampling contexts from the plan, and prepare inside
    `pointwise_solver` and `compile_plan`. Gate: a public pointwise model
    with no hand wiring matches today's hand-wired automatic preparation
    within noise; legacy outputs are unchanged; table updates reuse the
    executable.

B3. **Numerical policy and general rewrites (§6.3).** An explicit
    floating-point policy that every rewrite respects, including the
    existing sum grouping. Decide its default here. Then general rules:
    constant folding of global expressions, grouping of associative
    operations, factorization, simplification, and exponential or product
    rewrites wherever their preconditions hold.

B4. **Nested programs and non-scalar values (§6.4).**

B5. **Exact evaluation-domain compression (§6.5).**

B6. **Physical decisions from measured costs (M3).** Per backend, decide
    whether to prepare or recompute each candidate, starting with the
    duration-dependent candidates that hold 106 of 118 MB in the 32-tree
    fixture. Widen automatic dispatch only where measurements support it.

The validation suite (§6.7) grows at every stage: additive and
multiplicative expressions, nonlinear compositions, nested mixtures, all
eight dependency classes, sharing across transitions and payments,
tables and splines, independently fitted tree ensembles, neural networks,
inseparable joint functions, and cases where preparation loses or no
decomposition exists. Fitting its models is mostly CPU work and can start
alongside track A.

### Later

Persistent-kernel limits (M2), narrowed for one GPU with serial timings:
sweep recurrent states, steps and model size on suite workloads first;
warps, predictor width and cashflow components later.

Deferred: the payment-definition redesign (Q3; its working name collides
with the experimental `Payments` query and it blocks none of the steps
above); composition beyond linear sums (Q4) and query-driven optimization
(Q6) until A4 is done; CPU planning (M5), Mosaic and multi-GPU (M6),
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
  1,054 to 459 ms. Compare cache-sized policy blocks on more models before
  considering a native CPU backend.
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
# TMPDIR=/dev/shm python3.12 -m pip --python /dev/shm/jact install --no-cache-dir -r .github/cuda/0.7.2.txt typing_extensions
export PATH=/dev/shm/jact/bin:$PATH PYTHONPATH=src JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0
out=notes/measurements/queries
```

Run the regression suites after every change. Parallel workers
(pytest-xdist) bring each list to about two minutes; they are for
correctness only. Keep timing runs serial.

```bash
JAX_PLATFORMS=cpu python -m pytest -q -n 4  # pytest-xdist; one process takes 5+ min
python -m pytest -q -n 3 --require-cuda tests/test_tree_queries.py tests/test_queries.py tests/test_pallas_valuation.py tests/test_pallas_sharding.py tests/test_pointwise_compiler.py tests/test_pointwise_contract.py tests/test_pointwise_equivalence.py tests/test_compiled_plan.py tests/test_public_queries.py -k 'not test_shared_gradients'
JAX_ENABLE_X64=1 python -m pytest -q -n 3 --require-cuda tests/test_pointwise_contract.py tests/test_pointwise_equivalence.py tests/test_gpu_precision.py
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
PYTHONPATH=src:benchmarks:. python "$out/tree_cost.py"
for precision in 0 1; do
    PYTHONPATH=benchmarks:src JAX_ENABLE_X64=$precision python "$out/paired.py"
done
export PYTHONPATH=src:benchmarks:notes/measurements/queries:.
python "$out/occupancy_schedules.py" > "$out/schedules-new.jsonl"
python "$out/checkpoint_groups.py" > "$out/checkpoint-groups-new.jsonl"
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

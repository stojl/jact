# Jact development roadmap

**15 December 2026 · Baseline `0af6ff5` on `perf/gpu-solver-throughput`**

This roadmap follows the three phases of the [compiler architecture](jact_compiler_architecture.md#12-development-roadmap).
Phase 1 is closed with the limitations listed below. Phase 2 is the active
phase. Phase 3 milestones C1–C6 already exist as private code on the
Phase 1 execution path. The remaining Phase 3 milestones follow Phase 2,
except for the minimal compiled plan, which starts as soon as Phase 2
defines an input schema.

## Status

| Phase | Status |
| --- | --- |
| 1. Complete the Triton implementation | Closed with limitations |
| 2. Pointwise mathematical formulations | **Active** |
| 3. Jact compiler | C1–C6 private, C7–C8 partial and private, C9 early, C10 not started |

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
Medians include preparation and dispatch.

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

### Phase 3 work already in place

| Milestone | Evidence |
| --- | --- |
| C1 Tracing | The [callback trace](../../src/jact/_callback_trace.py) and [pointwise compiler](../../src/jact/_pointwise.py) serve JAX and Pallas. |
| C2 Dependency analysis | All 66 disability rows changed value on the same executable after a table update ([results](../measurements/queries/results.jsonl)). |
| C3–C5 Preparation in persistent kernels | Automatic Pallas came within 0.4% of manual preparation. |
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

### 3.3 Query-driven numerical planning (C8)

Let the requested measures choose state storage, sampling and
accumulators jointly with the dynamics. Extend pruning beyond payment
tasks to states and fields that no requested measure needs. Check output
bytes and scratch against the requirements and avoid dense histories.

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

### 3.5 Reuse across solves (rest of C10)

Cache prepared values separately from executables, keyed on parameter
identity. Invalidate only the values that depend on a changed parameter.
Stream large portfolios through a session and keep shared data resident
on the device. Combine sufficient statistics across batches before any
nonlinear result.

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

Run the regression suites after every change.

```bash
JAX_PLATFORMS=cpu python -m pytest -q
python -m pytest -q --require-cuda tests/test_tree_queries.py tests/test_queries.py tests/test_pallas_valuation.py tests/test_pallas_sharding.py tests/test_pointwise_compiler.py -k 'not test_shared_gradients'
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=3 python -m pytest -q tests/test_pallas_sharding.py
JAX_PLATFORMS=cpu python notes/measurements/output_planning/*/schemas.py | sha256sum  # a0ddc067…
pyright --pythonpath /dev/shm/jact/bin/python
ruff check src tests benchmarks/benchmark_disability.py benchmarks/benchmark_query_scale.py tools/fit_tree_fixture.py notes/measurements/queries
git diff --check
```

Reproduce measurements into fresh files. Keep GPU timings serial and
report ranges as well as medians. Use the [paired comparison](../measurements/queries/paired.py)
before attributing timing differences between runs to a change.

```bash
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

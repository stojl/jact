# Jact development roadmap

**December 2026 · Baseline `c3ca008` on `perf/gpu-solver-throughput`**

Stabilize the opt-in GPU forward solver first. Next, make the existing
probability reducers and cashflow views describe the contributions they
need. Use that information to avoid unnecessary work in both engines
before designing a public query API.

This document sets delivery order across the [architecture vision](jact_architecture_vision.md),
[query design](declarative_query_design.md) and [GPU execution plan](gpu_execution_plan.md).
The [execution checklist](execution_roadmap.md) retains the detailed engineering
tasks and evidence. The [API specification](../../docs/api_spec.md) remains
the public contract.

| Order | Milestone | Evidence needed to move on |
|---|---|---|
| 1 · Verified | Stabilize single-GPU forward execution | Installed wheels pass on both supported CUDA stacks and the exact source has a reproducible performance baseline. |
| 2 · In progress | Plan existing outputs and numerical contributions privately | Both engines consume the same requirements and reproduce existing results without changing call sites. |
| 3 | Eliminate unused payment work | Selecting a subset demonstrably reduces work while preserving dynamics, validation and results. |
| 4 | Add explicit pointwise functions and dependency-aware evaluation | Equivalent scalar and vectorized models agree, and measured reuse justifies specialization. |
| 5 | Introduce actuarial queries incrementally | One recurrent disability valuation answers several questions on independent schedules and reconciles with reference solves. |

## 1. Stabilize the GPU forward solver

**Ready for Phase 2.** The [stabilization report](../reflections/gpu_stabilization.md)
qualifies `c3ca008` on one RTX A4000 after the resource, sharding and
batching changes. It supersedes the [earlier runs](../reflections/callback_execution.md#validation-handoff)
for this milestone. Both repeats on both stacks cleared the targets.
The lowest resident speedups over ordinary JAX were 6.11× for probability
and 4.16× for combined solves. Automatic dispatch is unchanged.

- [x] Run the [CPU suites and installed-wheel typing](../../.github/workflows/ci.yml)
  on Python 3.10 and 3.12. Run Pyright and Ruff on Python 3.12.
  Check the distribution against the [release checklist](../../RELEASING.md).
- [x] Run the [installed-wheel CUDA matrix](../../.github/workflows/cuda.yml)
  on matching JAX, jaxlib, plugin and PJRT versions 0.4.38 and 0.7.2 with
  CUDA 12. Require forced Pallas execution, separate x64 checks, and tests
  of explicit rejection and whole-solve JAX fallback.
- [x] Repeat the [benchmarks](../../tools/benchmark_cuda.sh) in fresh
  processes. Retain revision, source hashes, environment and raw results.
  Verify every leaf before timing. Include compilation, first call, warmed
  median and p95, peak memory, transfers, assembly and break-even calls.
- [x] Publish the supported combinations, regressions and gaps alongside
  the new results. Investigate any missed [performance targets](gpu_execution_plan.md#proposed-acceptance-gates)
  before accepting the baseline.

For 8,192 policies over 360 monthly steps on the A4000, retain the targets
of **3×** over ordinary JAX for probability and **2×** for combined solves
on both disability and asymmetric profiles. Also compare with the fastest
eligible JAX variant. Keep automatic dispatch unchanged during stabilization.
Widen it only after repeated runs show at least a 20% advantage over the
best eligible alternative on the proposed workload.

Physical multi-GPU scaling, calibrated spill estimates and accelerated
derivatives remain separate investigations. Completing them is unnecessary
for the single-GPU milestone.

## 2. Plan existing outputs and contributions privately

Start with the current `model.solve` signature, recording interval and
`ModelResult`. Extend [SolverPlan](../../src/jact/_planning.py) and the
[payment specifications](../../src/jact/_cashflow_ir.py) in small changes.
Keep ordinary JAX as the numerical and differentiation reference.

### First three changes

**13 December 2026.** The [paired valuation](../../tests/test_pallas_valuation.py)
captures the current behavior with full history and compression. The
[private output requirements](../../src/jact/_planning.py) now describe the
source, weight, recording interval, path and axes behind the existing leaf
schemas. All 864 [schema comparisons](../measurements/output_planning/c3ca008-20261213T215200Z/)
matched the Phase 1 wheel. Numerical execution and dispatch are unchanged.
Next, bind contributions in step 3. Complete the full validation and profile
reruns before closing Phase 2.

1. **Capture existing behavior.** Add paired tests for a recurrent disability
   model with exact initial durations, a shared payment core, mixed events,
   streamed benefits and a discounted terminal total. Cover omitted, empty
   and disabled outputs, zero-valued groups and custom probability reducers.
2. **Normalize output requests.** Describe each built-in probability reducer
   and cashflow view with immutable requirements for source, selection,
   grouping, weights, emission schedule, output path and axes. Keep arbitrary
   reducers opaque and preserve their full JAX context. Compare the resulting
   schemas with the existing leaf descriptions before changing execution.
3. **Bind numerical contributions.** Connect those requests to the existing
   [sampling contexts](../../src/jact/_sampling.py) and recurrence. Identify
   required payment tasks, exact points, duration information and accumulator
   lifetimes before [storage selection](../../src/jact/_physical.py). Let
   JAX and Pallas fuse reductions into their loops without materializing a
   table of contributions per cell.

| Requested quantity | Numerical rule to preserve |
|---|---|
| Occupancy | Snapshot including time zero, with continuous mass, exact points and any requested tail. |
| State rates | Midpoint exposure including same-step arrivals. |
| Transition lumps | Actual competing-risk transfers including point masses and chained exits, attributed to the source state. |
| Scheduled and duration events | Pre-transition occupancy at the left endpoint, with existing snapping, crossing and horizon rules. |
| Weighted streams and totals | Weight each contribution at its own clock before accumulation. Reset only streamed totals at recording boundaries. |

**Exit check.** Compare all seven built-in reducers, all views and their
supported combinations on JAX and forced Pallas. Preserve validation errors,
state order, keys, shapes, dtypes, numerical tolerances, JIT reuse and JAX
gradients. Test custom reducers and transformed automatic calls on JAX.
Recheck the milestone 1 profiles for regressions. Leave pruning disabled
until equivalence is established.

## 3. Prove that selection removes work

Today [solve preparation](../../src/jact/_planning.py) builds state rows
from all reachable payment components before binding the views. A duration
event excluded by a view can therefore force retained duration cells.

For the first test, let active policies pay a premium and transition into
an absorbing retired state. Declare a one-time benefit after one year in
retirement. Request only `Raw("premium")` with marginal probabilities and
compare against a declaration containing just the premium. Then include the
benefit and verify that it pays on the correct duration crossing.

- [ ] Validate the declaration and views, then identify the selected tasks
  and their shared dependencies before choosing storage and lowering callbacks.
  Preserve all hazards and reachable paths that drive the process.
- [ ] Verify that the omitted event requires no execution task and the state
  can use marginal storage. Selecting the event must restore its grid and
  payment. Check that remaining consumers still share each compatible core.
- [ ] Show the decision in plan diagnostics and measure compilation, memory
  and end-to-end execution against the unpruned plan. Check that adding a
  view leaves existing outputs unchanged within tolerance.

Keep fields visible to arbitrary callbacks when dependencies are uncertain.
Preserve existing validation separately from deciding which tasks execute.

## 4. Introduce explicit pointwise functions

The [experimental factory](../../docs/api_spec.md#experimental-pointwise-gpu-solver)
already asks callers to promise locality for vectorized callbacks. Introduce
scalar coordinates and one policy's input structure through a separate,
explicit binding mode. Preserve general callbacks and their logical context.

Distinguish policy axes from shared runtime parameters. Pair each policy
with its own exact duration. Extend the [field graph](../../src/jact/_derived.py)
to track transitive dependencies on policy, time and duration. Reuse values
only across compatible clocks, cutoffs and sampling contexts.

**Exit check.** Compare equivalent definitions on JAX and supported forced
Pallas cases, including structured inputs, uneven batches and changing
parameters. Check JAX gradients and trace reuse. Enable each optimization
only where measurements show a benefit over the best eligible implementation.

## 5. Deliver the first public queries

First expose the proven subset of occupancy and payment reductions. Then
add exposure, transition counts, independent schedules and duration filters
one at a time. Use the same private plan for existing and new calls.

Use one recurrent disability valuation as the acceptance case. Each result
must reconcile with a separate reference solve at the matching resolution.

| Requested result | Reference |
|---|---|
| Annual state occupancy | `StateProbability()` sampled annually |
| Monthly benefits | A monthly component or group view |
| Discounted liability | A terminal view with identical contribution-time weights |
| Expected disability entries | A unit `TransitionLump` on the incidence edge, including repeat entries |
| Healthy exposure | A unit `StateRate` while healthy |
| Disability lasting at least two years | A duration-aware JAX reducer including exact points on an uncompressed grid |

Prefer model-time schedules aligned to solver steps. Specify time zero,
interval boundaries, horizon events, axes and group domains before exposing
syntax. Reject duration filters when compression has discarded information
needed for an exact answer. Keep legacy recording and result conventions.
Choose an entry point that preserves existing covariate names. Update the
API specification, typing, examples and diagnostics with each public addition.

## Independent work and deferred decisions

- **GPU resources, scale and fitting.** Track [F2–F7](execution_roadmap.md#6-precision-scale-and-transformations)
  independently. Verify uneven shards on physical GPUs, calibrate memory
  estimates and measure the hybrid fitting experiment before considering
  native derivative kernels. Report fallback, hybrid and native execution separately.
- **Multicore CPU.** Reuse the shared plan and follow the [CPU experiments](gpu_execution_plan.md#multicore-cpu-track)
  when scheduled. Measure sharding and blocking end to end before changing defaults.
- **Deferred.** The XGBoost example and a general predictor protocol have
  no scheduled milestone. Broader numerical methods such as reserves,
  first-passage probabilities and higher moments require their own designs.

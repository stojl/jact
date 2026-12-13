# Jact execution architecture and feature parity roadmap

Follow the [Jact development roadmap](roadmap.md) for delivery order.
Stabilize single-GPU execution first, then begin private query and
contribution planning. This checklist tracks execution coverage and
evidence. F2–F7 can proceed independently of query planning.

The [callback and scale report](../reflections/callback_execution.md) covers
shared sampling, fitted inference, precision and the new resource checks.
The [forward execution report](../reflections/forward_execution.md) covers
the shared plan, GPU CI, streams, attribution, events, built-in probability
outputs and independent limits. Custom reducers and transformed auto calls
still use whole-solve JAX. The snapshot experiment is benchmark-only.

This is the follow-up to the [execution plan](gpu_execution_plan.md). The
[API specification](../../docs/api_spec.md) defines parity. The
[GPU measurements](../reflections/generated_gpu_solver.md) describe the
starting point. Open boxes include partial work. Keep ordinary `model.solve`
available throughout. The CPU track is included for completeness and deferred
until after the GPU work.

## What counts as complete

Track three answers for every feature and combination in the test matrix.

1. **API parity.** Can a caller use the same model, solve arguments and result
   consumers, with the same validation, numerical meaning and transformations?
   Record when this requires the whole JAX solve.
2. **Accelerated coverage.** Can the requested engine actually execute the
   feature? Prove native Pallas execution with a forced engine test. Record
   mixed JAX and Pallas execution separately as hybrid. A successful fallback
   leaves native coverage open.
3. **Automatic selection.** Does this configuration reliably beat the fastest
   eligible alternative on the specified hardware? Keep correct but unmeasured
   implementations available explicitly. Promote each workload independently.

The locality promise applies to intensities, derived fields, payments and
weights. Arbitrary JAX code can observe other policies or duration cells.
Such callbacks need a full logical evaluation context. Keep them on general
JAX unless an equivalent full-context implementation is demonstrated.
A custom probability reducer has a separate contract and may inspect all
solver state. Never silently reinterpret either contract to claim parity.

## Starting inventory before A1

| Area | Original behavior | Remaining work |
|---|---|---|
| Model and execution | Shared reduction, validation, `SolverPlan`, runtime inputs and `ModelResult` formatting | Share state, sampling, payment and recording decisions across engines |
| GPU | Persistent stages, exact initial points, compact states, competing exits, chained transfers, forward JIT | Portability, resources, precision, scale and transformations |
| Probability | `StateProbability()`, or `None` with a supported cashflow | Six other built-ins, no-output cases and custom reducers |
| Cashflows | `StateRate`, `TransitionLump`, shared cores, `Scaled`, weighted terminal `Total` views | Streams, other views, events, empty views and combinations |
| Duration | Full projection with growing cohort storage | Independent intensity, payment and probability limits, including tails |
| Callbacks | Subset of pointwise JAX, grouped hazards, structured inputs, shared fields | Broader primitive coverage, fitted wrappers, larger features, full-context execution |
| Dispatch | Opt-in `jax`, `pallas`, `auto` and `explain` | Portable capability checks and wider measured selection |
| Parallelism | Existing JAX policy sharding, one local GPU for Pallas | Explicit placement, multi-GPU and later CPU policy blocks |
| Differentiation | Ordinary JAX, including transformed auto calls | Accelerated batching, forward and reverse differentiation |

Current explicit GPU limits are matching JAX, jaxlib, CUDA plugin and PJRT
versions of 0.4.38 or 0.7.2, CUDA 12, matching float32 or float64
solver and grid dtypes and a nonempty batch. The [resource checks](../../src/jact/_gpu_resources.py)
cover index range, result and checkpoint sizes and scalar expansion of
callbacks. Estimates of register pressure and spills still need calibration.
Hardware verification covers one local GPU. Auto is narrower. It targets the measured eager JAX 0.4.38 RTX A4000 workloads
with 8,192 policies and 360 monthly steps. See
[dispatch](../../src/jact/experimental.py),
[kernel](../../src/jact/_pallas.py) and
[callback lowering](../../src/jact/_gpu_callbacks.py).

## Execution milestones

| Milestone | Work items | Demonstration |
|---|---|---|
| Portable forward solver | A1–A5, B1–B8 | Run the same model on the original and a newer GPU stack. Verify trace reuse and diagnose one rejected request. |
| Cashflow parity | C1–C6 | Reconcile a default raw stream with terminal, grouped, state and kind views across a stage boundary containing both event types. |
| Probability and limits | D1–D6 | Reconstruct occupancy from compressed `Full()`, including point masses above the cutoff. Compare every reducer with JAX. |
| Fitted models and scale | E1–E6, F1–F3 | Run a grouped fitted model with structured inputs on one GPU and an uneven multi-GPU split. Identify the execution mode and memory cost. |
| Fitting and transforms | F4–F7 | Compare a batched, differentiated loss and its gradients on repeated parameter updates. |
| Multicore execution | CPU1–CPU5, deferred | Measure the same solves with explicit workers and tuned policy blocks. |
| Release readiness | R1–R6, throughout | Publish coverage, measured eligibility and unresolved gaps for each release. |

The table groups execution work by capability. Keep a working reference
solver after each merge.

## Architecture

One public model feeds one preparation path. Engines own physical storage,
loop scheduling and code generation. All engines return the same logical
outputs for shared formatting.

```text
Model + initial distribution + declarations + solve arguments
    -> validation, reachable graph, fields and cashflow binding
    -> immutable numerical plan + runtime PyTrees
    -> capabilities, placement and execution strategy
    -> ordinary JAX | persistent GPU | hybrid | blocked JAX CPU
    -> shared output assembly, order restoration and ModelResult
```

| Responsibility | Starting location | Target boundary |
|---|---|---|
| Public entry points | [model.py](../../src/jact/model.py), [experimental.py](../../src/jact/experimental.py) | Same solve signature and inferred types. Strategy settings stay outside covariates. |
| Logical planning | [planning](../../src/jact/_planning.py), [field graph](../../src/jact/_derived.py), [cashflow specs](../../src/jact/_cashflow_ir.py) | One immutable description of what must be computed. No device-specific scheduling in it. |
| Numerical rules | [solver.py](../../src/jact/solver.py), [probability.py](../../src/jact/probability.py) | Shared pure arithmetic and indexing helpers, plus tests for equivalent engine-specific implementations. |
| Physical planning | [physical planning](../../src/jact/_physical.py), [dispatch](../../src/jact/experimental.py), [GPU compiler](../../src/jact/_gpu_callbacks.py) | An inspectable choice of execution, placement, storage, sampling contexts and memory bounds. |
| Execution and assembly | [solver.py](../../src/jact/solver.py), [Pallas](../../src/jact/_pallas.py), [result.py](../../src/jact/result.py) | Backend-specific loops and checkpoints. One definition of public keys, shapes, ordering and disabled outputs. |

## 1. Portability and a shared test suite

The [capability matrix, implementation links, test results and benchmarks](../reflections/gpu_portability.md)
cover A1–A4 on the RTX A4000. Validation on another GPU architecture remains
a separate follow-up.

- [x] **A1. Establish a capability matrix.** List each supported Python, JAX, jaxlib, CUDA plugin, driver and GPU combination. Distinguish reference-only, native, hybrid, auto-eligible and unsupported cases. Record the test and benchmark that establish each claim.
- [x] **A2. Isolate compatibility code.** Put Pallas imports, Triton compiler parameters, primitive names, nested Jaxpr handling, trace detection and transformation guards behind a small private adapter. Handle missing optional packages without importing GPU code on the ordinary path.
- [x] **A3. Port the existing kernel.** Retain the measured stack as a regression target. Validate a newer supported JAX/jaxlib pair on CUDA on the RTX A4000. Compile and execute comparisons before relaxing version checks. Give an actionable reason for incompatible combinations.
- [x] **A4. Build a reusable conformance suite.** Parameterize the existing solver tests over reference, forced Pallas, hybrid when available and auto. Assert actual execution, including when a compiled function is reused. Keep expected unsupported cases explicit. Fail GPU jobs that skip all GPU tests.
- [x] **A5. Automate the matrix.** Keep CPU-only import, install and wheel typing tests in [CI](../../.github/workflows/ci.yml). Add a real CUDA job for pull requests where available, a scheduled broader matrix and a repeatable benchmark job with retained artifacts. Separate noisy performance runs from correctness failures.

**Exit check:** The same current GPU workloads pass on both stacks. An
unsupported stack still installs, runs JAX, and explains why Pallas cannot run.

## 2. Finish the common execution architecture

Start alongside A1–A5. Land these in small changes with the ordinary solver
as the numerical reference.

- [x] **B1. Separate logical and physical plans.** Extract preparation from the large solver module. Keep `ReducedModel`, field graph, cashflow specs, requested outputs, limits and recording semantics in the logical plan. Move device choice, scan variants, stage widths, warps and blocking to physical planning.
- [x] **B2. Preserve tracing boundaries.** Keep topology, declared initial states, callback identities, time grid and output structure static. Pass policy values, scalar and captured parameters, initial masses, durations and indices as runtime operands. Count traces across value-only, shape, dtype and structural changes. Check for stale captured values and retained tracers.
- [x] **B3. Plan state storage once.** For every reduced row record incoming and outgoing edges, hazard slots, point presence and all duration consumers. Choose empty, compensated marginal, full grid or retained grid plus tail. Include source-duration lump payments, event targets, requested outputs and custom reducer visibility before collapsing any state.
- [x] **B4. Share evaluation contexts.** Describe clock phase, duration samples, clamping, state, point, first arrival and chained exit explicitly. Reuse fields and grouped evaluations only in compatible contexts. Keep input-only, time-only, duration-only and joint dependencies distinct.
- [x] **B5. Share the numerical rules.** Factor common competing-risk, midpoint, point survival, residual, transfer, event-index and final-cell formulas where practical. Finish raw inflows before chained transfers. Test graph permutations, same-step payments and discontinuities against the reference.
- [x] **B6. Plan output buffers and checkpoints.** Describe every leaf's axes, dtype, source, emission time and merge rule. Carry global step, live cohorts, exact points, residuals, partial intervals, terminal totals and event state across stages. Allocate only required outputs. Test every valid divisor of a small projection for `record_every`, then records spanning several stages.
- [x] **B7. Unify execution and diagnostics.** Make `explain` and `solve` use the same capability decision. Report selected engine, devices, fallback reason, limiting operation or feature, storage and estimated memory. Distinguish unsupported requests, invalid user data, and compiler/runtime failures. Never catch a general kernel exception and rerun JAX.
- [x] **B8. Keep the reference efficient.** Retain ordinary, paired and growing scan comparisons. Keep full logical inputs for grid-aware callbacks. Select variants only where correctness, memory, compilation and warmed performance justify them.

**Exit check:** A new engine can consume a prepared solve without parsing the
public declarations again. A new output has one definition of its meaning,
with explicit implementation and capability checks for each engine.

## 3. Complete cashflow execution

Depends on B3–B7. Deliver the common default view first. Use
[the cashflow contract](../../docs/api_spec.md#cashflows) and the existing
cashflow and scaled-payment tests.

- [x] **C1. Stream intervals.** Implement streamed `Total` and default `{"raw": Raw()}`. Sum all inner steps, emit once per interval, reset only streamed accumulators and omit a time-zero cashflow. Preserve terminal totals across intervals.
- [x] **C2. Implement all views.** Cover `Raw()`, `Raw(name)`, `Group`, `Total`, `ByState` and `ByKind` in terminal and streamed forms. Support simultaneous views, overlapping groups, zero-valued keys, unreachable attachments and `cashflow_views={}`. Match omitted and explicit defaults.
- [x] **C3. Verify attribution and weights.** Attribute transition lumps to their source and events to pre-step occupancy. Preserve all four kind keys. Integrate each named core once per compatible attachment, apply its consumer weight before aggregation and the view weight before recording. Test negative, zero, scalar and per-policy weights.
- [x] **C4. Add `ScheduledEvent`.** Resolve one time per policy from input-only fields. Share snapping and flooring rules. Pay at the left endpoint on pre-transition grid, point and later tail mass. Test zero, near-grid values, negative times, record boundaries, horizon and beyond.
- [x] **C5. Add `DurationEvent`.** Resolve scalar and callable targets per state and policy. Match the retained cell and exact point crossing. Test starts below, exactly on and past the target, off-grid starts, re-entry, targets outside the grid and multiple attachments. Prevent repeated payments after a crossing.
- [x] **C6. Combine timing conventions.** Keep left-edge event subtotals separate from midpoint rates and lumps through both layers of weighting. Share event cores only for matching timing contexts. Clarify the event exception in the API's general view-weight description. Test every kind together with time-varying weights and mixed terminal/streamed outputs.

**Exit check:** For matching weights, summing a stream reproduces its terminal
view within tolerance. Raw components, kinds and states reconcile with totals.
Run each case with probabilities enabled and disabled.

## 4. Complete probability outputs and duration handling

D1–D3 can proceed alongside cashflows. D4–D6 also need the event and sampling
rules. Use the [output](../../docs/api_spec.md#probability-outputs) and
[duration-limit](../../docs/api_spec.md#duration-limit-approximations) contracts.

- [x] **D1. Complete marginal outputs.** Add `DensityProbability()`, `PointMass()` and `MarginalComponents()`. Preserve only declared point keys, including zero masses. Test `probability=None` with no cashflows and empty views, including the valid no-output result.
- [x] **D2. Expose duration grids.** Implement `Density()` and `Full()`. Convert cohort slots back to ascending logical duration, zero unoccupied cells and merge the oldest survivors into the reference final cell. Never expose the extra working slot or stage padding. Handle widths one and two explicitly.
- [x] **D3. Support custom reducers.** Preserve the full logical `StateCarry`, point metadata and optional tail at time zero and each record. Stack arbitrary nested PyTrees with the reference axes. Start with whole-solve JAX, then evaluate exact snapshot reconstruction plus a JAX reducer. Measure the cost before offering hybrid execution.
- [x] **D4. Implement independent function limits.** Apply `intensity_duration_limit` and `payment_duration_limit` before resolving duration-dependent fields. Share threshold evaluations, preserve midpoint versus left grids and exact evolving point durations. Verify unchanged event timing, weights and probabilities under payment-only limits.
- [x] **D5. Implement `probability_duration_limit=P`.** After near-integer snapping, retain `K = min(horizon * steps_per_unit, floor(P * steps_per_unit) + 1)` cells. Accumulate older continuous mass into a fixed-duration tail at `P`. Handle a single retained cell, full width with an empty tail, tail survival, competing exits, same-step transfers and payments. Never merge initial points into the tail.
- [x] **D6. Complete tail outputs and interactions.** Implement `Tail()` and compressed `Full()`. Check zero diagnostics without compression, regular-only density and tail-inclusive marginals. Omitted cells and the tail cannot trigger duration events. Exact points can still trigger above `P`. Test all three limits alone and together in every ordering, including zero, off-grid and beyond-horizon limits.

**Exit check:** Reconstruct occupancy from regular density, tail and points at
each snapshot. Compare compressed runs against JAX with the same limits.
Measure approximation error against unlimited JAX separately.

## 5. Broaden inputs and callback execution

Depends on A2 and B4. Keep consent to pointwise evaluation explicit.

- [x] **E1. Cover every model and initial form.** Test direct and state-space construction, transitions, exits, groups, author ordering and reduction. Exercise state shorthand with scalar/vector `initial_duration`, `InitialDistribution.at`, normalized and unnormalized mixtures, named and indexed per-policy starts in both index spaces, zero masses and traced invalid indices.
- [x] **E2. Match PyTree and broadcasting behavior.** Test dictionaries, named tuples, registered classes, scalar-only and empty trees, homogeneous sequences, structured derived outputs, optional dependencies, feature axes and every legal return shape. Preserve errors with leaf paths and field names across model, declaration and solve scopes.
- [x] **E3. Expand callback lowering.** Inventory unsupported operations from real models. Add tested rules for indexing, reductions, elementwise functions, conditionals, nested JIT, constants and matrix operations. Validate dtype promotion, weak literals and shape rules. Report the failing callback and operation before launch.
- [x] **E4. Support fitted wrappers.** Exercise `bind_intensity`, `bind_grouped_intensity` and `bind_exit_intensity`, model state, apply arguments, captured parameter PyTrees, output axes and counts, nonnegative clipping and changing parameters without retracing.
- [x] **E5. Generalize bounded precomputation.** Compare fused evaluation, time/policy blocks of precomputed rates or payments, and pure JAX for small and large fitted models. Include writes, reads, overlap and peak memory. Reuse grouped outputs. Keep the [existing neural experiment](../../benchmarks/benchmark_gpu_fitted.py) as a control.
- [x] **E6. Preserve full-context callbacks.** Test tiled, permuted and singleton evaluations, including shape-preserving counterexamples such as broadcast `d.mean()`. For collective callbacks, evaluate the complete logical grid or batch before slicing if a hybrid strategy can preserve it. Otherwise retain general JAX. Document the distinct locality contract of explicit sharding.

**Exit check:** Publish a callback support table with tested examples and
fallback reasons. Matching shapes alone never establish locality.

## 6. Precision, scale and transformations

- [x] **F1. Establish dtype parity.** Audit JAX type inference for grids, carries, weights, feature leaves and outputs. Add float64 execution where supported, test x64 settings and mixed input types, and reject unsupported casts explicitly. Preserve the existing precision and convergence tests.
- [ ] **F2. Replace fixed size restrictions with resource planning.** Estimate live state, output bytes, callback temporaries, checkpoints, register pressure and spills. Test either side of the current state, step and feature caps. Evaluate wider stages, tiled durations, policy chunks and global-memory checkpoints without truncating cohorts or introducing implicit limits.
- [ ] **F3. Scale across GPUs.** Respect `devices=None`, counts and explicit local device order, including one requested GPU among several visible GPUs. Shard policies, replicate scalar inputs, preserve feature axes, pad with valid values and zero mass, trim in original order and merge every result leaf on its correct batch axis. Test uneven and smaller-than-device batches.
- [ ] **F4. Make transformations composable.** Single-GPU tests pass on both stacks. The [mapped benchmark](../../benchmarks/benchmark_gpu_scale.py) still needs a measured run. Test eager, `jit`, `vmap`, nested maps and jit-before/after-map, including cached functions transformed later. Separate the mapped axis from the policy axis. Preserve current forward-only errors until each combination works.
- [ ] **F5. Add forward differentiation.** Define and test JVPs for rates, fields, payments, weights, initial mass and duration, and fitted parameters. Match JAX at zero hazards and masses, discontinuities and piecewise event boundaries. Treat discrete indices and structural options consistently with JAX.
- [ ] **F6. Add reverse differentiation.** Evaluate a JAX pullback over recomputed blocks before writing custom backward kernels. Compare VJPs, `grad`, `value_and_grad`, nested derivatives and batched gradients with the reference and smooth finite-difference cases. Measure saved state, recomputation and end-to-end fitting time.
- [ ] **F7. Verify combinations.** Test sharded transformations, compressed state, weighted events, fitted parameter trees and mixed output losses together. Track hybrid backward execution separately from native derivatives. Keep automatic transformed calls on JAX until routing is safe through nested transformations.

## 7. Multicore CPU track, deferred

Use the [original CPU experiments and C1–C5 criteria](gpu_execution_plan.md#multicore-cpu-track).
This track can reuse the common architecture without delaying GPU delivery.

- [ ] **CPU1. Reproduce scaling.** Add `benchmarks/benchmark_cpu_scaling.py`. Vary process affinity and logical devices independently in fresh processes. Record quotas, topology, threads, versions and memory for small, odd and large batches.
- [ ] **CPU2. Expose policy sharding.** Implement `engine="cpu"` and `workers` through existing JAX sharding. Validate visible devices, explicit order, conflicting requests and unavailable counts. Explain startup configuration without changing the environment.
- [ ] **CPU3. Tune cache-sized blocks.** Compare unblocked execution with several policies per shard. Reuse compiled shapes, pad the last block and time slicing through reassembly. Check structured inputs, initial mixtures, gradients and all output axes.
- [ ] **CPU4. Reduce duration work.** Evaluate progressive widths, cohort indexing and policy-major versus duration-major layouts over several horizons. Preserve logical callback inputs. Measure SIMD effects, memory traffic and discontinuities.
- [ ] **CPU5. Validate server scaling.** Measure physical cores, hardware threads, oversubscription, bandwidth and NUMA placement. Compare one process with one per socket. Require measured benefit before changing placement defaults or introducing a native CPU implementation.

## 8. Performance, adoption and release

- [ ] **R1. Maintain reproducible evidence.** Extend the [comparison harness](../../benchmarks/compare_solvers.py) to every output and execution mode, including arbitrary PyTrees, normalized and non-unit totals, gradients, stage boundaries and memory-heavy outputs. Record precise revision and source hashes, hardware, software, flags and input shapes.
- [ ] **R2. Separate capability from performance.** Replace profile-specific selection rules only as measurements justify wider coverage. Account for batch, grid width, live states, callback work, views, dtype, devices and expected reuse. Surface compile break-even and memory tradeoffs. Keep explicit overrides and a reliable way to return to JAX.
- [ ] **R3. Control compilation cost.** Measure tracing, lowering, compilation, first call, eager dispatch and warmed execution separately. Audit cache keys, kernel count, generated program size and memory retention across repeated model use. Profile regressions before enabling a strategy.
- [ ] **R4. Publish supported behavior.** Update the API spec, README, solver guide, examples, fitted-model and autodiff notebooks, inline types, typing consumer and bundled agent guidance together. Check `ModelResult` inference for every `ProbabilityOutput` and custom `CallbackFn`. Keep `resolve_callback`, `CashflowDeclaration`, `CashflowComponent` and `CashflowView` consistent with public imports. Include installation, diagnostics, locality counterexamples, limits, fallback behavior, device startup and migration examples.
- [ ] **R5. Verify distribution and rollback.** Test clean CPU-only and GPU wheel installs, optional imports, sdist contents, `py.typed`, and the repository's [release checklist](../../RELEASING.md). Publish the tested matrix, known gaps, performance evidence and changelog for each release.
- [ ] **R6. Decide promotion separately.** Review the experimental factory, default selection policy, any public locality annotation and custom backward kernels independently. Preserve existing call sites and covariate names. Any change to ordinary `model.solve` dispatch needs its own compatibility and performance review.

## Acceptance checks for every increment

- **Correctness.** Run `pyright`, `ruff check src tests` and `pytest`. On the
  supported GPU stack run `JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0 python -m pytest -q --require-cuda tests/test_pallas*.py tests/test_execution_plan.py`.
  Add new feature suites to that job. Run x64 separately with
  `JAX_ENABLE_X64=1` on the same platforms using
  `python -m pytest -q --require-cuda tests/test_gpu_precision.py tests/test_execution_plan.py`. Compare state order,
  tree structure, keys, shapes, dtype, finiteness and every leaf. Keep existing
  tighter analytical, gradient, convergence and precision bounds. Start GPU
  float32 comparisons at `rtol=3e-5`, `atol=1e-6` and normalized mass error
  at most `1e-5`. Check unnormalized totals against each policy's initial mass.
- **Boundary coverage.** Include seeded sparse and dense graphs, cycles,
  unreachable and absorbing states, tiny and large hazards, zero mass,
  exact prior durations, waiting periods and off-grid times. Cover 1, 63,
  64, 65, 127, 128, 129, 255, 256, 360 and 720 steps, longer projections
  and records crossing stage boundaries. Check individual features, pairs
  and representative full combinations. Exercise invalid inputs under eager
  and traced execution.
- **Performance.** Verify outputs before timing. Use three warmups, at least
  15 synchronized alternating samples per variant and fresh-process repeats.
  Report median, p95, policies/s, compile and first-call latency, break-even,
  compiler temporary bytes and measured peak memory separately. Include
  transfers, padding and assembly in end-to-end comparisons.
- **GPU selection.** Retain both 8,192-policy, 360-step RTX A4000 profiles.
  Target at least 3× over committed JAX for probabilities and 2× for
  combined solves. Measure against the best eligible JAX variant, plus
  the prototype where applicable. Require a repeated 20% advantage over
  the best alternative before expanding auto. Include odd, small, compact
  and fitted controls. Preserve losing results and keep those cases off auto.
- **CPU selection, later.** Target 2× the same-affinity JAX throughput on
  both reference combined workloads. Require a repeated 10% end-to-end gain
  over the best unblocked configuration before automatic blocking.
- **Closing an item.** Link its implementation, positive and negative tests,
  actual execution mode, benchmark artifact and documented limitations.
  Keep a visible list of JAX-only and hybrid cases. Claim native feature
  parity only for the rows that pass without fallback.

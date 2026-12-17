# Jact — compiler consolidation and execution optimization plan

**Date:** 15 December 2026  
**Branch:** `perf/gpu-solver-throughput`  
**Reviewed baseline:** [`b7467a3`](https://github.com/stojl/jact/commit/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef)  
**Suggested repository location:** `notes/design/compiler_implementation_plan.md`

This plan is the practical continuation of `jact_compiler_architecture.md`, `declarative_query_design.md` and the existing development roadmap. It assumes that the initial Triton forward solver and experimental pointwise interface remain in place. It does not propose a rewrite of the solver.

## 1. Objective and guiding principles

Jact should compile naturally expressed mathematical models and declarative queries into reusable, efficient numerical programs. An actuary should not need to manually decompose a GLM, GAM, XGBoost ensemble, interpolation or neural network into execution-specific factors.

The next phase should turn the promising private compiler experiments into a general execution capability, establish the practical limits of persistent GPU kernels, and translate kernel throughput into end-to-end portfolio throughput.

**GPU execution principle: fuse aggressively, prepare selectively, split reluctantly.** High register pressure is a diagnostic, not a reason by itself to abandon fusion. Measure the actual cost of spills, occupancy loss and memory traffic against the costs of kernel boundaries and materialization.

Additional principles:

- Keep pointwise semantics independent of execution axes, layouts and backends.
- Keep mathematical legality separate from physical profitability. A reusable expression is not necessarily worth materializing.
- Preserve the numerical scheme, event timing and output semantics unless an explicit new numerical option is requested.
- Retain ordinary JAX as the general correctness and differentiation reference; maintain hand-optimized controls where useful.
- Compile once for a structural request and reuse compatible executables over many batches and parameter updates.
- Do not silently introduce probability compression, duration limits, lower precision or numerical approximations to fit a GPU.
- Prefer incremental changes and measured decision gates over speculative infrastructure.

## 2. Starting point and evidence

The branch already includes experimental scalar `pointwise` functions, `Shared`, `InputSpec`, `InputSchema`, a minimal `compile_plan`, public experimental occupancy/payment/count/exposure queries, private Jaxpr preparation and dependency grouping, and a persistent Pallas/Triton solver. These should be the foundation rather than duplicated.

| Workload / comparison | Recorded result |
| --- | --- |
| Recurrent disability, 8,192 policies, 360 steps, float32 | 97.74 ms ordinary JAX; 15.14 ms manual Pallas; 15.19 ms automatic Pallas |
| Same disability workload, blocked preparation | Peak allocator memory reduced from 132.19 to 68.19 MiB |
| 32-tree occupancy workload, 8,192 policies | Dependency grouping reduced preparation from 330.55 to 118.01 MB; Pallas from 23.74 to 15.91 ms |
| Same 32-tree workload, backend-specific JAX placement | 87.76 ms versus 88.14 ms ordinary JAX |
| Nine-state combined workload, 16,385 policies | CPU inline 1,054.20 ms; CPU shared 459.43 ms; shared Pallas 9.77 ms |
| Nested occupancy schedules, 8,192 policies | Separate legacy solves 185.65 ms; fused JAX 64.34 ms; fused Pallas 9.83 ms |

GPU results are recorded on a single RTX A4000. Warm timings are workload-specific and do not establish end-to-end host-streamed throughput. The tree fixture repeats an independently fitted eight-tree topology with scaled leaves; it does not yet demonstrate a genuinely fitted 32- or 80-tree model. The nine-state case has different numerical requirements from disability. The new compiler's CPU benefits are not yet comprehensively benchmarked. Physical multi-GPU and native derivatives remain unvalidated or unimplemented respectively.

Relevant source and evidence at the reviewed revision:

- [Roadmap](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/design/roadmap.md)
- [Disability preparation](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/measurements/disability/README.md), [shared preparation](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/measurements/shared/README.md)
- [Tree experiments](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/measurements/trees/README.md), [query and CPU measurements](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/measurements/queries/README.md)
- [API specification](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/docs/api_spec.md)

Before implementing anything, check the actual HEAD, `AGENT.md` if present, current roadmap, tests and working tree. Reconcile this plan with any subsequent changes. Preserve unrelated work. The figures above are repository-reported measurements, not independently reproduced for this document.

## 3. Target architecture

```mermaid
flowchart TD
    M[Pointwise model and input schema] --> F[Semantic frontend]
    Q[Declarative query] --> L[Logical information requirements]
    F --> A[Mathematical IR and dependency analysis]
    L --> N[Numerical plan]
    A --> N
    N --> P[Physical candidate planner]
    A --> P
    P --> J[JAX / XLA]
    P --> G[Persistent Pallas / Triton]
    P --> C[Optimized CPU via XLA]
    P -. later .-> MG[Pallas / Mosaic GPU]
    P -. if justified .-> NC[Native CPU]
    J --> E[Reusable compiled plan]
    G --> E
    C --> E
    MG --> E
    NC --> E
    E --> R[Execution session: batching and aggregation]
    R --> O[Results]
```

This is a responsibility diagram, not a mandatory pass order. Query pruning can precede tracing, sampling domains can refine dependencies, and placement may feed back into numerical planning. Reuse existing representations wherever possible.

| Layer | Responsibility | Starting modules |
| --- | --- | --- |
| Semantic frontend | Pointwise contract, shared/policy inputs, named fields and validation | `_local.py`, `_schema.py`, `_derived.py` |
| Mathematical compiler | Pure Jaxpr graph, dependencies, consumers, transformations, extracted subprograms | `_pointwise.py`, `_callback_trace.py` |
| Query / numerical planner | Required measures, clocks, exact points, state storage and contributions | `_queries.py`, `_planning.py`, `_sampling.py`, `_cashflow_ir.py` |
| Physical optimizer | Preparation placement, block size, fusion, devices, layout, resource estimates | `_physical.py`, `_gpu_resources.py` |
| Execution | Lower and run the numerical plan | `solver.py`, `_pallas.py`, `_gpu_callbacks.py`, `_gpu_sharding.py` |
| Runtime | Executable lifetime, batching, caching, output reduction | `_compiled.py`, `experimental.py` |

## 4. Milestone sequence

| ID | Deliverable | Dependency | Exit gate |
| --- | --- | --- | --- |
| M0 | Fast development tests and frozen reference | Existing branch | Fast suite and reproducible baseline |
| M1 | General mathematical compiler integration | M0 | Natural pointwise models match manual optimization |
| M2 | Persistent kernel complexity characterization | M0; can overlap M1 | Measured performance envelope and failure modes |
| M3 | Empirical physical planner | M1, M2 | Validated candidate selection and reuse |
| M4 | Compiled queries and bounded portfolio runtime | M1; can overlap M2–M3 | Million-policy aggregate solve with bounded memory |
| M5 | CPU-specific planning | M1, M4 | Fair CPU performance comparison and native-backend decision |
| M6 | Mosaic and physical multi-GPU validation | Stable shared interfaces; hardware availability | Backend parity and measured benefit |
| M7 | Query composition and further mathematical algorithms | Stable query semantics, M4 | Correct composable quantities and selective new algorithms |

M0–M4 are the immediate work. M5–M7 are follow-on tracks, not prerequisites to a useful release. Do not treat every milestone as a requirement to add a new module or public API.

## 5. M0 — Establish a fast development loop

**Goal:** make compiler iteration inexpensive without weakening correctness gates.

- [ ] Freeze a source revision, package pins and hardware manifest. Preserve existing baseline raw results rather than overwrite them.
- [x] Profile test durations and distinguish mathematical transformation, structural planning, numerical conformance, GPU lowering, and long workload tests.
- [x] Test dependency propagation, expression slicing, common subexpressions, grouping and placement on small Jaxprs independently of full valuation.
- [x] Shorten horizons only where the test does not depend on long-time behavior, progressive stage boundaries or duration cutoffs. Share immutable compiled fixtures where safe; avoid leaking JAX configuration across tests.
- [x] Separate `slow` / full-workload tests from the fast edit loop. Run the full suites and pinned-stack checks at milestone boundaries. Keep CUDA-required tests from silently passing through JAX fallback.
- [x] Keep correctness runs parallel where useful; run timing experiments serially with synchronized outputs.

**Gate:** target a routine CPU compiler/contract subset under 30 seconds on the recorded development host. Treat the target as provisional until durations are measured. No loss of required long-horizon, event, precision, gradient or schema coverage. Retain the 864 historical schema comparisons.

## 6. M1 — Generalize mathematical compilation

The [mathematical compiler principles](mathematical_compiler.md) govern this milestone. The compiler discovers structure in traced computation graphs, independently of any statistical model family. GLMs, GAMs, fitted trees, neural networks, interpolation and splines are validation workloads, not separate optimization architectures.

The private preparation compiler (`compile_rates` in `_pointwise.py`) already traces several callbacks into one Jaxpr, interns identical pure equations, groups the terms of any scalar sum by dependency class and slices arbitrary subexpressions with explicit boundaries. No solve calls it: benchmarks and tests bind it by hand, building each sampling domain and passing only `features` and `tables`. Candidate discovery and the placement decision form one heuristic, and only three dependency classes (P, PT, D) can be prepared. Build on this; do not add a parallel architecture.

Each stage should leave the branch testable.

### 6.1 Separate analysis from placement

- [x] Annotate every intermediate expression with its dependency class (all eight subsets of P, T and D), runtime parameter and input-leaf provenance, shape, dtype, estimated cost, consumers and applicable sampling contexts. Emit candidate partitions; decide nothing.
- [x] Move the current placement heuristic unchanged into the physical layer as the baseline.
- [x] Test dependency propagation, slicing, sharing and candidate generation on small Jaxprs (see M0).

**Gate:** identical decisions, results and prepared bytes on the current workloads.

### 6.2 One graph per model in the solve path

- [x] Trace every eligible pointwise intensity, payment, derived field, grouped predictor, event function and query weight of a model into one shared representation, with named policy, shared and parameter leaves from the input schema. Users need not declare derived fields to obtain reuse.
- [x] Take sampling contexts from the numerical plan: midpoint and left-endpoint clocks, exact initial points (where a duration-only value becomes policy-time dependent), arrivals, chained transfers, duration targets, cutoffs and distinct intensity, payment and probability limits. Share only expressions with compatible inputs and contexts.
- [x] Prepare automatically inside `pointwise_solver` and `compile_plan`, and report candidates and decisions through `explain`. Array-aware callables keep their existing path; locality is never inferred from output shape.

The [event and weight regressions](../../tests/test_pointwise_compiler.py)
cover scheduled dates, exact points, effective duration targets, mixed
clocks and updates through a compiled stream. `explain_query` reports
preparation after query selection. Pointwise functions need explicit
input names for graph placement. Array-aware and unrestricted keyword
callbacks keep their existing evaluator.

**Gate:** a public pointwise model with no hand wiring matches today's hand-wired automatic preparation within noise, legacy outputs are unchanged, and table updates reuse the executable.

### 6.3 Numerical policy and general rewrites

- [x] Define an explicit floating-point policy that every transformation respects. The strict mode preserves written arithmetic; reassociation is explicitly permitted or not. Cover overflow, underflow, NaN, infinity and cancellation. Never enable fast-math or approximations silently.
- [x] Express rewrites as general graph rules: dead-code elimination, common subexpression elimination, constant folding of global expressions, dependency-aware grouping of any associative operation (the existing sum grouping moves under the policy), factorization of shared expressions, simplification of broadcasts, indexing and reductions, and loop-invariant motion. An exponential or product rewrite applies wherever its mathematical and numerical preconditions hold, never as a pipeline for one link function.
- [x] Intern expressions only when primitive semantics, typed constants, operands and static parameters match; never because runtime values happen to agree.
- [x] Preserve differentiation through extracted programs.

### 6.4 Nested programs and non-scalar values

- [ ] Extend analysis into nested `jit` programs, pure conditionals, fixed-size loops and scans, grouped outputs and vector- or PyTree-valued intermediates. *Started: dependencies through nested calls and pure conditionals; loops, scans and non-scalar values remain.* Keep useful program boundaries rather than inlining everything. Treat anything that cannot be analyzed safely as opaque.

### 6.5 Exact evaluation-domain compression

- [ ] Detect where an expression is constant over regions of an axis (piecewise-constant analysis, comparison predicates, representative points, repeated inputs, exact separable or low-rank forms) and evaluate it once per region. Keep this distinct from approximate probability compression. *Started: comparison-based regions in time and duration are detected; evaluation per region remains.*

### 6.6 Residual lowering

Keep complex work in XLA when profitable and validate only the residual program for native lowering. Specialized primitive lowering, such as direct indexed loads for uniform-grid and then irregular-knot table lookups, is acceptable where measurements justify it, but never required to express a model. Test repeated knots, clipping and extrapolation, precision, exact durations and runtime table updates against the original JAX function. Unsupported operations trigger explicit rejection or whole-solve fallback according to engine policy, never a silently altered model.

### 6.7 Validation suite

Build the suite alongside 6.1 and extend it at every stage. Cover computational structures, not model families:

- additive expressions without exponential links, and multiplicative expressions;
- nonlinear compositions of independently reusable subexpressions;
- nested functions with mixed dependencies, and all eight dependency classes in one model;
- shared computation across transitions and payments;
- interpolated tables and splines, independently fitted tree ensembles (genuinely fitted rather than a repeated topology, with missing-value routing) and neural networks;
- genuinely inseparable joint functions, cases where preparation costs more than recomputation, and cases with no useful decomposition.

Validate predictions and valuations independently against their source models. A converter from a fitted format to faithful JAX functions is acceptable; model-specific compiler hints or manual decomposition are not. Compare ordinary JAX, manually optimized and automatically optimized execution on JAX and Pallas, and measure numerical agreement, gradients, evaluation counts, compilation, preparation time and bytes, memory and end-to-end time.

**Gate:** the compiler discovers valid opportunities generically and the physical layer makes sensible decisions about them; not every model has to become faster. Existing manually prepared controls are still matched within the numerical tolerances. Where a manual comparator exists, aim for automatic performance within 10% of the best hand-optimized strategy (a research target) and report misses. No full `P × T × D` table by default. Parameter updates at fixed shape reuse the executable.

## 7. M2 — Stress-test giant persistent kernels

**Goal:** characterize where persistent fusion wins and where it genuinely stops winning. Do not split kernels merely because a static register estimate exceeds a threshold.

### 7.1 Candidate kernel family

Start with the existing one-program-per-policy persistent kernel. Expose private benchmark controls for warps, cohort widths/stages, preparation strategy and, where possible, residual compilation limits. Preserve current defaults until the evidence supports changes.

| Dimension | Candidate sweep |
| --- | --- |
| Duration-resolved recurrent states | 1, 2, 4, 8, 16 |
| Time steps | 120, 360, 720, 1,440 |
| Fitted trees | 8, 32, 80, 160 |
| Joint neural predictor width | 4, 16, 32, 64 |
| Warps per program | 1, 2, 4, 8 where supported |
| Precision | float32 and float64 |
| Cashflow components | 0, 4, 16, 32 |
| Policy batch | 1,024 to 65,536, including uneven batches |

Vary one axis at a time around the established disability baseline, then select interacting combinations (e.g. wide grid + many recurrent states; wide grid + joint predictor). Include marginal-only and sparse-state controls. Avoid an exhaustive Cartesian sweep. Use identical models and numerical precision for comparisons.

Compare in this order:

1. Maximum practical fusion, minimal preparation.
2. Maximum fusion with selected mathematical preparation and alternative warp counts.
3. Progressive cohort stages and alternate carry layouts.
4. Time-blocked or duration-tiled execution only where measured degradation warrants it.
5. Ordinary XLA as reference and alternative.

A duration tile spanning multiple programs may require cross-tile reductions and synchronization for same-step state transfers; it is not a trivial change to the current recurrence. Do not implement it until the simple candidates have been exhausted.

### 7.2 Measurements and resource controls

Record actual compiler registers, spill loads/stores or local memory traffic, achieved occupancy, instruction mix, DRAM/L2 traffic and launch count where profiling tools expose them. Record time to trace, lower and compile, cold time, synchronized warm time, throughput, output bytes, preparation bytes, allocator peak and numerical error. Distinguish estimated register words and modeled spill bytes from actual allocation. Profile separately from timed samples.

Keep the current 4,096 scalar-operation trace budget as the default safety guard while collecting evidence. Make experimental increases explicit and bounded by compilation time/memory controls where possible. Record rejection reasons and compiler failures. Retain signed 32-bit indexing checks and memory checks; account for prepared buffers and temporaries too. Do not interpret a successful static estimate as a guarantee that a kernel will compile or fit.

**Experiment B — persistent kernel limit report:** produce throughput and resource curves for the above sweeps. Identify whether the bottleneck is compilation, register spilling, memory bandwidth, low parallelism, or unavoidable numerical work. A slower or failed giant kernel is useful evidence; do not discard it from the report.

**Gate:** characterize an empirically supported operating region and provide at least one well-controlled comparison of high-pressure fused kernels with alternatives. No requirement that the fused candidate always wins. Preserve the existing normal-workload performance within measurement variability.

## 8. M3 — Build an empirical physical optimizer

Avoid starting with a universal analytical cost model. Use mathematical legality and memory/resource feasibility to generate a small set of plausible candidates, then select with measurements where the expected payoff warrants it.

### 8.1 Candidate generation

A candidate plan contains the backend, policy block size, numerical storage choices, prepared-expression cuts and sampling domains, preparation block size, residual layout, warp count and kernel staging. The numerical plan fixes semantics; physical variants must compute the same quantities.

Use a first-order estimate for each proposed cut:

```text
recompute work ~ evaluation count × expression cost
prepare work   ~ unique sample count × expression cost
               + write/read traffic + launch overhead
```

Include the additional exact-point arrays, shared consumers, lifetimes, scratch and possible register costs. Do not assume expression cost is proportional to Jaxpr equation count. Compare recomputing duration-dependent candidates in the loop with loading prepared values: in the 32-tree fixture the nine exact-point arrays (106 of 118 MB) are now region tables (11.84 MB in all), and with one cut per tree the per-point threshold count cost Pallas 15% ([measurements](../measurements/trees/README.md#duration-splits-evaluated-by-region-b5-b6)).

- [ ] Represent placements independently of expression legality: pre-solve, policy-local initialization, per-time-step, tiled preparation, residual in-loop.
- [ ] Always include a strong fused baseline when it is supported and safe.
- [ ] Use separate placement policies for CPU, ordinary GPU XLA and persistent GPU kernels. Reuse current lookup-aware JAX heuristic as a baseline.
- [ ] Bound candidate count, compile effort and peak memory. A failed candidate is excluded with a reason; retain a valid reference path.
- [ ] Add diagnostic records of rejected and selected candidates, measured or estimated costs, and the reason for the final choice.

### 8.2 Selective autotuning and caching

For an expected number of batches `N`, compare:

```text
T_total = T_compile + T_tune + T_session_setup
          + N × T_batch_end_to_end
```

`T_batch_end_to_end` includes preparation, transfers and aggregation where applicable. When stages overlap, measure the pipeline's observed throughput instead of summing independent medians. A one-shot solve should not pay a large tuning cost; a large repeated portfolio may justify several candidate compilations.

Proposed internal modes: heuristic-only, default bounded tuning, and thorough tuning. Public API names can be decided later. Tune representative data, check correctness before timing, alternate candidate order, synchronize and report sample spread. Reuse the winner for a compatible structural key including model/query, input schema, batch shape, dtype, device architecture, JAX/backend versions and numerical policy. If performance depends strongly on input distributions, document that assumption and allow retuning. Do not confuse executable caching with numerical-value caching.

**Gate:** compare selected plans with fixed baseline and best measured candidate on a held-out workload set, including float64 and trees. Proposed target: within 10% of the fastest measured feasible candidate for tuned cases, with bounded compilation overhead and no silent semantic changes. Report cases that miss this target rather than tune on the held-out data until the number improves. Widen `auto` dispatch only after establishing validated hardware/workload envelopes.

## 9. M4 — Complete compiled queries and portfolio execution

`CompiledPlan` compiles from an abstract schema, binds either a query or legacy outputs through the canonical query IR, and reuses one fixed-size executable that sums every output under a valid-row mask. `stream` takes host chunks with resident shared inputs, and `policy_results=False` keeps device memory independent of the portfolio size ([Experiment C](../measurements/streaming/README.md)). Remaining here: prepared-value caching, a declared accumulation precision, prefetching if measurements justify it, and the comparisons with changed assumptions and selected preparation.

### 9.1 Unify the plan interfaces

- [x] Lower legacy outputs and declarative queries into the same validated numerical output requirements. Allow the compiled plan to bind either request without duplicating recurrence code.
- [ ] Keep structural model topology, initial-state set, output structure/schedules, time grid, precision, input schema, device placement and numerical policy fixed for each executable. Treat policy data and compatible parameter values as runtime inputs.
- [ ] Store the actual selected physical plan and compiled preparation/solver executables in the plan. Report compilation and execution counts through diagnostics.
- [ ] Specify what changes invalidate the executable. Verify fixed-shape table and fitted-coefficient updates without retracing or recompilation.
- [x] Retain order and exact output semantics for uneven batches; pad with valid inputs at zero initial mass and explicitly discard or mask padded outputs in reductions. Do not rely on multiplying zero by invalid numerical values to remove them.

### 9.2 Bounded execution session

Introduce a session abstraction only if necessary to separate immutable executable plans from mutable runtime data and buffers. Support three output modes internally:

| Mode | Runtime behavior |
| --- | --- |
| Per-policy | Return results in original policy order; allow streamed result chunks |
| Aggregate-only | Combine batch sufficient statistics, retaining no full portfolio history |
| Mixed | Aggregate selected quantities and stream requested per-policy results |

- [x] Accept an iterator of host-side batches or slices rather than require a full device-resident input dataset.
- [ ] Keep shared parameters and reusable device buffers resident within a session. Bound the number of outstanding batches and result buffers.
- [ ] Sum terminal values and interval/occupancy statistics across valid policy rows using a declared accumulation precision. Combine counts and exposures before taking ratios; do not average policy ratios by accident.
- [ ] Specify reduction order, reproducibility expectations and handling of empty inputs. Compare against a small unbatched reference and a higher-precision reduction when feasible.
- [ ] Profile transfer and dispatch overhead. Add double buffering or asynchronous prefetch only if measured end-to-end benefit justifies the complexity.
- [ ] Cache prepared shared values when a workload demonstrates material benefit across batches or scenarios. Use immutable bindings or explicit versions, complete dependency provenance, shape/dtype and sampling identity; invalidate on changes. Never reuse prepared values from stale assumptions or detach them from differentiation.

A future API might look like this (illustrative, not a promise of the public interface):

```python
plan = compile_plan(
    model, schema,
    query=valuation,
    horizon=30,
    steps_per_unit=12,
    batch_size=8192,
    engine="auto",
)

result = plan.run_stream(
    batches,
    shared=assumptions,
    aggregate_only=True,
)
```

**Experiment C — million-policy valuation:** take a workload from the M1 validation suite, stream 1 million policies through one compiled query requesting portfolio present value and aggregate occupancy. Repeat with changed rates and benefit assumptions at fixed shapes. Test 10 million policies if input generation and hardware permit. Compare aggregate-only against per-policy output, resident against host-streamed batches, and full preparation against selected preparation. Report total elapsed time, policy throughput, peak host/device memory, compilation count and numerical results. Use the same model and outputs for each comparison.

**Gate:** exactly one executable compilation for compatible repeated executions of a chosen plan, correct aggregate values and order, no hidden full input or output portfolio allocation in aggregate-only streaming mode, and peak device memory governed by batch size rather than portfolio size (allowing shared data and fixed overhead). At fixed batch size, compare memory for at least two portfolio sizes differing by 10×. Do not treat 500k or 1–2M policies/s as a universal requirement; report actual sustained host-to-result throughput.

## 10. M5 — CPU execution as a first-class backend

Start with the existing JAX/XLA CPU solver. The nine-state sharing benchmark suggests real headroom, but does not establish a general CPU speedup from the compiler. Compare the same numerical requirements and precision.

- [ ] Evaluate mathematical preparation and grouping on CPU independently of GPU heuristics. Record when materialization outweighs recomputation.
- [ ] Sweep worker count, CPU affinity, XLA thread settings, logical devices, policy block size and intrinsic SIMD layout. Keep the hardware resources available to comparators equal and avoid oversubscription.
- [ ] Compare policy-contiguous, duration-contiguous and blocked layouts; inspect actual code generation if available. Investigate progressive grids, cohort indexing and fused reductions where they reduce work.
- [ ] Estimate live working sets and cache capacity; measure cache misses and memory bandwidth rather than infer performance from cache size alone.
- [ ] Validate float64, gradients, uneven shards, shared inputs and output equivalence. If a multi-socket machine is available, compare NUMA placement and process-per-socket execution.

**Native CPU decision:** only after establishing a tuned XLA baseline, prototype a precompiled C++ numerical recurrence consuming prepared values. Compare scalar, vectorized and multicore implementations against tuned JAX at the same precision and numerical scheme. Include preparation and data movement. Use one native call per batch, not one callback per cell. If there is a repeatable, material end-to-end gain, investigate residual expression lowering (generated C++ or LLVM JIT) and its compile-time cost, portability and differentiation requirements. Otherwise retain XLA. No native compiler is required for M0–M4.

**Gate:** publish CPU results over disability, care, independently fitted trees and a marginal-only control. Make a measured decision about native code; do not presume a particular speedup.

## 11. M6 — Mosaic GPU and multi-GPU expansion

The current Triton path is pinned to supported JAX/CUDA stacks. Keep that environment reproducible and preserve its performance baseline. Do not make a migration to Mosaic a prerequisite for the mathematical compiler or the initial physical optimizer.

- [ ] Stabilize the interface between mathematical residuals, numerical carry/contributions and backend lowering. Avoid embedding Triton-specific assumptions in the shared IR.
- [ ] Verify Mosaic availability, supported hardware and package versions before starting; build a minimal persistent recurrence and compare against frozen Triton and ordinary JAX.
- [ ] Add prepared operands, exact points, shared sampling, payments and query accumulators incrementally. Verify float64, event semantics and numerical conformance before comparing performance.
- [ ] Tune Mosaic's layout and parallelism independently; do not assume Triton warp configuration choices transfer directly.
- [ ] On a host with multiple physical GPUs, verify sharding with uneven batches, input replication, order, padding and aggregate outputs. Distinguish resident scaling from transfer-inclusive scaling. Record one-device and all-device results at the same total workload and at increasing total workload.

**Gate:** native execution with no accidental fallback, same numerical outputs as the frozen reference within documented tolerance, and a measured benefit or clear portability rationale before changing defaults. Multi-GPU validation may proceed earlier when hardware becomes available. Do not claim physical scaling from CPU interpreter tests.

## 12. M7 — Expand the mathematical query engine and differentiation

Build on the experimental occupancy, payment, expected transition count and exposure APIs. Keep stocks and additive flows distinct and preserve contribution clocks. The query compiler should know which mathematical information is needed, not just how results are formatted.

| Extension | Numerical implications |
| --- | --- |
| Arithmetic and ratios of evaluated quantities | Typed dimensions, alignment, explicit zero handling |
| Portfolio sums and groups | Associative sufficient statistics and bounded accumulators |
| Duration-weighted occupancy/exposure | Exact point handling and retained duration information |
| More independent output schedules | Separate emissions and checkpoint choices from recurrence |
| First-passage and conditional quantities | May require altered/augmented dynamics or backward solves |
| Prospective conditional reserves | Backward numerical algorithm |
| Higher moments of present value | Augmented equations; not powers of expected values |
| Sensitivities and calibration | Differentiate the full mathematical and numerical program |

- [ ] Normalize linear measure expressions and share numerical contribution producers. Do not prune an unobserved state merely because it does not appear in the output: its transitions may affect requested states.
- [ ] Define how queries interact with compressed tails. Reject unavailable duration information, preserve sufficient statistics when justified, or offer explicit approximation semantics. Never reconstruct exact durations from a compressed tail silently.
- [ ] Combine portfolio statistics before nonlinear post-processing; support documented output axes and coordinates.
- [ ] Preserve JAX derivatives through prepared programs and test against reference gradients and finite differences where suitable. Keep checkpoint/rematerialization optimization separate from output schedules.
- [ ] Investigate native or hybrid derivatives only when end-to-end fitting benchmarks show a substantial remaining bottleneck. Prior results found only a small advantage for the hybrid forward path after JAX rematerialization improvements.

**Gate:** introduce one mathematical capability at a time with an analytic or independently verified numerical reference, legacy parity where applicable, and differentiated equivalence when promised. No need to complete backward, moment or first-passage algorithms before the immediate compiler and runtime milestones.

## 13. Shared verification protocol

Every experiment should produce reproducible evidence, not just a headline throughput figure.

### Correctness

- Compare every output leaf against ordinary JAX with identical limits, topology, precision and discretization. Preserve shapes, state ordering, PyTree structure and finite outputs; retain exact comparisons where valid.
- Apply existing tolerances (for the earlier float32 qualification, `rtol=3e-5`, `atol=1e-6`, normalized mass error at most `1e-5`) with workload-appropriate absolute/relative cashflow checks. Keep tighter existing float64 tests. Report maximum absolute and relative errors, not only pass/fail.
- Test repeated and discontinuous interpolation knots, duration cutoffs, exact initial points, same-step arrivals/chained transfers, zero and non-unit initial masses, waiting periods, terminal/streamed sums and different recording schedules.
- Test extreme exponent values, overflow, underflow and cancellation for every rewrite permitted by the numerical policy. Test model parameter updates at fixed shapes and changed structural inputs requiring a new plan.
- Separate numerical modelling changes (e.g. duration cutoff/compression) from physical execution changes. Measure approximation error separately against uncompressed history.
- Verify that forced Pallas really executes native kernels; unsupported cases must fail explicitly. Automatic fallback should be observable and correct.

### Performance and evidence

Use existing benchmark runners and raw-results conventions. Extend them rather than create competing harnesses where possible. Record revision and source hashes, package pins, GPU/CPU model, memory, precision, grid, number of policies, retained duration states, requested outputs, preparation strategy and all relevant runtime settings.

Report separately:

| Category | Metrics |
| --- | --- |
| Compilation | Trace, lowering, compiler and tuning times where measurable |
| Cold execution | First synchronized invocation after compilation |
| Warm execution | Median, spread/p95, policies/s; preparation included |
| Mathematical preparation | Time, logical sample counts, bytes, compiler scratch estimates |
| Device resources | Allocator peak, live memory, actual register/spill data if available |
| Portfolio execution | Host-to-result time, transfer/aggregation overhead, memory at multiple portfolio sizes |
| Differentiation | Forward and backward time, checkpoint scratch, accuracy |

Use warmups and synchronized timings with alternating candidate order in the same process, plus repeated fresh-process controls. Keep profiling runs separate. Report unfavorable results, variation and cases where the reference is faster. Preserve raw JSONL, environment manifests and a concise interpretation under `notes/measurements/`.

## 14. First implementation handoff

Start with the following bounded sequence. Each step should leave the branch in a testable state.

| Work item | First concrete change | Evidence to retain |
| --- | --- | --- |
| M0.1 | Test-duration report and fast subset | Timings and full-suite coverage mapping |
| M1.1 | Separate analysis from placement (6.1) and seed the validation suite (6.7) | Small Jaxpr tests; identical decisions on current workloads |
| M1.2 | One graph per model in the solve path (6.2) | Public model without hand wiring against hand-wired automatic preparation |
| M1.3 | Numerical policy and general rewrites (6.3), suite extended | Agreement, gradients, evaluation counts, prepared bytes and timings |
| M2.1 | Benchmark-only warp and fusion controls | Kernel resource and throughput sweep |
| M3.1 | Recompute versus prepare for duration-dependent candidates | Measured comparison on the validation suite |
| M4.1 | Bind declarative query into compiled plan | Fixed-shape executable reuse tests |
| M4.2 | Aggregate-only host-streamed execution | Million-policy benchmark, memory scaling |

After each item: document the result, run the focused correctness tests, check regressions against the frozen baseline, and make a go/no-go decision. Use full correctness suites before merging a milestone. Keep experimental flags private until their semantics and benefit are established. Do not publish, tag, change default dispatch broadly, or commit unrelated repository changes as part of this plan without an explicit release decision.

## 15. Definition of success

The immediate phase is successful when the following can be demonstrated together:

- A nontrivial, independently fitted statistical model is expressed using ordinary pointwise JAX functions without bespoke execution decomposition, and can be replaced by a different mathematical function without redesigning the execution.
- Jact automatically extracts and shares useful computations, selects a suitable fused execution strategy, and matches its reference valuation.
- Its performance approaches a comparable manually optimized implementation on the supported workloads; exceptions are characterized rather than hidden.
- A compiled declarative query can execute over a large portfolio with one compatible executable and bounded device memory, reporting real end-to-end throughput.
- CPU and GPU share mathematical and numerical semantics while making distinct physical decisions.
- Performance limits, unsupported cases, approximation policies, compilation costs and fallback decisions are explicit and inspectable.

The aspiration of one to two million complex policy projections per second on modern hardware remains a research target, not a measured general capability. The architectural objective is more fundamental: **the straightforward mathematical implementation should become the fast implementation, without the actuary having to design the computational decomposition.**

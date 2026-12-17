# Jact — Query-first API migration roadmap

**Status:** Proposed design and implementation plan · 15 December 2026  
**Starting point:** `perf/gpu-solver-throughput`, reviewed revision `b7467a3`  
**Relationship to existing plans:** A focused expansion of compiler milestones C7 (query algebra), C8 (numerical planning) and C10 (compiled execution and reuse). This complements, rather than replaces, the compiler architecture and physical optimization roadmap.

## 1. Objective

Make queries the universal public language for requesting mathematical calculations from Jact. Retire the separate probability reducer and cashflow view APIs once their semantics and performance are covered by queries. Rework cashflow declarations into a coherent payment-definition layer without confusing product definitions with requested calculations.

The desired outcome is one mathematical model, one query algebra, one internal output-planning architecture and multiple execution backends. A user should be able to request occupancy, exposure, transitions, payment streams, present values and portfolio statistics in a single query, with no need to manage solver buffers or evaluation axes.

The query is an input to optimization, not merely a post-processing instruction.

## 2. Architectural decisions

### 2.1 Separate definitions from requests

Keep these responsibilities distinct, even if the public syntax changes:

| Concept | Responsibility |
| --- | --- |
| `Model` | State space, transition intensities and mathematical fields |
| Payment definitions (working name `Payments` or `PaymentModel`) | State rates, transition amounts, scheduled payments, duration-triggered payments, named shared payment functions |
| `Query` | Named mathematical quantities to evaluate, including reductions and result arithmetic |
| `CompiledPlan` | Reusable optimized executable for a model, payment definitions, query, numerical settings and input schema |
| `QueryResult` | Named evaluated quantities, dimensions and coordinate metadata |

A payment definition can be attached to a reusable product or supplied with a query. Its semantics must not depend on which outputs are requested. An inline weighted exposure may express a simple benefit without a separate product declaration, but named product rules remain useful for reuse, attribution and auditability. The public name of the payment-definition object is deliberately undecided; avoid colliding with the current experimental `Payments` query class.

### 2.2 One query IR, multiple frontends

```mermaid
flowchart TD
    A[Model and payment definitions] --> D[Logical query plan]
    B[New query expressions] --> D
    C[Legacy reducers and cashflow views] --> E[Compatibility lowering]
    E --> D
    D --> F[Mathematical compiler and dependency analysis]
    F --> G[Numerical contribution and information plan]
    G --> H[Physical optimizer]
    H --> I[JAX or persistent GPU executable]
    I --> J[Named result or legacy adapter]
```

This is a conceptual responsibility diagram, not a mandatory pass order. Numerical contexts affect mathematical preparation, and backend capabilities affect physical placement. Do not fork the numerical recurrence into separate query and legacy implementations. Keep the existing solver as the correctness reference while moving both frontends to the same planning path.

### 2.3 Preserve mathematical distinctions

- Occupancy is a stock measure at a time; it includes continuous mass, exact initial points and compressed tails under the chosen numerical representation.
- Exposure integrates occupancy over time. Transition counts are expected counting measures and can exceed one for recurrent transitions.
- Payments are signed monetary contributions, with distinct state-rate, transition-lump, scheduled-event and duration-event semantics.
- Evaluation of a measure produces a deterministic expected quantity. Arithmetic on these expected quantities does not give expectations of nonlinear path functionals. Variance, first passage and conditional prospective reserves may require new numerical algorithms.
- Numerical approximation, including duration limits and tail compression, must be explicit. An unsupported duration restriction must not silently return a quantity that cannot be recovered from the retained state.

## 3. Starting point and gap analysis

The reviewed branch already provides experimental `PointwiseSolver.query`, `Occupancy`, `Payments`, `Exposure`, `TransitionCount`, `QueryResult`, independent schedules and some query-driven pruning. It also provides an experimental `compile_plan` with an `InputSchema`, fixed-shape executable reuse and portfolio batching. The latter currently takes legacy output arguments, transfers a complete input portfolio to the device and collects per-policy results before combining them.

Relevant source files and evidence:

- [`experimental.py`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/src/jact/experimental.py): current public experimental query and solver interfaces.
- [`_queries.py`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/src/jact/_queries.py), [`_planning.py`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/src/jact/_planning.py), [`_cashflow_ir.py`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/src/jact/_cashflow_ir.py): existing planning and contribution machinery to reuse.
- [`_compiled.py`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/src/jact/_compiled.py): compiled-plan and batching foundation.
- [`notes/measurements/queries/README.md`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/measurements/queries/README.md): fused schedule and numerical regression evidence.
- [`notes/design/declarative_query_design.md`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/design/declarative_query_design.md): previous query design.
- [`notes/design/roadmap.md`](https://github.com/stojl/jact/blob/b7467a3cf7d8bc74256bcb37fe11d362a1cbf8ef/notes/design/roadmap.md): current development priorities.

Do not treat this list as an instruction to rewrite these modules. Reuse existing representations wherever their contracts are sufficient. Recheck HEAD and the API specification before implementation. This roadmap is a proposal based on the earlier branch review, not a new verification of HEAD or test execution.

## 4. Target query algebra

The following syntax is illustrative, not an existing API or a final naming decision.

```python
from jact import query as q

annual = q.Every(1.0)  # model time units
active = q.occupancy(state="active")
disabled = q.occupancy(state="disabled")
claims = q.transitions(source="active", target="disabled")
income = q.payments(component="disability_income")
discount = q.exp(-q.field("interest_rate") * q.time)

valuation = q.Query(
    probability=q.occupancy().group_by("state").sample(annual),
    disability=disabled.sample(annual),
    exposure=q.exposure(state="active").total(),
    claims=claims.total(),
    income=income.interval(annual),
    pv=income.weight(discount).total(),
    mean_disabled_duration=q.ratio(
        disabled.weight(q.duration).sample(annual),
        disabled.sample(annual),
        on_zero="nan",
    ),
    portfolio_pv=income.weight(discount).total().sum("policy"),
    portfolio_incidence=q.ratio(
        claims.total().sum("policy"),
        q.exposure(state="active").total().sum("policy"),
        on_zero="nan",
    ),
)
```

The algebra should have three typed layers:

| Layer | Operations | Result |
| --- | --- | --- |
| Measure expression | Source, restriction, weight, group | A mathematical measure to evaluate |
| Evaluation | Snapshot, interval, cumulative, terminal, time integral where defined | A named array with dimensions and coordinates |
| Result expression | Arithmetic, ratio, policy reductions | A deterministic function of evaluated quantities |

Use a small immutable expression IR, not an unbounded collection of output subclasses. Keep source-specific constraints: a stock can be sampled or integrated over time to obtain exposure; a flow can be integrated over intervals or the horizon; grouping and weighting must be valid for the source. Prevent ambiguous broadcasting or alignment. Keep zero-denominator behavior explicit. Initially support static group domains and static schedules; dynamic grouping is not a migration prerequisite.

Time schedules should use model time units at the new surface and lower to validated numerical steps. Off-grid schedules should fail initially unless explicit interpolation semantics are later designed. Legacy step-based schedules must preserve their old behavior.

## 5. Migration milestones

### Q0 — Freeze observable semantics and the performance baseline

**Objective:** establish a reference against which compatibility can be demonstrated.

- [x] Inventory every built-in probability output, cashflow declaration, cashflow view, weight, recording option, initial distribution and result shape.
- [x] Capture the existing 864 schema descriptions as a regression reference; add numerical fixtures where schema coverage alone is insufficient.
- [x] Record JAX and forced Pallas timings for disability, shared interpolation, tree and nine-state workloads, with probability-only, streamed, terminal and combined outputs.
- [x] Add small independent analytical tests for recurrence, exact point mass, duration-event crossings, same-step transfers, contribution clocks and initial time zero.
- [x] Split short IR and semantic tests from full-scale conformance and performance suites, following the development-loop milestone in the compiler plan.

**Exit gate:** each legacy feature has an explicit numerical contract, test and baseline or a documented reason why it is outside the migration scope. Preserve the existing public API and dispatch.

Evidence (17 December): the [legacy-to-query table](../../docs/api_spec.md#from-probability-and-cashflow_views-to-queries)
inventories every built-in output and view, and its [test](../../tests/test_public_queries.py)
proves each row on both engines. The [864 schemas](../measurements/output_planning/c3ca008-20261213T215200Z/)
are checked on every regression run. Timings for the disability, shared,
limited, nine-state and tree workloads are in the [query measurements](../measurements/queries/README.md),
with legacy and query parity in the same file. Closed-form tests cover
illness-death and constant intensities, off-grid exact points, duration
events with stochastic inflow, scheduled-event clocks and present values
([solver](../../tests/test_solver.py), [cashflows](../../tests/test_cashflows.py)).
Same-step arrivals and chained exits converge at second order to their
analytic limits. The [recurrent count](../../tests/test_queries.py)
is distinguished from first exit. The fast test loop is the A1 split.

### Q1 — Establish a canonical logical query IR

**Objective:** unify the meaning of the requested outputs before changing public syntax.

- [x] Introduce typed source, restriction, weight, grouping, evaluation and result-expression nodes, with stable identity for provably identical pure expressions. **Decided (17 December):** measures and evaluations are typed IR nodes; result expressions stay `QueryResult` methods, which already give ratios of sums on streamed portfolio sums. IR result nodes are not built unless lazy composition across solves is required.
- [x] Lower the current experimental queries to the canonical IR. Keep their public behavior unchanged.
- [x] Represent numerical requirements explicitly: reachable states, necessary dynamics, retained duration information, exact points, tail requirements, contribution types, clocks, accumulators, output axes and schedules.
- [x] Separate logical source identity from the numerical sampling contexts in which it is evaluated. Share only expressions with equivalent bindings and contexts.
- [x] Implement `explain` for normalized requests, shared contributions, information requirements and unsupported operations.

**Exit gate:** all current experimental query tests pass through the new IR on JAX and supported Pallas paths; no duplicate recurrence or second competing output planner is introduced.

Evidence (17 December): numerical requirements are explicit in the bound
`SolverPlan`. Rows give reachable states, targets, payment tasks and
duration targets. Output requirements give sources, leaves, axes and
schedules, and `contexts()` gives every clock. Storage per state records
retained duration information, windows, exact points and tails. `explain`
and `explain_query` report each output as bound (`Decision.outputs`):
shared snapshot histories, shared payment contributions, duplicates, and
storage per state. `Decision.reason` explains why an engine is unavailable.
The first item stays open by design. Q4 implemented aligned arithmetic,
ratios and policy reductions as `QueryResult` methods over evaluated
quantities, not as IR nodes. Requests compare by value, so identical
requests are detected (`duplicate_of`). Result-expression nodes are worth
adding only if lazy composition across solves becomes a requirement.

### Q2 — Establish complete legacy output coverage

**Objective:** express every supported built-in legacy output using the canonical IR, including outputs that are diagnostic rather than ordinary actuarial measures.

| Legacy output | Required canonical representation |
| --- | --- |
| `StateProbability()` | State occupancy snapshots including continuous, exact-point and tail mass |
| `DensityProbability()` | Continuous marginal occupancy including applicable tail, excluding exact points |
| `Density()` | Retained regular duration cells with the legacy layout and zero cells |
| `PointMass()` | Exact initial point components, preserving state keys |
| `MarginalComponents()` | Separate density marginal and exact-point components |
| `Tail()` | Tail mass and representative duration with legacy semantics |
| `Full()` | Compound regular density, exact points and tail where applicable |
| `None` | No probability output |
| `Raw()` / `Raw(name)` | Component grouping or named component selection |
| `Group(...)` / `Total()` | Selected or all payment contribution sums |
| `ByState()` / `ByKind()` | Stable group attribution, including required zero groups |
| `terminal=True` | Direct horizon accumulator |
| View weights | Weight contributions at their original clocks, before temporal aggregation |

- [x] Route legacy requests through adapters to the canonical IR, with an output adapter reconstructing the exact legacy `ModelResult` tree, keys, shapes, order and dtypes.
- [x] Preserve the legacy default raw cashflow view and the semantics of an explicitly empty view mapping.
- [x] Keep arbitrary `CallbackFn` probability reducers on an explicit JAX extension path. Do not claim that a general query can express an arbitrary callback. Decide later whether a documented custom query extension is suitable.
- [x] Avoid replacing structured diagnostic outputs with lossy duration bins or reconstructed tail histories.

**Exit gate:** all built-in legacy outputs have canonical lowering, both backends match the original numerical reference at existing tolerances, all schema fixtures match, and custom reducers remain usable. No legacy deprecation yet.

### Q3 — Unify payment definitions and contribution planning

**Objective:** simplify the product-side API without losing the cashflow mathematics already implemented.

- [x] Define a single named payment-definition container, reusing current `StateRate`, `TransitionLump`, `ScheduledEvent`, `DurationEvent`, `Scaled` and shared-core semantics where appropriate.
- [x] Lower legacy `CashflowDeclaration` into the same representation. Preserve reuse of declarations across models with compatible topology.
- [x] Represent monetary contributions separately from nonmonetary counts and exposures; neither counts nor exposure may enter a total payment sum.
- [x] Use shared numerical contribution producers for state exposure, integrated transfers and event contributions. Reuse them across payment components and queries without materializing dense per-cell contribution records.
- [x] Validate all declarations, even those later removed by output-driven pruning. Distinguish product validation from execution selection.
- [x] Preserve state attribution (including source attribution for transition payments), waiting periods, exact durations, same-step arrivals and chained transfers, and left-endpoint event versus midpoint rate/lump clocks.
- [x] Support named payment definitions and simple ad hoc weighted exposure/transition queries where semantically equivalent. Do not force product definitions into every query.

**Exit gate:** existing income protection, disability and event-payment models can use the new payment-definition surface without changing valuation or gradients. One contribution planner services both new and legacy declarations.

The [payment definitions note](payment_definitions.md) (17 December)
checks each item against the code. `CashflowDeclaration` remains the
definition layer under its current names, so the container meets the exit
gate unchanged. Three gaps were closed. Declarations are reusable across
models with an equal topology. `Exposure` and `TransitionCount` take a
payment callable as an inline weight, proven equal to declared components
on both engines. `compile_plan` traces every declared payment once,
including pruned ones. Ordinary solves stay lazy by decision.

### Q4 — Expand the composable query interface

**Objective:** make the new surface strictly more useful than legacy views.

- [x] Add filtering and weighting over state, duration, source/target, payment kind and component, subject to valid source semantics.
- [x] Add static grouping, including joint group axes where the contribution IR supports them. Document coordinate ordering and structural zeros.
- [x] Add independent snapshot/interval schedules, cumulative flows, terminal reductions and duration-weighted occupancy/exposure.
- [x] Add arithmetic and ratios on aligned occupancy snapshots and flows with explicit zero behavior. Grouped payments select the same key on aligned operands.
- [x] Add policy aggregation with a reduction contract that distinguishes sum of ratios, mean of ratios and ratio of sums.
- [x] Define a unified `QueryResult`: named outputs, array access, static dimensions/coordinates, JAX PyTree compatibility and an optional tabular conversion outside the compiled solver.
- [x] Validate duration queries against retained information and approximation settings. Reject unrecoverable duration-dependent quantities rather than treating a compressed tail as exact.

The [annual valuation regression](../../tests/test_public_queries.py) exercises
the section 4 calculations through the [experimental API](../../docs/api_spec.md#queries).
It checks the conditional mean against retained density and exact points,
claims and exposure against unit payments, and annual benefits and discounted
portfolio totals against legacy views. Static output coordinates survive
JIT and aggregation. Joint groups preserve structural zeros. The
[streaming tests](../../tests/test_compiled_plan.py) distinguish sums and
means of per-policy ratios from ratios of portfolio sums. The
[event tests](../../tests/test_pointwise_compiler.py) exercise cumulative
joint payments with runtime table changes on JAX and forced Pallas.
The API remains experimental through Q7.

**Exit gate:** the illustrative valuation in section 4 is expressible through the new API, including annual income, incidence, conditional duration and portfolio PV; each output has a reference calculation and shape/coordinate tests. Mathematical composition is limited to deterministic evaluated quantities at this stage.

### Q5 — Integrate query compilation and portfolio execution

**Objective:** make queries first-class inputs to reusable execution plans.

- [x] Extend `compile_plan` to accept the canonical query and payment definitions, with a compatibility adapter for legacy output requests.
- [x] Compile from `InputSchema` and abstract shapes before data arrives. Distinguish structural model/query/grid/backend decisions from runtime parameter values.
- [x] Use one executable for fixed-size batches, with valid padded inputs, zero initial mass and explicit valid-row masks.
- [x] Support both per-policy outputs and aggregate-only queries. Aggregate-only execution combines sufficient statistics incrementally, before evaluating nonlinear result expressions such as portfolio incidence.
- [x] Add bounded input/output streaming so aggregate-only device memory scales with batch size, not total portfolio size. Do not concatenate all policy results for aggregate-only queries.
- [x] Track compiled-plan reuse, preparation bytes, output bytes, memory peaks and host/device transfers through diagnostics. Integrate with the physical optimizer without requiring autotuning.
- [x] Preserve JAX differentiation for supported query results. Treat the compiled portfolio runtime and its transformations as a separate contract; do not imply that native Pallas differentiation exists.

Diagnostics and differentiation (17 December): `CompiledPlan.diagnostics`
reports compilations, executions, the selected candidate, compiled
argument, output and scratch bytes per batch, cumulative transfers in each
direction and the allocator peak. Preparation bytes stay in
`explain_query`. Queries differentiate on JAX with gradients equal to
legacy requests. `run` and `stream` refuse tracers with a clear error, and
forced Pallas remains forward-only.

**Exit gate:** a one-million-policy or larger aggregate query runs through one compiled executable with bounded device memory, matches a batch-by-batch reference, preserves results under runtime table changes, and handles an uneven last batch. Record compilation, preparation, transfer, compute and aggregation separately.

### Q6 — Optimize from query information requirements

**Objective:** make the query architecture pay for itself computationally.

- [x] Prune unused payment tasks and fields, deduplicate equivalent measures and share sampling/accumulation where valid.
- [x] Infer state-specific numerical requirements from both queries and dynamics; never remove a dynamically necessary state merely because it is not observed.
- [x] Choose marginal versus cohort storage, retain exact points, and use direct accumulators for terminal results. Investigate moment closure only when mathematically justified and separately validated.
- [x] Avoid emitting unrequested histories. Push linear portfolio aggregation and compatible interval reductions into execution where this reduces memory traffic.
- [x] Ensure separate clocks are respected when sharing contributions; do not apply discounting after aggregation unless the result is provably equivalent.
- [x] Benchmark JAX and Pallas against legacy equivalents and against separate solves. Keep aggressive fusion as the default candidate, not an unconditional requirement.

Storage is now chosen per state from the requests and the dynamics. Under
minimum-duration occupancy, states without inflow stay empty. JAX keeps
absorbing states and states with duration-independent rates as a window
below the largest minimum with an exact overflow cell. See the [window measurements](../measurements/queries/README.md#window-storage-under-minimum-durations).
Equivalent count and exposure measures share one unit task, terminal flows
use direct accumulators and JAX shares one snapshot history per minimum.
The [parity benchmark](../measurements/queries/README.md#legacy-parity) found
equivalent query and legacy requests bit-identical, with median ratios of
0.998–1.004 and identical scratch on JAX and forced Pallas. A combined query
took 75.31 ms against 196.92 ms for separate solves on JAX at 8,192 policies.
The windows reduce storage and time for minimum-duration queries. On this
evidence both parts of the exit gate are met for the measured workloads.

Evidence for the checked items: storage is chosen per state from the
requests and the dynamics, and no reachable state is removed. Exact points
are retained and terminal flows use direct accumulators. The
[output byte tests](../../tests/test_public_queries.py) show that no
unrequested history is emitted. Compiled plans sum outputs under a
valid-row mask on the device (Q5). View and query weights multiply each
contribution at its own clock before any aggregation. In the first item,
pruning of payment tasks and fields, unit-task sharing for equal measures
and one snapshot history per minimum are done. Equal payment or
measure requests under different names are now bound once and share one
accumulator; the result repeats the arrays under each name.

**Exit gate:** equivalent query and legacy requests have comparable execution cost; combined queries demonstrate actual reductions in work or storage on selected workloads. Use predeclared performance tolerances and investigate regressions rather than claiming universal speedups.

### Q7 — Promote, deprecate and eventually remove legacy surfaces

**Objective:** transition the public API without forcing users into an incomplete replacement.

- [x] Promote the query interface out of `jact.experimental` only once Q0–Q6 satisfy their gates and the public syntax is reviewed.
- [x] Make query-based examples the primary documentation and notebook path; document legacy-to-query mappings, result structure and changes to recording semantics.
- [x] Keep compatibility adapters in place during at least one clearly documented release interval. Choose the exact interval and versioning policy separately; do not announce removal dates prematurely. **Decided (17 December):** the adapters stay through at least the release that promotes queries; no removal date is announced.
- [ ] Emit targeted deprecation warnings for obsolete probability reducers and cashflow view request syntax, with equivalent query examples. Avoid warning for internal lowering. **Deferred by decision (17 December):** no warnings in the release that promotes queries; revisit after users have had one release on queries.
- [x] Provide an explicit supported route for custom reducers and diagnostic probability outputs before removing public names.
- [x] Deprecate the legacy cashflow declaration container only if the new definition layer fully preserves product semantics and shared-core reuse. Retaining individual payment primitives can be the right choice. Resolved: the container is the definition layer and keeps its name ([Q3](payment_definitions.md)), so it is not deprecated.
- [ ] Remove legacy request APIs in a deliberately breaking release, following migration testing with downstream examples. Keep only the compatibility layers actually required by the release policy. **Deferred by decision (17 December):** follows the warnings above.

**Progress.** The [specification](../../docs/api_spec.md#from-probability-and-cashflow_views-to-queries)
maps every built-in probability reducer and cashflow view to a query. A
[table test](../../tests/test_public_queries.py) proves all 19 rows on
JAX and forced Pallas with identical layout. The diagnostic reducers are
now reached through [occupancy parts](../../docs/api_spec.md#occupancy-parts):
`Occupancy(part=...)` with `continuous`, `density`, `point` or `tail`,
alone or under chosen names, including combinations no single reducer
offered. Compiled plans keep the same layout through padded batches and
portfolio sums. Custom probability callables stay on `solve`, which runs
them on the JAX reference only. **Decision (17 December):** queries stayed
in `jact.experimental` until the open Q0 and Q1 items were closed.
After the [syntax review](query_promotion.md) they were promoted the same
day as `jact.queries` with `Model.query` and `jact.query` on the JAX
reference. The experimental module re-exports the same objects. Custom
reducers keep their supported route through `solve`. The specification,
README, release notes, shipped agent skill and the five notebooks in
`docs/` now lead with queries. The notebooks were re-executed. Their
printed values equal those of the legacy notebooks on the same code; the
committed outputs had come from an older solver. Two notebook cells stay on
`solve` on purpose: a tracing benchmark and an input-error example.
Deprecation, the release interval and removal remain release decisions.

**Exit gate:** documented feature parity, numerical and performance conformance, compiled query integration, migration examples, and a reviewed removal plan. Do not treat old API deletion as a prerequisite for implementing the new query engine.

## 6. Verification and numerical policy

Use existing JAX reference solvers and independently calculable examples; matching two backends alone does not establish mathematical correctness. Compare at the same time grid, initial distribution, dtype, duration limits and numerical scheme. Reuse current conformance tolerances (including existing tighter float64 checks), rather than inventing new tolerances after observing results.

| Test category | Essential checks |
| --- | --- |
| Structural | Stable PyTree layout, state/group coordinates, output axes, dtypes, explicit empty outputs |
| Measure semantics | Occupancy at time zero, recurrent counts, exposures, contribution clocks, scheduled and duration events |
| Numerical state | Exact initial points, zero/non-unit masses, compressed tails, duration cutoffs and same-step arrivals |
| Composition | Ratios at zero, strict alignment, sum before nonlinear portfolio operations |
| Gradients | JAX reference derivatives for policy inputs, runtime tables and fitted parameters |
| Batch reuse | Same executable, uneven final batch, runtime parameter change, incompatible schema rejection |
| Physical execution | Forced native Pallas versus JAX fallback, memory/output sizes, warm/cold/compile time, host/device transfers |

Preserve pure mathematical semantics under transformations. Common subexpression sharing and elimination of unused work should be conservative. Reassociation and alternative summation orders need a documented floating-point policy and validation; no automatic modelling approximation should be introduced by query optimization.

## 7. Benchmarks and measurable gates

Use the existing pinned CUDA/Triton environment for comparability, and keep the CPU reference independent. Record revision, hardware, software versions, precision, workload definition, source hashes and raw synchronized samples. Run correctness comparisons before timing. Use the same requested results when comparing execution engines.

| Experiment | Candidate comparison | Required evidence |
| --- | --- | --- |
| Legacy parity | Original output path vs canonical lowering | All built-in outputs and gradients where supported; identical schemas |
| Combined query | Several separate solves vs one fused query | Same numerical values; reduced solve count and measured time/storage |
| Duration query | Dense history then postprocess vs in-loop weighted reduction | Same information/assumptions; output bytes and scratch reported |
| Payment pruning | Premium-only vs all benefits | No unused payment task; correct state information retained |
| Compiled portfolio | 8,192-policy executable over at least one million policies | One compile, bounded memory for aggregate-only mode, correct totals |
| Runtime changes | Fixed-shape table, discount and coefficient updates | Updated results on the same executable; fresh reference agrees |
| Regression | Disability, tree, nine-state and income protection workloads | No unexplained material performance regressions; preserve unfavorable results |

Throughput goals are research targets, not acceptance promises for all models. Physical multi-GPU and Mosaic qualification remain separate tracks. Keep a general JAX path for unsupported callbacks or execution plans.

## 8. Immediate implementation sequence

The next implementation session should be deliberately narrow:

1. Recheck the branch, read the current API specification, query design, compiler roadmap and `AGENT.md` if present (also follow repository-local contributor instructions).
2. Inventory existing output contracts and identify tests that can become tiny IR/semantic regression tests.
3. Introduce the smallest canonical query representation needed for current occupancy, payments, exposure and counts. Route one existing experimental query through it.
4. Extend the same representation to one legacy probability reducer and one legacy payment view. Preserve their result adapters and numerical behavior.
5. Run focused CPU tests, supported CUDA conformance tests and the existing schema comparison. Record any unsupported cases before expanding coverage.
6. Deliver a short handoff recording changed files, test evidence, open design decisions, compatibility gaps and the next Q milestone. Do not remove public APIs or widen automatic Pallas dispatch in this first change.

The query migration can proceed alongside the existing mathematical compiler work, but the canonical IR should stabilize before either side grows a second set of abstractions. Q0–Q2 are the first decision gate. Public syntax polishing, native CPU kernels, Mosaic migration and new path-functional algorithms are not prerequisites for that gate.

## 9. Deferred scope

First passage, higher moments of random present values, backward conditional reserves, arbitrary path-dependent benefits, approximate low-rank models and dynamic portfolio group-by are valuable future query families. They are intentionally outside the compatibility migration because they may require new state variables or numerical algorithms. Likewise, native derivative kernels and a general physical cost optimizer should not block query adoption.

## 10. Definition of done

The migration is complete when an actuary can define a stochastic model and reusable product payment rules, request all ordinary valuation and probability outputs using a single composable query language, and compile that request for large portfolios on the appropriate execution backend. The old probability and cashflow-view request APIs are no longer necessary for ordinary use, and their removal does not sacrifice mathematical capabilities, numerical fidelity or performance.

**Keep mathematical definitions independent of requested calculations. Use queries to discover what information is needed, and let the compiler decide how to compute it.**

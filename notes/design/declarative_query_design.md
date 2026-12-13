# Jact as a declarative actuarial computation engine

*Design proposal — December 2026*

Follow the [Jact development roadmap](roadmap.md) for delivery order.
Private planning begins with today's reducers and views. The public
syntax below remains illustrative.

## 1. Motivation and vision

Jact began as a JAX-based engine for computing transition probabilities and expected cashflows in multi-state models with duration-dependent transition intensities. The work on the experimental GPU solver has exposed a more general architectural opportunity: Jact should not primarily be understood as a solver with configurable outputs, but as a **declarative, differentiable actuarial computation engine**.

The analogy is with a database engine. In SQL, users specify what they want to know, rather than how to scan, join and aggregate the underlying data. The database constructs a logical plan, optimizes it, chooses a physical execution strategy and returns the requested results. Jact can adopt the same distinction for actuarial computations, without adopting SQL syntax or requiring a relational representation of the underlying process.

In Jact, users declare the stochastic model, transition intensities, payments and quantities of interest. Jact determines the numerical computations required, shares work across outputs, chooses suitable storage and execution strategies, and materializes only the requested results and necessary intermediates.

The governing principle is:

> Actuarial questions, rather than solver outputs, should define Jact's public computation interface.

This reframes GPU acceleration as one execution strategy within a broader architecture. It also provides a natural path to other numerical methods without requiring users to understand their implementation details.

## 2. Design principles

- **Declarative first.** Express the mathematical quantity of interest, not the numerical procedure used to compute it.
- **Composable queries.** Build complex actuarial quantities from a small set of typed mathematical primitives.
- **Lazy evaluation.** Query construction does not perform numerical computation. Execution evaluates only what is needed to answer the query, subject to the dependencies of the stochastic model.
- **Global optimization.** Plan jointly across requested outputs, sharing compatible computations and avoiding unnecessary materialization.
- **Execution independence.** The same query should retain its meaning across supported numerical engines, hardware and execution strategies.
- **Mathematical transparency.** Every operation must have defined semantics, dimensions, units and approximation behavior.
- **Differentiability.** Preserve compatibility with JAX transformations wherever possible; unsupported transformations must be reported or routed to a suitable engine.
- **Inspectability.** Users should be able to understand the logical requirements, numerical approximations and physical execution decisions behind a result.

## 3. Separation of responsibilities

The architecture should distinguish four layers:

| Layer | Responsibility | Example |
| --- | --- | --- |
| Model | Describe the stochastic process | State space, transition graph, intensities, derived fields |
| Payments | Describe the financial consequences of the process | State rates, transition lumps, scheduled events, duration events |
| Query | Describe the desired mathematical results | Occupancy, exposure, claims, present values |
| Execution | Determine how to obtain those results | Forward propagation, accumulators, storage, JAX or Pallas |

Initial conditions, projection horizon, numerical resolution and policy data bind a query to a particular computation. The user controls the mathematical specification and numerical accuracy requirements. Jact owns the execution strategy within those constraints.

Queries should be reusable across compatible models, payment declarations and portfolios. They should not contain device-specific scheduling or implementation details.

## 4. Why reconsider the current view API?

The current cashflow views provide useful abstractions, but each view class encodes a particular combination of more elementary operations.

| Existing view | Conceptual operation |
| --- | --- |
| `Raw()` | Group by payment component |
| `Raw(name)` | Select one payment component |
| `Group(members)` | Select and aggregate a set of components |
| `Total()` | Aggregate over all payment components |
| `ByState()` | Group by attributed state |
| `ByKind()` | Group by payment kind |
| `weight=...` | Reweight payment contributions |
| `terminal=True` | Accumulate over the projection instead of recording intervals |

These operations are not generally composable. For example, grouping simultaneously by component and state, selecting transitions within a group, or giving each output its own recording frequency requires additional functionality. Meanwhile, the separate probability reducer interface expresses another family of mathematical quantities using a different grammar.

Extending the current design by adding more view classes risks a proliferation of specialized combinations. A unified query algebra instead makes selection, grouping, weighting and temporal reduction independently expressible.

The existing term *view* can remain useful, but with a different meaning: a named, reusable query expression, rather than a fixed aggregation class.

## 5. Mathematical foundations: queryable measures

Let $X_t$ denote the state of a policy at time $t$, and $D_t$ its duration in that state. Let $p_i(t,\mathrm{d}d)$ denote the probability measure of being in state $i$ with duration in $\mathrm{d}d$.

The query language should be built around mathematical measures, rather than internal solver arrays.

### 5.1 Occupancy

$$
p_i(t,A)=\Pr(X_t=i, D_t\in A).
$$

Occupancy is a probability stock at a particular time. Integrating over duration gives the usual state probability. Restricting the duration domain gives, for example, the probability of being disabled for at least two years. Weighting by duration gives a duration moment.

The measure includes both continuous probability mass and exact point masses, and must account for any explicitly requested duration-tail approximation. It is not synonymous with the solver's continuous density array.

### 5.2 Transition flow

For an intensity $\mu_{ij}(t,d)$, the expected transition measure is

$$
\nu_{ij}(\mathrm{d}t,\mathrm{d}d)
= p_i(t,\mathrm{d}d)\,\mu_{ij}(t,d)\,\mathrm{d}t.
$$

Integrating this measure gives the expected number of transitions from $i$ to $j$ in the relevant time and duration domain. In a recurrent disability model, this may exceed one; it is not the probability of ever becoming disabled.

The discrete numerical realization must use the solver's actual transition contributions, including its competing-risk and same-step transition treatment, rather than independently reconstructing a naive rate-times-step approximation.

### 5.3 Exposure

$$
\eta_i(\mathrm{d}t,\mathrm{d}d)=p_i(t,\mathrm{d}d)\,\mathrm{d}t.
$$

Integrating exposure gives expected time spent in a state. Exposure is derived from occupancy, but is sufficiently important to merit a convenient public query source. It should use the numerical method's declared time quadrature.

### 5.4 Payments

Let $B_k(t)$ denote cumulative payments for component $k$. The expected payment measure is

$$
C_k(\mathrm{d}t)=\mathbb{E}[\mathrm{d}B_k(t)].
$$

It is derived from occupancy, transitions and payment events. The existing payment declarations (`StateRate`, `TransitionLump`, `ScheduledEvent`, `DurationEvent`) remain the source of the payment semantics. Contributions can be attributed to component, kind, state, transition and, where meaningful, duration.

The expected present value for a deterministic or policy-specific discount weight $v(t)$ is

$$
\mathrm{EPV}_k=\int_{[0,T]} v(t)\,C_k(\mathrm{d}t),
$$

with endpoint and event treatment defined by the numerical contract.

These sources behave like virtual tables in a query language. They are logical objects, not datasets that must be fully materialized before filtering or aggregation.

## 6. A typed actuarial query algebra

The initial language should be deliberately small. The objective is mathematical composability, not a general-purpose SQL implementation.

| Operation | Meaning |
| --- | --- |
| `occupancy()` | Select the occupancy measure |
| `transitions()` | Select the transition-flow measure |
| `exposure()` | Select the exposure measure |
| `cashflows()` | Select the expected payment measure |
| `where(...)` | Restrict the contributing domain |
| `group_by(...)` | Retain selected categorical dimensions |
| `weight(...)` | Multiply contributions by an admissible weight before reduction |
| `sample(...)` / `at(...)` | Observe a stock at specified times |
| `interval(...)` | Accumulate flow contributions in recording intervals |
| `cumulative(...)` | Accumulate flow contributions up to specified times |
| `total()` | Accumulate a flow over the projection horizon |
| Arithmetic | Compose compatible reduced result expressions |

Source arguments such as `occupancy(state="disabled")` can serve as convenient shorthand for restrictions. Grouping and weighting should have a canonical semantic order: restrictions and contribution-level weights precede aggregation, independently of the surface syntax used to describe them.

The algebra must distinguish stocks from flows. Sampling an occupancy measure returns probability; summing probability snapshots does not produce exposure. Conversely, payments accumulated over a period are not instantaneous snapshots. Invalid combinations should be rejected rather than silently interpreted.

Potential grouping and restriction dimensions include state, source state, target state, payment component, payment kind and duration. Their applicability depends on the source. Time is controlled by temporal operators, and policy is retained by default. Duration ranges and bins should be distinguished from categorical grouping, and exact point masses must be handled correctly.

Result arithmetic requires explicit rules for shape and dimension alignment, units, broadcasting and division by zero. A nonlinear operation on expected values must not be confused with the expectation of a nonlinear pathwise payoff.

## 7. Proposed Python interface

The examples below are illustrative API proposals, not currently implemented functionality. A Python expression API is preferable to literal SQL: it can be typed, composed, reused, and combined with JAX-compatible callables.

### 7.1 Querying a model

```python
from jact import query as q

result = model.solve(
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
    cashflows=cashflows,
    select={
        "probability": q.occupancy()
            .group_by("state").sample(every=12),
        "cashflows": q.cashflows()
            .group_by("component").interval(every=12),
        "pv": q.cashflows().weight(discount).total(),
    },
    age=ages,
)
```

This unified selection replaces the conceptual split between `probability` and `cashflow_views`. Each selected expression specifies the desired output. `every` is measured in solver steps in these examples; `at` is measured in model time units. A final API should make that distinction explicit.

### 7.2 Reusable actuarial expressions

```python
benefits = q.cashflows(component=["disability", "death"])
disabled = q.occupancy(state="disabled")

valuation = q.Query(
    pv_benefits=benefits.weight(discount).total(),
    pv_by_component_state=benefits
        .group_by("component", "state").weight(discount).total(),
    annual_benefits=benefits.interval(every=12),
    disability_probability=disabled.sample(every=12),
    long_term_disability=q.occupancy(
        state="disabled", duration=(2, None),
    ).sample(every=12),
    disability_exposure=q.exposure(state="disabled").total(),
    expected_claims=q.transitions(
        source="healthy", target="disabled",
    ).total(),
)
```

A query can be reused across compatible intensity assumptions:

```python
baseline_result = baseline.solve(query=valuation, **inputs)
stress_result = stress.solve(query=valuation, **inputs)
```

The conditional mean duration in disability illustrates result composition:

```python
mean_duration = (
    disabled.weight(lambda t, d: d).sample(every=12)
    / disabled.sample(every=12)
)
```

The numerator and denominator may be computed jointly without emitting the full duration distribution. This expression is undefined when disability probability is zero; the algebra must specify the corresponding result or require a safe division operation.

### 7.3 Independent recording schedules

```python
select = {
    "monthly_cf": q.cashflows().interval(every=1),
    "annual_probability": q.occupancy()
        .group_by("state").sample(every=12),
    "pv": q.cashflows().weight(discount).total(),
    "final_probability": q.occupancy()
        .group_by("state").at(30),
}
```

The numerical solver advances on one projection grid. Each result has its own emission schedule and accumulation requirements. The initial implementation may require grid-aligned observation times; off-grid interpolation or integration should not be implicit.

A probability snapshot may include time zero, while a cashflow interval has its own event and endpoint convention. The result should carry enough metadata to distinguish these meanings.

## 8. Logical and physical planning

The experimental branch already provides much of the foundation for this architecture. The proposed query layer should extend the existing planning system rather than create a second solver stack.

```mermaid
flowchart TD
    A[Model, payments, initial conditions, query] --> B[Bind and validate query expressions]
    B --> C[Logical query IR and optimization]
    C --> D[Logical numerical plan]
    D --> E[Physical execution plan]
    E --> F[General JAX]
    E --> G[Pallas GPU]
    E --> H[Future blocked CPU or other engines]
    F --> I[Shared result assembly]
    G --> I
    H --> I
```

### 8.1 Binding and logical query planning

A query is normalized into an immutable intermediate representation. Binding resolves names, checks dimension and measure compatibility, identifies required fields and payment components, and determines the requested output structure.

Logical optimization identifies common expressions, compatible reductions, required numerical quantities, and dependencies on state, duration, policy and time. The logical numerical plan translates these into solver requirements without committing to device-specific layouts or scheduling.

### 8.2 Physical planning

The physical planner determines how to satisfy those requirements: state storage, callback evaluation contexts, kernel fusion, accumulator lifetimes, recording buffers, checkpoints, batch partitioning and engine selection.

The same logical query should run on the general JAX engine and any compatible accelerated engine. Unsupported operations should produce a clear diagnostic or a documented fallback, rather than an altered interpretation of the query.

### 8.3 Optimization opportunities

**Payment pruning.** If only one of thirty declared payment components is requested, the remaining components need not be evaluated unless they are otherwise required. Their fields and shared payment cores can also be pruned according to dependencies. Declaration validation and execution pruning are distinct operations.

**Shared computation.** Multiple cashflow outputs may reuse the same underlying payment contributions. For example, a death benefit contribution can feed a discounted terminal accumulator, a discounted total across all benefits and an undiscounted annual stream. Compatible weights and reductions may be shared as well.

**Demand-driven storage.** Infer required state information from the complete query: marginal probability, exact point masses, duration-resolved probability, duration moments or transition flows. This generalizes the existing compact-storage decisions based on probability reducer types. A moment-only query does not in itself guarantee that the forward duration grid is unnecessary; the dynamics and callbacks may still require it.

**Output fusion.** Terminal valuations need not materialize monthly cashflow streams. Probability snapshots need not expose the full duration grid when only occupancy is requested. Multiple recording schedules should share the same evolution when doing so is valid and efficient.

**Field and callback reuse.** Evaluate derived fields, grouped intensities and shared payment cores once per compatible evaluation context. Context includes numerical phase, state or event attachment, duration and policy scope. Reuse must respect callback locality and dependencies.

### 8.4 The essential distinction: query restrictions are not model restrictions

Selecting only the disabled state does not mean the healthy state can be discarded. Selecting transitions into death does not eliminate transitions between living states. Unobserved parts of the process may determine the requested quantities.

The planner must distinguish output dependencies from dynamical dependencies. It may prune unreachable states or observational computations when equivalence is established, but must not alter the underlying stochastic process merely because a query does not directly observe it.

## 9. Numerical and execution contracts

The optimizer must preserve the mathematical meaning of the query and the established numerical conventions. In particular:

- State-rate and transition-lump contributions use the existing midpoint weighting convention, whereas scheduled and duration events use the existing left-endpoint convention. Discounting must happen before temporal aggregation at the appropriate contribution time.
- Probability includes exact initial point masses. Duration restrictions and moments must specify how compressed tails are treated. If a query requires information discarded by a requested approximation, the engine must reject it or explicitly define the approximate interpretation; it must not claim exact duration resolution.
- Arbitrary JAX callbacks may depend on the full batch or duration grid. The experimental pointwise locality promise is not implied by output shape. Callback contexts and the semantics of collective operations must be preserved.
- Query expressions, dimensions, schedules and topology should be static where needed for JAX tracing. Policy values, initial masses, durations and eligible parameter arrays should remain runtime PyTree operands.
- Algebraic rewrites must preserve semantics under the declared numerical accuracy contract. Different accumulation orders may produce small floating-point differences; equivalence does not imply bitwise equality.
- A query must distinguish expected values from pathwise random quantities. First moments alone cannot answer arbitrary path-dependent, nonlinear or higher-moment questions.

These are semantic constraints on the optimizer, not merely implementation details.

## 10. Results, prepared queries and explainability

Results should expose named arrays or structured JAX PyTrees, with static metadata describing their dimensions, coordinate order, units where known, and time semantics. For example, a terminal present value has shape `(policy,)`; annual occupancy grouped by state has shape `(time, policy, state)`. Existing result formats can be preserved through compatibility adapters.

A labeled result interface need not imply conversion to a dataframe or host-side array container. JAX transformation compatibility remains a priority.

A longer-term prepared-query interface could separate structural planning from runtime data binding:

```python
prepared = model.prepare(
    query=valuation,
    cashflows=cashflows,
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
)

result = prepared.execute(age=ages, salary=salaries)
```

Physical specialization may still depend on runtime array shapes, dtypes, devices and transformation context. Preparation need not imply that every executable has already been compiled.

The experimental solver's `explain()` facility should evolve into a general query-planning diagnostic. A logical explanation should show selected sources, required payment components and fields, dynamical dependencies, output dimensions and recording schedules. A physical explanation should report the chosen engine, fallback reasons, state storage, memory estimates, accumulation strategy and shared computations. If a decision requires runtime tracing or hardware information, that dependency should be visible rather than guessed.

## 11. Beyond the forward solver

Once actuarial questions become the computation interface, Jact can eventually support questions that require different numerical methods.

| Quantity | Potential computational strategy |
| --- | --- |
| State probabilities | Forward probability propagation |
| Expected cashflows and exposure | Forward propagation with rewards |
| Expected present values | Forward propagation with weighted accumulators |
| Conditional prospective reserves | Backward valuation or equivalent conditional forward calculations |
| First-passage probabilities | Augmented or killed process |
| Variance of present value | Higher-order moment equations |
| Parameter sensitivities | Automatic differentiation where supported |

For instance, a prospective reserve in a semi-Markov model is generally conditional on both state and duration:

$$
V_i(t,d)=\mathbb{E}\left[\int_t^T v(t,s)\,\mathrm{d}B(s)\mid X_t=i,D_t=d\right].
$$

A future query might express this as `q.reserve(state="disabled", component="benefit").at(10)`, with an explicit duration domain and valuation basis. This quantity is not the same as the unconditional present value of the remaining cashflows. The compiler must recognize its different requirements.

These are extensions to the mathematical and numerical capabilities, not features obtained automatically by introducing query syntax. The language should leave room for them without committing to an overly general expression system today.

## 12. Evolution of the current codebase

| Existing module | Proposed direction |
| --- | --- |
| `cashflows.py` | Preserve payment declarations; retain legacy view constructors |
| `probability.py` | Preserve existing reducers and custom reducer escape hatch |
| `query.py` (new) | Public immutable, typed query expressions |
| `_query_ir.py` (new) | Normalized expression representation and query requirements |
| `_cashflow_ir.py` | Preserve payment IR; generalize aggregation and output requirements |
| `_planning.py` | Bind query requirements into the existing logical numerical plan |
| `_physical.py` | Plan storage and execution based on complete numerical requirements |
| `result.py` | Assemble named outputs with consistent dimension metadata |
| `experimental.py` | Integrate query execution with existing dispatch and diagnostics |

This is a conceptual module layout, not a requirement to introduce every file or abstraction at once.

### Incremental delivery

1. **Specify the algebra.** Define the measures, legal operations, time semantics, dimensions, weighting order, numerical equivalences and callback contracts before settling the fluent Python syntax.
2. **Lower existing outputs.** Introduce a private normalized output representation for the existing probability reducers and cashflow views. Preserve their behavior, validation, defaults and result shapes. Keep arbitrary custom reducers on the conservative path.
3. **Expose the initial query API.** Support the subset of expressions already realizable by the numerical engines. Verify equivalence with the legacy API on the general JAX path and explicitly supported GPU workloads.
4. **Optimize jointly.** Add safe payment and field pruning, shared accumulation, combined categorical grouping and requirement-driven storage. Introduce optimizations only with reference comparisons and measured performance evidence.
5. **Add foundational measures and scheduling.** Implement transition counts, exposure, duration-restricted occupancy, moments and independent emission schedules, each with explicit numerical semantics and capability checks.
6. **Extend the execution interface.** Add prepared queries, richer explanations and new numerical methods when their use cases and contracts are understood.

The existing API can serve as a compatibility layer. For example, `cf.Total(weight=discount, terminal=True)` lowers to `q.cashflows().weight(discount).total()`, while `cf.ByState()` lowers to grouping by attributed state and recording at the legacy interval. Legacy `ByState` uses the reachable-state order and includes zero-valued groups for reachable states without contributions; preserving these details is part of compatibility.

### Acceptance criteria

The migration should demonstrate that:

- Legacy and equivalent query outputs agree within the existing numerical tolerances, including endpoint events, point masses and duration compression.
- Adding an observational output does not change the process being modeled or materially change other results beyond declared numerical tolerances.
- Selected payments do not force unrelated payment evaluation, while shared dependencies remain correct.
- Weighted terminal values reconcile with corresponding streams weighted at the contribution level, rather than at arbitrary reporting endpoints.
- JIT reuse, autodiff, structured inputs and existing result contracts remain intact where promised.
- Explicit accelerated execution tests demonstrate real accelerated coverage, not merely successful fallback.
- Explain diagnostics accurately describe the actual plan, including unsupported requests, approximation choices and resource estimates.

## 13. Open design questions

Before committing to the public API, several decisions deserve particular attention:

- Should `select=` be the canonical solve argument, with `Query` as a reusable equivalent, or should `query=` be the sole public entry point?
- How should dimensions be represented in the type system and result metadata? Should grouping produce dense arrays with static coordinates, mappings, or both through explicit adapters?
- Should time schedules be expressed in model time, solver steps, or both through distinct constructors?
- What is the admissible contract for duration-dependent and state-dependent query weights, including point masses, tail approximations and event contexts?
- How much expression arithmetic belongs in the first public release, and which operations require explicitly defined alignment and zero-denominator handling?
- How should query planning interact with user-declared approximation tolerances, custom reducers and callback locality guarantees?
- What must be known at query construction, model binding, runtime specialization and execution respectively?

The first milestone is not an exhaustive actuarial query language. It is a coherent, extensible algebra and a single planning path that can explain and reproduce today's functionality while making tomorrow's functionality easier to add.

## 14. Relationship to the experimental branch

This proposal builds on the architecture already present in [`perf/gpu-solver-throughput`](https://github.com/stojl/jact/tree/perf/gpu-solver-throughput), particularly:

- [Execution architecture and feature parity roadmap](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/notes/design/execution_roadmap.md)
- [GPU execution plan](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/notes/design/gpu_execution_plan.md)
- [Logical planning (`_planning.py`)](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_planning.py)
- [Physical planning (`_physical.py`)](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_physical.py)
- [Cashflow IR (`_cashflow_ir.py`)](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_cashflow_ir.py)
- [Cashflow valuation design](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/notes/design/cashflow_valuation.md) and [valuation and accumulation notes](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/notes/design/valuation_and_accumulation.md)
- [Current API specification](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/docs/api_spec.md)

The existing separation of logical planning, runtime PyTrees, storage decisions, engine dispatch and result assembly is the foundation. The missing abstraction is the language that communicates actuarial intent to those layers.

---

## Conclusion

Jact should be to actuarial computation what a database engine is to relational data: the user describes the problem, and the engine determines how to solve it.

The model describes what can happen. The payments describe what is paid. The query describes what we want to know. The execution plan describes how the answer is obtained.

The user owns the first three. Jact owns the fourth.

**Jact — a declarative, differentiable actuarial computation engine.**

# Jact: pointwise mathematics, queries, planning and execution

*Architecture proposal — December 2026*

The [Jact development roadmap](roadmap.md) supersedes the proposed phase
order in section 10. GPU stabilization and private query planning come
first. The XGBoost example in section 5 is deferred.

> Declare the model. Query the mathematics. Let Jact plan and execute.

## 1. Vision

Jact is evolving from a high-performance semi-Markov forward solver into a **declarative, differentiable computation engine for multi-state stochastic processes**.

The GPU work has made this direction increasingly clear. Persistent kernels, shared callback sampling, state-specific storage, grouped fitted models, output planning and policy partitioning all exploit knowledge of the actuarial problem that a general-purpose numerical compiler does not possess. They are not isolated optimizations: they are components of an actuarial compiler.

The next architectural step is to make the public mathematical interface reflect this internal development. Users should describe local model functions and the mathematical quantities they want to evaluate. Jact should determine the required numerical information, choose a numerical algorithm, and organize its execution for the available hardware.

This note develops the architectural direction of [the declarative query design](declarative_query_design.md), emphasizing the pointwise function contract, structured fitted predictors, and the relationship between mathematical semantics and execution. All new public interfaces shown below are proposals, not currently implemented APIs.

## 2. Four pillars

| Pillar | Responsibility | Question answered |
| --- | --- | --- |
| Pointwise model functions | Define intensities, payments, derived quantities and weights | What governs the process? |
| Query algebra | Describe mathematical quantities of interest | What do we want to know? |
| Planning and optimization | Determine required information, numerical algorithms and execution strategies | How can we obtain the answer? |
| Execution | Run the selected computation and return structured results | How do we compute it efficiently on this hardware? |

```mermaid
flowchart TD
    M[Pointwise model and payments] --> L[Logical plan]
    Q[Actuarial query] --> L
    L --> N[Numerical plan]
    N --> P[Physical plan]
    P --> J[General JAX]
    P --> C[Multicore CPU / JAX]
    P --> G[Pallas GPU]
    J --> R[Structured results]
    C --> R
    G --> R
```

This resembles the separation in SQL between a declarative query, a logical plan and a physical execution plan. The difference is that Jact queries a stochastic model rather than a collection of stored relations. It must determine the mathematical information necessary to answer the query, often without materializing the underlying probability distributions or contribution streams.

The user owns the model, payments and query. Jact owns the execution plan, subject to explicit user constraints on numerical accuracy, approximation and hardware.

## 3. Pointwise mathematical functions

### 3.1 The canonical contract

The mathematical primitives should be functions evaluated for one policy at one point in the stochastic process. For example, an intensity is

$$
\mu_{ij}(t,d,x;\theta),
$$

where $t$ is projection time, $d$ is duration in the source state, $x$ is the policy's covariate structure, and $\theta$ is shared model data or parameters.

The current vectorized interface requires the model author to understand policy and duration broadcasting conventions. For example:

```python
def recovery(t, d, *, age):
    return jnp.exp(-3.0 - 0.02 * (age[:, None] + t) - 0.5 * d)
```

A pointwise interface makes the function a direct transcription of the mathematical expression:

```python
def recovery(t, d, *, age):
    return jnp.exp(-3.0 - 0.02 * (age + t) - 0.5 * d)
```

The second function does not know how many policies or duration cells are being evaluated. It does not own the execution dimensions. Jact does.

A pointwise function receives scalar coordinates and one policy's input structure, and returns a scalar intensity or payment for a single attachment. Grouped callbacks may return a fixed vector or PyTree of related quantities. Intrinsic feature dimensions are unrestricted by the pointwise contract, subject to the selected backend's capabilities. Neural network features, tree nodes, feature matrices and model parameters are not execution axes.

### 3.2 A uniform function model

Use the same contract for intensities, state-rate payments, transition payments, event payments, derived fields and query weights. Let a callback declare only the arguments it needs.

```python
def mortality(t, *, age):
    return jnp.exp(-10.0 + 0.08 * (age + t))


def recovery(d, *, occupation_effect):
    return jnp.exp(-1.0 - 0.5 * d + occupation_effect)


def disability_benefit(*, salary):
    return 0.6 * salary


def waiting_period(d, *, benefit):
    return jnp.where(d >= 1.0, benefit, 0.0)


def discount(t, *, interest_rate):
    return jnp.exp(-interest_rate * t)
```

Omitting `d` is a declaration that the function has no direct duration dependence. Transitive dependence through derived fields must also be considered. A function accepting both `t` and `d` may nevertheless be independent of one of them; signature analysis is conservative, while safe traced dependency analysis may discover more.

### 3.3 Batching is a transformation, not a user obligation

For general JAX execution, Jact can construct the required batched evaluator using `vmap`. For example:

```python
def recovery(t, d, age):
    return jnp.exp(-3.0 - 0.02 * (age + t) - 0.5 * d)

by_duration = jax.vmap(recovery, in_axes=(None, 0, None))
by_policy = jax.vmap(by_duration, in_axes=(None, None, 0))
evaluate_grid = jax.jit(by_policy)

# (number_of_policies, number_of_duration_samples)
rates = evaluate_grid(t, durations, ages)
```

This example illustrates the transformation, not a requirement to use this exact nesting in the final implementation. The planner can instead vectorize one axis, broadcast an invariant result, evaluate a paired vector of exact point durations, or choose another layout. Structured policy covariates require a PyTree of mapped axes; shared parameters are unmapped. A per-policy duration coordinate must be paired with the corresponding policy rather than cross-product mapped.

Policy and shared input roles should be explicit at the binding boundary, particularly for arrays of neural network parameters or fitted trees whose first dimension might otherwise be mistaken for a policy axis. Runtime parameter values must not accidentally become static compilation keys.

### 3.4 Locality and purity

Under the pointwise contract, a callback must be pure and may depend only on its declared inputs, local coordinates and permitted shared parameters. Its value must be invariant to unrelated policies, padding, duration-grid width, ordering and device placement. A callback that closes over portfolio-wide data or performs collective computations does not automatically satisfy this contract merely because it accepts scalar arguments.

This contract makes independent policy sharding, duration tiling and progressive grids semantically safe for supported callbacks. It also removes the need to reconstruct singleton semantics from manually vectorized functions when lowering to Pallas.

Existing grid-aware or portfolio-aware functions remain useful. Retain an explicit legacy/general callback mode with its full logical context; do not silently reinterpret existing vectorized callbacks as pointwise ones. Reject or route unsupported transformations and placements according to their actual semantics.

### 3.5 Pointwise semantics do not require pointwise execution

This is a central design invariant:

> Every optimized local predictor has well-defined pointwise semantics, but it need not be executed pointwise.

Jact should support a semantic pointwise reference and, where useful, a specialized bulk evaluator or preparation strategy that computes the same mathematical function. Ordinary functions require no special machinery. Structured predictors can expose additional information that Jact cannot infer from an opaque callable.

Moving to pointwise functions is not itself a performance guarantee. Manually vectorized and `vmap`-vectorized JAX may compile to essentially identical operations. The expected benefit comes from enabling more effective specialization, precomputation, memory layout and execution planning.

## 4. Dependency-aware model compilation

### 4.1 Evaluation scopes

Track the dependencies of each expression as a set of coordinates rather than assigning a single hard-coded evaluation strategy. For the common forward solver, the relevant coordinates are policy $x$, time $t$ and duration $d$. Shared parameters $\theta$ are runtime operands that remain invariant across these axes within a solve.

| Example dependencies | Reuse opportunity |
| --- | --- |
| $f(\theta)$ | Across all policies, times and durations |
| $f(x,\theta)$ | Across time and duration for one policy |
| $f(t,x,\theta)$ | Across duration at a fixed policy and time |
| $f(d,x,\theta)$ | Across time for a fixed policy and duration sample |
| $f(t,d,x,\theta)$ | No general coordinate reuse |

A dependency set can also be independent of policy, for example $f(t)$ or $f(d)$. This is important: the five common scopes are examples, not an exhaustive enumeration. More coordinates can be added later for scenarios, conditioning variables or other model families.

Jact's derived-field graph is a natural starting point. Dependency analysis can begin with explicitly declared arguments and transitive field dependencies, then expand to conservative Jaxpr analysis for pure supported operations. Reuse must respect context, scope, dtype and runtime operands; it must not depend on accidental equality of shapes or current parameter values.

### 4.2 Dependency is not placement

The logical dependency set specifies when a value *may* be reused. It does not require the physical planner to store it. Recomputing a cheap expression may cost less than loading it from global memory; retaining a large table may reduce occupancy or increase register spills.

For each expression, the planner should consider evaluation cost, reuse frequency, storage size, memory traffic, compile cost and backend capability. Candidate strategies include inline fusion, loop-invariant evaluation, bounded precomputation, compressed lookups and ordinary JAX evaluation outside a persistent kernel.

The recent shared sampling abstraction is essential here. Midpoint and left-edge clocks, exact initial points, duration targets, duration cutoffs and same-step arrivals are different numerical contexts. A value may only be shared when its actual arguments and semantics are compatible. The predictor's mathematical duration coordinate should not be confused with a physical cohort slot or a clamped payment/intensity coordinate.

## 5. Structured predictors: the XGBoost example

A particularly instructive use case is a fitted ensemble of approximately 30–80 depth-two XGBoost trees, decomposed according to time, duration and policy covariate dependence. The existing XGBoost-to-JAX library already exploits representative duration points at the individual-tree level. Jact should preserve that work rather than flattening every predictor into an opaque cell-level expression.

For an illustrative additive raw-margin decomposition, suppose

$$
\eta(t,d,x)=\beta_0+f(x)+g(t,x)+h(d,x)+k(t,d,x),
\qquad \mu(t,d,x)=\exp\{\eta(t,d,x)\}.
$$

Here $k$ represents any remaining joint dependence. If the fitted model is fully separable on the log-intensity scale, $k=0$. The actual decomposition and link must match the fitted model; Jact must not infer additivity or a log link simply because a model uses trees.

### 5.1 Preserve existing representative-point optimization

For ordinary numerical trees, each duration split partitions the input domain. A tree can be evaluated at representative points whose predictions reproduce its values at the relevant duration samples. The partitions for individual trees can differ. The ensemble partition is their common refinement, potentially with fewer regions after exact equivalences are established.

There are two distinct optimization levels:

- **Tree-level evaluation:** evaluate each tree only at its required representative points, as the existing converter already does.
- **Ensemble-level consumption:** optionally assemble a combined prediction table or another efficient representation that can be consumed repeatedly by the solver.

The second does not replace the first. Its value depends on how much the predictions are reused and how many distinct intervals the combined representation has.

The key distinction is between probability and prediction coordinates:

| Coordinate set | Purpose |
| --- | --- |
| Probability grid | Retain and propagate the required cohort mass |
| Intensity sampling grid | Evaluate or recover the required hazard values |
| Payment sampling grid | Evaluate financial contributions |
| Query schedule | Emit requested observations and integrals |

Many probability cells may share a single intensity prediction. This does **not** justify merging their probability masses: cohorts can cross future split thresholds at different times, and other payments or queries may distinguish their durations.

### 5.2 Prepared predictors

A generic optional protocol could expose a pointwise reference plus an optimized evaluator. The following illustrates the conceptual responsibilities, not a committed interface:

```python
class Predictor:
    def __call__(self, t, d, policy, params):
        """Pointwise mathematical reference."""
        ...

    def prepare(self, inputs, sampling):
        """Optional JAX-compatible preparation for a bound sampling plan."""
        ...

    def evaluate_prepared(self, prepared, t, d, context):
        """Equivalent prediction in a specified numerical context."""
        ...
```

The prepared representation could contain runtime arrays, static index maps and a small evaluator. It should be compatible with JAX transformations when those are advertised; mutable caches of traced values should be avoided. The planner can choose the pointwise reference when preparation is unsupported or unprofitable. A specialized `vmap` rule may also be useful in the converter, but it does not automatically create a Pallas lowering or derivative rule.

Jact should not depend directly on XGBoost. The converter should remain a general library exposing JAX callables and optional structural metadata, such as split dependencies, representative samples, breakpoint mappings and raw-margin evaluation. The same protocol could support splines, GAMs, GLMs, tabulated intensities and neural additive models.

### 5.3 Execution of a separable predictor

Where the decomposition permits it, prepare the covariate margin once per policy, evaluate the time margin once per relevant step, and reuse the duration margin on the canonical duration samples. The regular-grid inner loop becomes approximately:

```python
eta = intercept + policy_margin + time_margin + duration_margin[index]
hazard = jnp.exp(eta)
```

For a log-additive model, an optional factorized representation can reduce the hot path further:

```python
hazard = step_factor * duration_factor[index]
```

This requires checking overflow, underflow, rounding and the fitted objective. Applying the exponential to a combined margin is the reference unless the factorized representation meets the numerical contract. The intercept or base margin must be included exactly once. Preserve split comparisons, missing-value routing, categorical handling where applicable, feature transformations, prediction dtype and exact initial durations.

For a 360-step projection, there are about 65,000 live regular duration cell-steps per policy in an ideal growing grid. An illustrative 60-tree ensemble with 20 covariate-only, 20 time-dependent and 20 duration-dependent trees needs about 3.9 million tree evaluations if all are evaluated at every cell-step. Evaluating each on its natural coordinate set requires about 14,420 tree evaluations before representative-point compression. This is roughly 270 times fewer tree evaluations, **not** a measured solver speedup. It assumes no joint trees and excludes exact-point samples, other contexts, memory traffic and propagation.

### 5.4 Pallas implications

The current Pallas callback lowerer specializes a singleton Jaxpr and expands small feature-axis operations into scalar expressions. Shallow static trees expressed with comparisons and Boolean `where` selections are plausible candidates for direct fusion. General traversal based on gathers, loops or large dynamically indexed node arrays may exceed current operation support or scalar expansion limits. The combined callback budget and actual register pressure need measurement.

A prepared predictor allows the persistent kernel to consume a compact representation without tracing the entire bulk inference graph inside each duration-cell expression. Implement this first as a narrow private experiment: bind one structured predictor, use existing sampling contexts, and compare its full solve against the ordinary reference. In particular, account for the exact initial point whose duration is not on the regular grid.

If all competing outgoing hazards share identical values across a group of duration samples, the planner may also reuse compatible competing-risk transition coefficients. This requires the common refinement of the complete hazard vector and the relevant numerical context, not merely equality of one intensity. Probability propagation itself remains subject to its own information requirements.

## 6. The actuarial query algebra

The underlying semi-Markov process is $Y_t=(X_t,D_t)$. A compact forward query algebra can be built around mathematical measures:

| Source | Meaning |
| --- | --- |
| Occupancy $P_t(i,\mathrm{d}d)$ | State and duration mass at a fixed time |
| Exposure $A_i(\mathrm{d}t,\mathrm{d}d)=P_t(i,\mathrm{d}d)\mathrm{d}t$ | Expected time spent in a state |
| Transition flow $N_{ij}(\mathrm{d}t,\mathrm{d}d)$ | Expected counts of transitions, marked by source duration |
| Payment measure $C_k$ | Signed expected contributions from declared payments |

For normalized initial distributions the occupancy measure is a probability measure; non-unit initial masses scale these quantities. In the continuous-time model, the transition measure satisfies $N_{ij}(\mathrm{d}t,\mathrm{d}d)=\mu_{ij}(t,d)P_{t-}(i,\mathrm{d}d)\mathrm{d}t$. The implementation should use the actual transition contributions of its numerical scheme, including compatible same-step transitions, rather than a separate endpoint-hazard approximation.

Most current quantities are linear functionals of these measures:

$$
Q_f(M)=\int f(z)\,M(\mathrm{d}z).
$$

Payments are derived measures from exposure, transition flows and scheduled or duration-triggered event contributions. Existing payment declarations should remain the way to describe the financial model.

### 6.1 Typed operations

| Stage | Operations | Semantics |
| --- | --- | --- |
| Measure expression | `where`, `weight`, `group_by` | Restrict, weight and partition contributions |
| Stock evaluation | `at`, `sample`, `integrate_time` | Observe occupancy or integrate it into exposure |
| Flow evaluation | `interval`, `cumulative`, `total` | Accumulate contributions over time |
| Result expression | arithmetic, `ratio`, `sum` | Combine evaluated quantities over compatible axes |

Groups should have static domains initially. Observation schedules should be expressed in model time units, independently of numerical step resolution. The binder must define interval endpoint and event ownership conventions explicitly, including time-zero and horizon events, and preserve the existing settlement conventions in compatibility mode. Unsupported off-grid observations should be rejected rather than silently shifted.

Use named result axes and static coordinate metadata alongside ordinary JAX arrays. Keep requested schemas stable when unreachable states can be pruned; distinguish unknown states from declared zero-valued groups. Make aggregation precision and zero-denominator behavior explicit.

A restriction filters what is observed, not which states can participate in model dynamics. A duration-sensitive query must account for all represented mass, including exact points and compressed tails, or reject an incompatible approximation. No optimization should introduce an undisclosed numerical approximation.

### 6.2 Linear integrals and nonlinear results

For example, the conditional mean duration in disability is the ratio of a duration-weighted occupancy integral and the disability probability:

```python
disabled = q.occupancy(state="disabled")
prob = disabled.sample(every=1.0)
moment = disabled.weight(q.duration).sample(every=1.0)
mean_duration = q.ratio(moment, prob, on_zero="nan")
```

The two linear quantities may be computed together, and the ratio evaluated afterwards. A portfolio ratio should aggregate its numerator and denominator separately; averaging individual ratios is not generally equivalent. Similarly, squaring an expected present value does not compute the second moment of the random present value.

Reserves, first-passage probabilities and higher moments will need distinct mathematical query families. The architecture should make room for backward algorithms, augmented states, adjoints and other techniques without forcing them into the forward integral algebra. A transition count is not the probability of ever making that transition.

## 7. Planning: logical, numerical and physical

Separate the question of what information is required from how it is represented numerically and where it is executed. These are responsibilities, not a mandate to create a separate framework or pass for every row in the table.

| Layer | Decisions |
| --- | --- |
| Logical planning | Bind model and query; resolve coordinates, dependencies, payment tasks, group domains and output schemas; identify reusable expressions and information requirements |
| Numerical planning | Choose propagation or valuation algorithm, sampling contexts, contribution producers, state representation, quadrature, accumulation and explicit approximation rules |
| Physical planning | Choose backend, batching and layout, stages, blocking, callback preparation, fusion, resource allocation, device placement and result assembly |

The boundary between numerical and physical planning is particularly useful. Changing from forward propagation to backward valuation changes the numerical algorithm. Moving the same forward recurrence from a CPU scan to a persistent GPU kernel changes physical execution. A duration representation can involve both layers: its mathematical information content is a numerical decision, while its concrete buffer layout is a physical one.

### 7.1 Generalize the existing solver plan

The experimental branch already contains important building blocks for this architecture:

- `_planning.py`: shared `SolverPlan`, model reduction, rows and output leaf descriptions.
- `_derived.py` and `_sampling.py`: field dependencies, context-aware evaluation and reusable logical samples.
- `_cashflow_ir.py`: typed payment tasks, shared cores and aggregation sources.
- `_physical.py`, `_gpu_resources.py` and `_gpu_sharding.py`: storage, scheduling, resource estimates and policy placement.
- `_gpu_callbacks.py`, `_pallas.py` and `solver.py`: callback lowering, persistent execution and the JAX reference scan.
- `experimental.py`: explicit engine selection and `explain` diagnostics.

These are existing mechanisms, not evidence that the full proposed compiler is implemented. In particular, the current plan remains tied to existing probability reducers and cashflow views. Pallas has an opt-in locality contract and a singleton specialization path for current callbacks. The current capability envelope and measured dispatch rules should remain authoritative until expanded by tests and benchmarks.

### 7.2 Numerical contributions

A useful next internal abstraction is a numerical contribution plan. It binds the abstract measures to the existing numerical operations: occupancy snapshots, state exposure, actual transition flows, midpoint payment contributions, left-edge events, exact points and same-step transfers.

A contribution is a logical producer, not an object or array that must be materialized for every duration cell. Query reductions can be fused directly into the recurrence. The plan should carry information about required state and duration resolution, callback context, reduction dimensions and output schedule.

This lets the planner ask *what must be retained for this query?* instead of relying exclusively on checks against a fixed reducer class. A query may need only state mass, selected duration bands, or particular moments. For suitable duration-independent outgoing hazards, moment equations may close and replace a full grid; this is a new numerical algorithm that needs proof and conformance testing, not a generic rewrite for arbitrary models.

### 7.3 Inspectability and reuse

`prepare` and `explain` should become first-class concepts. A plan description should show required measures and outputs, sampling contexts, retained information, approximations, callback evaluation scopes, selected execution strategy, memory estimates and reasons for fallbacks. Clearly distinguish estimates from measurements.

Separate structural plan keys from runtime values. Changes in policy values and fitted parameters should not require replanning or recompilation unless they change structural assumptions, shape, dtype or another required specialization key. Bind initial state structure, horizon, numerical grid, query and callback signatures where appropriate. A prepared plan may still need a later physical specialization once runtime shape and device information are known.

## 8. Execution engines

| Engine | Role |
| --- | --- |
| General JAX | Reference numerical implementation, arbitrary supported JAX operations and differentiation |
| Optimized multicore CPU / JAX | Policy sharding, cache-sized blocks, SIMD-friendly layouts and dependency-aware evaluation |
| Pallas GPU | Persistent fused recurrence, specialized callback evaluation, stages and resource-aware placement |
| Hybrid | Selective precomputation, mixed JAX/Pallas evaluation or reference-based differentiation |

Prefer a shared numerical contract and shared planning infrastructure over separate independent solvers. Pallas capability, precision, transformation support and resource limits must be tested rather than assumed. The general JAX path is a correctness reference, not necessarily a slow path. Pointwise semantics and dependency-aware preparation should benefit both CPU and GPU.

The CPU optimization track should initially use JAX compilation rather than introduce a native CPU implementation. Benchmark explicit policy sharding and cache-sized blocks, then progressive duration grids and layout. Logical CPU devices do not imply physical core affinity. Validate thread oversubscription, bandwidth and NUMA placement separately.

For GPU execution, evaluate direct fusion, dependency-aware preparation, representative-point lookup and chunking on fitted models. Use measured execution and memory costs, including compilation and result assembly, to guide automatic selection. Keep the existing conservative dispatch and explicit unsupported errors until new strategies are validated.

For differentiation, preserve the JAX reference. A hybrid backward pass is an experiment until its derivative semantics and performance are established. Tree predictions are nonsmooth at split thresholds; ordinary feature derivatives are zero almost everywhere for piecewise constant numeric trees. Continuous intensity adjustments, payment parameters and suitable leaf values may nevertheless support useful sensitivities.

## 9. Illustrative user experience

The following shows one possible future interface. Names and signatures are deliberately provisional; the initial condition is bound at preparation, while portfolio covariates and shared discount parameters are supplied at execution.

```python
import jax.numpy as jnp
from jact import query as q

# Pointwise functions: no explicit execution dimensions.
def incidence(t, *, age):
    return jnp.exp(-5.0 + 0.04 * (age + t))


def recovery(d):
    return jnp.exp(-1.0 - 0.5 * d)


def disability_benefit(*, salary):
    return 0.6 * salary


def discount(t, *, interest_rate):
    return jnp.exp(-interest_rate * t)

# Assume model and cashflows have been constructed using these functions.
disabled = q.occupancy(state="disabled")
benefits = q.cashflows(component="disability")
claims = q.transitions(source="healthy", target="disabled")
exposure = q.exposure(state="healthy")

pv = benefits.weight(discount).total()

valuation = q.Query(
    probabilities=q.occupancy().group_by("state").sample(every=1.0),
    long_term_disability=disabled.where(duration=q.ge(2)).sample(every=1.0),
    annual_benefits=benefits.interval(every=1.0),
    liability=pv,
    portfolio_liability=pv.sum("policy"),
    expected_claims=claims.total(),
    annual_incidence=q.ratio(
        claims.interval(every=1.0),
        exposure.interval(every=1.0),
        on_zero="nan",
    ),
)

plan = model.prepare(
    initial="healthy",
    query=valuation,
    cashflows=cashflows,
    horizon=30,
    steps_per_unit=12,
)

# Logical explanation before binding runtime shapes, where possible.
plan.explain()

result = plan.execute(
    age=ages,
    salary=salaries,
    interest_rate=0.03,
)
```

Here positive benefit payments are interpreted as liabilities/outgo by convention. The example uses a fixed numerical resolution but independent query schedules in model time units. The same model and query could run on general JAX, optimized CPU or Pallas when the backend supports the bound plan. Hardware overrides belong to preparation/execution options, not the mathematical query.

## 10. Migration and acceptance criteria

The next major version should establish a consistent semantic foundation without disrupting current GPU work. Introduce narrow vertical slices and retain the existing API until the replacement is demonstrably useful.

| Phase | Deliverable | Acceptance criterion |
| --- | --- | --- |
| A | Explicit pointwise callback mode and shared binder | Parity with equivalent vectorized callbacks across JAX and supported Pallas cases; scalar/PyTree inputs, shared parameters, uneven batches and exact points |
| B | Dependency-aware evaluation | Correct scope reuse across sampling contexts; measurable reduction in work or memory on representative models; no stale values after parameter changes |
| C | Structured predictor experiment | XGBoost reference parity at split boundaries and missing values; preserve representative-duration optimization; measure preparation, compilation, warmed execution and memory |
| D | Private contribution/query IR | Existing probability and payment outputs lower into compatible typed reductions; preserve legacy schemas and event attribution |
| E | Public query expressions | Stable axes, independent schedules, joint grouping, exposure, counts, duration statistics, ratios and portfolio reductions, added incrementally |
| F | Physical optimization | Measured multicore blocking, Pallas resource strategies and adaptive selection; report actual backend and fallback reason |
| G | Broader mathematical algorithms | Reserves, moments, first-passage queries and derivative strategies with independent mathematical and numerical validation |

Continue the current branch's validation work in parallel, particularly final installed-wheel CUDA tests, physical multi-GPU testing, resource estimation calibration and differentiation experiments. Do not equate an implemented placement mechanism with verified multi-device scaling.

Benchmark the pointwise interface against both the existing vectorized reference and the best eligible optimized implementation. Include simple parametric functions, grouped neural networks, shallow XGBoost ensembles, mixed dependency patterns, float32/float64 where supported, and small and large portfolios. Verify numerical results before timing. Measure compilation, first call, warmed throughput, memory, output assembly and derivative performance separately. A benchmark-specific gain does not establish a general automatic dispatch rule.

## 11. Architectural invariants and open decisions

Protect the following invariants:

1. Pointwise mathematical semantics, not necessarily pointwise execution.
2. Mathematical queries do not specify physical layout or hardware.
3. Optimizations preserve the declared semantics and documented numerical contract.
4. Approximations are explicit and inspectable; function compression is distinct from probability compression.
5. All backends share compatible numerical semantics; unsupported features and transformations are reported accurately.
6. Planning is lazy and reusable; runtime values remain dynamic unless structural specialization requires otherwise.
7. Static query schemas and dependency analysis must compose with JAX transformations and explicit input-axis roles.
8. The general JAX implementation remains the correctness and differentiation reference.

Decisions still to make include whether pointwise mode uses an explicit decorator or a model-level setting; the precise policy/shared parameter binding API; how structured predictors advertise preparation and batching; the minimal contribution IR; the endpoint semantics of new schedules; and how much static coordinate metadata belongs on public result objects. Favor the smallest abstraction that covers real workloads. Avoid committing to a general symbolic compiler or predictor plugin framework before the XGBoost and other concrete examples establish the necessary interface.

## 12. Relationship to the current branch

This proposal is grounded in the architecture discussed around commit [`c3ca008`](https://github.com/stojl/jact/commit/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f) on the experimental `perf/gpu-solver-throughput` branch. Relevant implementation and design references:

- [Execution roadmap](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/notes/design/execution_roadmap.md)
- [Callback execution report](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/notes/reflections/callback_execution.md)
- [Shared planning](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/src/jact/_planning.py), [sampling](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/src/jact/_sampling.py) and [derived fields](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/src/jact/_derived.py)
- [GPU callback lowering](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/src/jact/_gpu_callbacks.py) and [resource planning](https://github.com/stojl/jact/blob/c3ca008fd40b2523e560d0acaa32766ee9ebcf3f/src/jact/_gpu_resources.py)
- [XGBoost-to-JAX repository](https://github.com/stojl/xgboosttojax): the tree-level representative-point capability is described by the library author; the implementation was not available for inspection in the accessible repository at the time of our discussion.

The architecture, APIs and speedup hypotheses in this note are proposals. No repository code has been changed, and no new tests or benchmarks were performed for this document.

## Conclusion

Jact's long-term advantage is not simply its ability to generate fast kernels. It understands the mathematical structure of multi-state stochastic processes and their actuarial functionals. That understanding can remove redundant work, choose appropriate algorithms, and organize execution before the general-purpose compiler sees the problem.

Pointwise functions, the query algebra, planning and execution are four aspects of the same design. Local mathematical declarations provide the semantic foundation. Queries describe global mathematical intent. Planning connects the two, and execution realizes the plan efficiently.

**Jact — a declarative, differentiable computation engine for multi-state stochastic processes.**

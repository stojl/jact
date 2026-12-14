# Jact: compiler architecture and development roadmap

**Status:** Proposed architecture / design discussion<br>
**Development baseline:** Experimental persistent Pallas/Triton solver<br>
**Date:** December 14, 2026

## Executive summary

Jact should evolve into a **declarative, differentiable computation engine for multi-state stochastic processes**. Users describe the mathematical model and the quantities they want to calculate; Jact determines how to perform those calculations efficiently.

The central objective is not merely GPU acceleration. It is to make the straightforward mathematical implementation approach the performance of a carefully hand-optimized implementation. Users should not need to manually broadcast functions, pre-interpolate tables, decompose fitted predictors, manage probability storage, or choose kernel fusion boundaries.

JAX remains the mathematical frontend and a general-purpose execution and differentiation engine. Jact adds domain-specific knowledge of policy independence, time and duration dependencies, stochastic dynamics, numerical sampling, and query requirements. XLA, Pallas and potentially native CPU execution implement the resulting computational programs.

The agreed development order is:

1. **Finish the current Triton implementation:** establish a mature accelerated execution baseline.
2. **Introduce pointwise mathematical formulations:** establish the hardware-independent mathematical contract.
3. **Build the Jact compiler:** automate the transformation from natural mathematical expressions to optimized numerical execution plans.

Mosaic GPU is a subsequent backend development track, not a prerequisite for validating the compiler concept. A native CPU backend is an option if optimized JAX/XLA CPU execution proves insufficient.

## 1. Architectural principles

- **Mathematical semantics first.** Express the stochastic process and requested outputs independently of computational strategy.
- **Pointwise by default.** Each local mathematical function describes one policy at one time and duration; feature dimensions are intrinsic to the function, not execution axes.
- **Domain-specific optimization.** Eliminate unnecessary mathematical and numerical work before optimizing its execution.
- **Reuse JAX infrastructure.** Use tracing, type and shape analysis, vectorization, differentiation and compilation rather than rebuilding a general-purpose compiler.
- **Separate legality from profitability.** Dependency analysis establishes what may be shared or moved; a physical planner determines whether doing so is worthwhile.
- **Explicit numerical semantics.** Optimization must preserve the chosen discretization and sampling rules. Approximations and floating-point reassociation require an explicit numerical policy.
- **Compile once, execute repeatedly.** A prepared plan should support large streamed portfolios, repeated valuations and changing runtime parameters.
- **Backend independence.** Mathematical and numerical representations must not depend on Triton, Mosaic, CPU layout or GPU warp configuration.
- **Inspectable decisions.** Users and developers should be able to understand what was prepared, shared, pruned, materialized or rejected, and why.
- **Reference-based validation.** Preserve an ordinary JAX reference solver and manually optimized baselines; measure performance rather than assuming that a transformation is beneficial.

## 2. System architecture

```mermaid
flowchart TD
    M[Mathematical model] --> F[Semantic frontend]
    Q[Declarative query] --> F
    I[Input schema and numerical configuration] --> F
    F --> MC[Mathematical compiler]
    F --> LQ[Logical query optimizer]
    MC --> NP[Numerical planner]
    LQ --> NP
    NP --> PP[Physical optimizer]
    MC --> PP
    PP --> BX[JAX / XLA]
    PP --> BC[Optimized CPU]
    PP --> BT[Pallas / Triton]
    PP --> BM[Pallas / Mosaic]
    BX --> CP[Reusable compiled plan]
    BC --> CP
    BT --> CP
    BM --> CP
    CP --> RT[Execution runtime]
    DATA[Policy batches and runtime parameters] --> RT
    RT --> R[Mathematical results]
```

The diagram describes responsibilities, not a rigid one-pass pipeline. Mathematical dependencies affect numerical storage; numerical sample geometry affects preparation layouts; query pruning affects which functions need tracing; backend capabilities affect feasible physical placements. The optimizer may therefore revisit earlier decisions.

| Layer | Responsibility | Main output |
| --- | --- | --- |
| Semantic frontend | Resolve mathematical declarations, input bindings and local function semantics | Bound model and query |
| Mathematical compiler | Trace, analyze and partition mathematical expressions | Mathematical program and reusable subprograms |
| Logical query optimizer | Determine requested quantities, restrictions, weights and reductions | Logical contribution and result expressions |
| Numerical planner | Select valid propagation representations, sampling and accumulation | Numerical IR and information requirements |
| Physical optimizer | Decide preparation, fusion, storage, tiling, placement and backend | Physical plan |
| Backend compiler | Lower and compile preparation and recurrence programs | Executable artifacts |
| Execution runtime | Bind inputs, reuse artifacts, batch, cache and aggregate | Results with stable structure |

## 3. Mathematical frontend: pointwise formulations

### 3.1 Local function contract

An intensity is a function

$$
\mu_{ij}(t,d,x;\theta),
$$

where `t` is projection time, `d` is state duration, `x` contains one policy's covariates, and `θ` contains shared or otherwise explicitly bound model parameters.

```python
import jax.numpy as jnp


def incidence(t, d, *, age, salary, features, rates):
    baseline = jnp.interp(age + t, age_knots, rates)
    selection = jnp.interp(d, duration_knots, selection_factors)
    risk = risk_model(features, salary)
    return baseline * selection * jnp.exp(risk)
```

Here `t` and `d` are scalars. `age` and `salary` are individual policy values. `features` may be a vector or PyTree. `rates` may be a shared table or a policy-specific table, as specified by the input schema.

Jact owns policy, time, duration and scenario vectorization. The user does not write `age[:, None]`, repeat durations across a batch or choose a memory layout.

| Declaration | Local result |
| --- | --- |
| Transition intensity | Scalar hazard |
| State payment rate | Scalar rate |
| Transition/event payment | Scalar amount |
| Derived field | Scalar, array or numeric PyTree |
| Valuation/query weight | Scalar contribution multiplier |
| Grouped predictor | Structured collection of local outputs |

Functions should be pure and JAX-traceable. They must not depend on other policies, execution padding, batch size or the order of duration cells. Reductions over intrinsic feature dimensions are allowed. Legacy grid-aware or collective callbacks should remain available through an explicitly distinct reference path during migration.

### 3.2 Input schema

The compiler needs to distinguish an intrinsic feature dimension from a policy axis. A shared table of length 100 must not be mistaken for 100 policies.

An input schema specifies policy-varying versus shared leaves, intrinsic shapes, dtypes, PyTree structure and static versus runtime bindings. Scenario axes can be introduced later as explicit additional execution axes. Runtime assumptions should be operands, not accidentally frozen Python closure constants. Traced constants and captured parameters need correct identity and invalidation semantics.

### 3.3 Derived fields

Retain explicit named derived fields as mathematical concepts, not optimization instructions:

```python
derived = {
    "attained_age": lambda t, age: age + t,
    "projected_salary": lambda t, salary, growth:
        salary * jnp.exp(growth * t),
    "disability_benefit": lambda projected_salary:
        0.6 * projected_salary,
}


def mortality(*, attained_age, rates):
    return jnp.interp(attained_age, age_knots, rates)


def disability_payment(*, disability_benefit):
    return disability_benefit
```

The existing field graph's name resolution, topological ordering and cycle detection remain useful. However, a declared field must not impose a materialization or optimization boundary. Its expressions may be inlined, split, prepared, shared or eliminated if unused.

Compiler-discovered intermediate values are effectively anonymous derived quantities. Both named fields and anonymous expressions belong to the same mathematical IR. Named fields can also be exposed to queries, making them part of the common actuarial vocabulary.

## 4. Mathematical compiler

The mathematical compiler answers: **What calculations are required, which inputs do they depend on, and where can their results be reused?**

### 4.1 Trace using JAX

Trace local intensities, payments, derived fields and weights using `jax.make_jaxpr` and abstract inputs. Preserve constants, nested programs, shapes, dtypes, PyTree metadata and output labels.

The current experimental Pallas path already traces a combined singleton expression. Extract and generalize that mechanism before backend-specific validation. Use JAX's representation rather than parsing Python or building an unrelated symbolic language.

A true pointwise contract uses scalar time and duration, rather than the current compatibility convention of a singleton policy/grid shape. Trace only required outputs where possible. Retain the ability to optimize across multiple outputs.

### 4.2 Dependency analysis

Associate each value with an evaluation-domain dependency set:

```python
from enum import IntFlag

class Axis(IntFlag):
    NONE = 0
    POLICY = 1
    TIME = 2
    DURATION = 4
```

| Axes | Natural evaluation domain |
| --- | --- |
| None | Shared across the solve |
| P | Per policy |
| T | Per time sample |
| D | Per duration sample |
| P, T | Policy-time |
| P, D | Policy-duration |
| T, D | Shared time-duration |
| P, T, D | Joint cell |

Track actual runtime parameter dependencies separately from these axes, for invalidation and differentiation. A quantity without P/T/D dependence is not necessarily a compile-time constant.

For a pure primitive, a safe first analysis is the union of the dependencies of its operands. Literals have no varying-axis dependency. Nested programs can initially be handled conservatively as atomic operations, with all outputs assigned the union of their inputs' dependencies; effectful or unsupported cases must be rejected or handled explicitly. Refine later for output-specific dependencies, control flow and array element structure.

This simple analysis is sufficient to discover many useful separable computations without proving algebraic equivalence.

### 4.3 Partitioning and subprogram extraction

Consider a log-link intensity:

```python
def intensity(t, d, *, age, features):
    a = jnp.interp(age + t, ages, rates)
    b = jnp.interp(d, durations, log_selection_factors)
    c = risk_model(features)
    return jnp.exp(a + b + c)
```

The compiler should extract candidate subprograms equivalent to:

```python
def prepare_time(t, age):
    return jnp.interp(age + t, ages, rates)


def prepare_duration(d):
    return jnp.interp(d, durations, log_selection_factors)


def prepare_policy(features):
    return risk_model(features)


def residual(a, b, c):
    return jnp.exp(a + b + c)
```

The extraction must preserve operation order, parameter binding, shapes, dtypes, branch semantics and output values. These functions are illustrative; the compiler generates equivalent programs from the traced expressions.

The implementation identifies candidate partitions, their external operands, internal equations, boundary outputs, dependencies and consumers. It constructs callable subprograms that can be traced and compiled using ordinary JAX, and a residual program for the numerical backend. A production implementation should use a narrow JAX compatibility layer for internal Jaxpr APIs.

Partitioning is not the same as materialization: a candidate may be evaluated before the solve, inside a time step, or fused into another subprogram. Avoid extracting every scalar intermediate into its own array.

### 4.4 Optimization passes

| Pass | Purpose |
| --- | --- |
| Reachability / dead-code elimination | Remove unused outputs, fields and expressions |
| Dependency propagation | Identify evaluation domains and parameter dependencies |
| Whole-function preparation | Extract functions invariant in selected axes |
| Subexpression partitioning | Extract invariant regions inside joint functions |
| Common subexpression elimination | Share demonstrably identical pure expressions |
| Cross-callback sharing | Reuse calculations between hazards, payment cores, fields and queries |
| Nested-program analysis | Improve dependency precision across JITs and control flow |
| Structured predictor specialization | Use exact representative points, grid partitions or model-specific metadata |
| Optional algebraic rewrites | Regroup additive terms, factor log links or exploit separability under a defined numerical policy |

Prefer underlying compiler optimizations for constant folding, instruction scheduling, register allocation and ordinary arithmetic simplification. Jact adds passes when its domain knowledge or cross-program boundaries make them valuable.

Common expression sharing must account for primitive parameters, input identity, constants, dtype and numerical context. It should not attempt to prove that arbitrary independently written functions are mathematically equivalent.

### 4.5 Log-link intensities and fitted models

An actuarial intensity may contain splines, interpolations, neural networks, XGBoost trees and interactions:

$$
\mu(t,d,x)=\exp\{A(x)+B(t,x)+C(d,x)+J(t,d,x)\}.
$$

The complexity of `A`, `B` or `C` need not translate into repeated cell-level work. Only genuinely joint expressions necessarily require evaluation at each relevant cell.

For a rectangular grid with 8,192 policies and 360 time and duration samples:

| Domain | Number of evaluation points |
| --- | ---: |
| P | 8,192 |
| T or D | 360 |
| P,T or P,D | 2,949,120 |
| T,D | 129,600 |
| P,T,D | 1,061,683,200 |

These are theoretical counts, not measured speedups. Actual sample counts depend on the integration method, progressive grids, cutoffs and special contexts.

For the example above, a single policy-time interpolation and a shared duration interpolation require approximately 2.95 million evaluations in total when prepared, versus approximately 2.12 billion in a naive cellwise implementation. The prepared scalar float32 arrays require about 11.25 MiB, before extra sample contexts and other buffers.

For XGBoost, preserve a canonical pointwise prediction function but allow an optional structured representation to describe tree dependence and exact representative duration points. Hoist independent trees or subexpressions, evaluate joint trees only as required, and preserve split boundaries, missing-value handling, objective/link and dtype semantics. Combining representative partitions across trees can reduce lookup overhead; it is not probability-grid compression.

For tensor-product splines, prepare basis functions on their respective axes and retain only the necessary contraction inside the recurrence. Exact low-rank structure can be exploited; approximate low-rank decompositions require an explicit approximation option.

Rewriting `exp(a + b)` into `exp(a) * exp(b)` or regrouping additions can change rounding, underflow and overflow. Such rewrites are not part of the initial strict-semantics optimizer.

### 4.6 Interpolation as a first-class capability

Ordinary `jnp.interp` should be accepted in realistic accelerated models. Two complementary mechanisms are necessary:

1. **Automatic preparation:** move invariant interpolation/search programs into JAX/XLA subprograms. This also permits some operations not supported natively by Pallas.
2. **Native residual support:** for genuinely joint interpolations or cases where preparation is too costly, support memory-backed arrays, dynamic indexed reads and suitable bounded search/control flow in the GPU backend.

For regular knots, direct indexing and adjacent loads avoid binary search. For irregular knots, use a semantically correct search or prepared indices. Support common piecewise-constant lookups and multidimensional tables over time, including shared and policy-specific tables, runtime values, boundary behaviour and float32/float64. More complex splines may be lowered through prepared coefficients or ordinary JAX preparation.

The current scalar-expansion approach to dynamic indexing is useful for small feature arrays but not for large tables. A backend value representation should distinguish scalars, small register arrays and addressable memory-backed arrays.

### 4.7 Mathematical IR

Keep Jaxpr as the underlying computation representation and add a lightweight wrapper containing domain information. Conceptual entities:

```python
@dataclass(frozen=True)
class MathProgram:
    jaxpr: object
    input_schema: object
    output_bindings: tuple
    value_dependencies: tuple

@dataclass(frozen=True)
class Subprogram:
    program: object
    inputs: tuple
    outputs: tuple
    axes: Axis
    parameter_dependencies: frozenset
    consumers: tuple
```

These are conceptual interfaces, not existing Jact classes. Execution-specific shapes, backend eligibility and cost estimates belong to later planning layers, not to the mathematical definition itself.

## 5. Declarative queries and logical optimization

The query layer answers: **What mathematical information does the user want?** It should replace an expanding collection of special-purpose output views with composable, typed operations while retaining a compatibility path for existing views and custom reducers.

### 5.1 Measures and quantities

For a duration-resolved state occupancy measure `P_i(t, dd)`, distinguish:

- **Stock:** occupancy at a particular time, including exact point masses and any explicitly approximated tail.
- **Exposure:** occupancy integrated over time.
- **Transition flow:** expected transition counts or contributions, attributed according to the numerical transfer scheme.
- **Payment flow:** state rates, transition amounts, scheduled payments and duration-triggered payments.

In continuous time, an expected transition counting measure is related to `μ_ij(t,d) P_i(t-,dd) dt`. In the discrete solver, use the actual numerical transition contributions, including same-step arrivals/chained transfers, rather than silently reconstructing counts from an unrelated endpoint formula.

A weighted measure expression is of the form

$$Q=\int w\,dM.$$

A stock snapshot and a time-integrated flow are different mathematical quantities. Stock values must not silently be summed over time as if they were interval payments.

### 5.2 Illustrative query API

```python
from jact import query as q

annual = q.Every(1.0)
discount = q.exp(-q.field("interest_rate") * q.time)
claims = q.transitions(source="healthy", target="disabled")
exposure = q.exposure(state="healthy")

valuation = q.Query(
    probabilities=q.occupancy().group_by("state").sample(annual),
    payments=q.cashflows().group_by("component").interval(annual),
    present_value=q.cashflows().weight(discount).total(),
    expected_claims=claims.total(),
    incidence=q.ratio(
        claims.interval(annual),
        exposure.interval(annual),
        on_zero="nan",
    ),
)
```

The syntax is proposed, not implemented. Query IR should separate measure definitions (source, restrictions, weights, groups), evaluations (sample, interval, cumulative, total), and result expressions (arithmetic, ratios, aggregation across policies).

Define time schedules in model units, boundary conventions for scheduled events, treatment of time zero and terminal events, static group domains, and explicit handling of off-grid samples. Initially reject unsupported schedules rather than silently approximating them.

Named dimensions and stable coordinates are useful for result alignment. Keep numerical arrays JAX-compatible and metadata static; provide optional tabular conversion after execution. Retain structural zeros where requested group domains require them.

### 5.3 Logical rewrites and limitations

- Remove unused payment declarations and mathematical fields when they cannot influence requested quantities or dynamics.
- Share identical measures, restrictions, weights and contribution producers where legal.
- Fuse linear reductions and terminal accumulators when floating-point policy permits.
- Apply policy aggregation before output transfer when compatible with the query; a ratio of portfolio sums is not the mean of individual ratios.
- Do not prune an intermediate state solely because it is not requested in the output: it may influence future dynamics.
- Do not move discounting after interval aggregation unless mathematically valid.
- Do not confuse a nonlinear operation on expected values with the expectation of a nonlinear path functional. Higher moments, first-passage quantities and conditional reserves require additional mathematical algorithms or augmented state.

## 6. Numerical planner

The numerical planner answers: **What representation and numerical contributions are needed to solve this model and answer this query?**

### 6.1 Information requirements

Combine the requirements of dynamics and queries, rather than choosing storage based only on the output type.

| Required information | Candidate representation |
| --- | --- |
| Unreachable or identically empty state | No dynamic storage, structural output zero if needed |
| State with duration-independent future dynamics and compatible queries | Marginal state mass |
| Duration-dependent hazards or payments | Duration-resolved probability representation |
| Initial exact point mass | Separate exact point and duration trajectory |
| Compressed long durations | Explicit approximate tail representation, where permitted |
| Duration moments | Moment state when a valid closure exists, otherwise duration resolution |
| Terminal valuation | Running weighted accumulator |
| Interval flow | Interval accumulator with requested recording schedule |

For example, a query requesting only annual state probabilities does not imply that duration-dependent dynamics can be solved using only marginal masses. Likewise, a query needing the true duration distribution must not silently recover it from an approximate compressed tail. Reject, retain extra information, or expose an explicit approximation.

Preserve the current reference numerical method initially. New algorithms should be introduced as separately validated choices, not incidental consequences of physical optimization.

### 6.2 Sampling contexts

Mathematical dependencies and numerical sampling are distinct. A function `f(d)` may be independent of time, yet `f(d0 + t)` along a policy-specific initial point trajectory is effectively policy-time dependent.

The numerical planner describes exact evaluation domains and maps to each contribution:

| Context | Examples |
| --- | --- |
| Midpoint duration grid | Intensities, continuous payments and transition rates |
| Left-endpoint grid | Scheduled/duration-event contributions |
| Exact initial point | Policy-specific duration trajectories |
| Arrival | Newly entered state, appropriate midpoint sample |
| Chained transition | Same-step zero-duration sample where required |
| Duration target | Duration-triggered payment location |
| Clamped sample / tail | Intensity or payment cutoff, compressed duration tail |

The existing `SamplingPlan` abstraction is a strong starting point. Extend it to express preparation domains, representative samples, index maps and special contexts independently of storage layout. Deduplicate samples only when their actual evaluation arguments and numerical semantics agree. Preserve dtype and discontinuity boundary behaviour.

### 6.3 Numerical contribution IR

The recurrence should expose reusable numerical producers: state mass, transition transfer, state-rate integral, transition payment, scheduled event and duration event. Query reducers consume these contributions without requiring a giant materialized record of every cell.

The IR records propagation operations, state representation, initial conditions, sampling maps, contribution consumers, accumulation and emission schedules. It is the contract shared by CPU and GPU backends. It should not prescribe warp count, physical buffer layout or XLA-specific implementation details.

## 7. Physical optimizer

The physical optimizer answers: **How should the mathematically and numerically valid computation be executed on this hardware?** It is likely the most challenging part of the long-term architecture, especially for GPUs.

### 7.1 Preparation and placement

For each candidate mathematical subprogram, the physical planner can choose among:

| Placement | Purpose |
| --- | --- |
| Shared preparation | Compute once for unchanged shared parameters and samples |
| Policy-batch preparation | Compute values required by a batch |
| Kernel initialization | Compute invariant values before the time loop |
| Time-step preparation | Compute once per iteration and reuse across durations |
| Block / tile preparation | Bound memory by preparing part of the domain |
| Residual cell evaluation | Fuse cheap or genuinely joint expressions into propagation |
| Cross-solve cache | Reuse prepared numerical values when dependencies are unchanged |

A simplified comparison for `R` uses of a value is:

$$C_{recompute}=R C_f,$$

$$C_{prepare}=C_f+C_{store}+R C_{load}.$$

Actual costs also depend on launch overhead, vectorization, memory locality, live state, fusion, parallelism and compilation time. Precomputation is not automatically beneficial. A full P,T,D array can be prohibitively large, and cheap expressions may be better recomputed. The planner must apply a memory budget and distinguish global memory materialization from persistent register/cache residency.

Start with conservative rules and a small set of candidate plans. Calibrate with benchmarks before introducing more elaborate cost models or autotuning.

### 7.2 GPU physical plan

The GPU planner must manage persistent recurrence execution, policy and duration tiling, register pressure, occupancy, shared memory, global memory traffic, reductions, stage boundaries, backend-supported primitives, resource limits and multi-device placement.

Candidate strategies include fully fused persistence, prepared operands with fused residual arithmetic, staged execution for long horizons or large live state, and bounded block materialization for unsupported joint computations. The general JAX backend remains a fallback when a valid accelerated plan cannot be constructed; an explicitly requested GPU engine should report unsupported cases clearly.

A typical accelerated plan combines:

- XLA-compiled preparation of expensive statistical expressions and tables.
- Persistent Pallas recurrence with local probability state and fused residual expressions.
- On-device query accumulation and policy aggregation where beneficial.
- Policy sharding across devices, with correct padding and stable output ordering.

Complete Triton first. Preserve the pinned toolchain and reproducible performance results. Later, port the numerical and mathematical contracts to Mosaic GPU without changing model semantics. Backend-specific layouts and lowering rules should stay isolated.

### 7.3 CPU physical plan

CPU execution is a first-class target. Initially, rely on JAX/XLA and explicitly optimize policy independence, worker count, thread oversubscription, cache-sized blocks, layout and SIMD opportunity.

| CPU optimization | Motivation |
| --- | --- |
| Multicore policy sharding | Independent policy projections |
| Cache-aware policy blocks | Keep recurrent working sets in cache |
| Policy- versus duration-contiguous layout | Improve SIMD and reductions |
| Automatic mathematical preparation | Eliminate redundant expensive function evaluations |
| Progressive duration grids and cohort indexing | Reduce work and avoid unnecessary state movement |
| Compact representations and query accumulators | Reduce memory traffic |
| NUMA-aware placement | Scale on multi-socket servers if justified |

The existing design notes record an exploratory eight-vCPU disability workload with annual probability outputs and terminal present value: 256 policies improved from 245.56 ms to 39.22 ms, and 1,024 policies from 550.39 ms to 173.39 ms with eight logical CPU devices. A separate blocking experiment reduced approximately 174.47 ms to 144.34 ms. These are historical reported results, not new measurements or guarantees of future compiler speedups.

CPU execution is also a useful environment for validating mathematical partitioning, preparation and compiled-plan reuse before integrating them with Pallas.

### 7.4 Optional native CPU backend

If optimized XLA execution remains a bottleneck, investigate a native numerical recurrence that consumes the same numerical IR and prepared mathematical operands. Do not start by generating C++ for every user model.

Candidate progression:

1. Precompiled native solver consuming prepared values, with scalar and SIMD variants.
2. Explicit thread and cache-tile control, policy-contiguous SIMD or duration-contiguous layouts as measured.
3. Model-specific residual generation only if generic execution loses materially to fused native code.
4. Lightweight LLVM JIT or generated C++ only if warranted by measured compilation and execution costs.

A native integration may use JAX FFI to invoke a whole-batch recurrence. Custom batching and differentiation rules must be defined when required. Preparation can continue using ordinary JAX/XLA, so the native backend need not implement every statistical primitive. Compilation latency, toolchain portability and numerical conformance are part of the decision.

The goal is not to introduce C++ for its own sake. Benchmark against the best cache-blocked, multicore XLA implementation before adding another backend.

## 8. Reusable compiled execution plans

Compilation and execution must be separated. The compiler should not retrace, repartition and regenerate kernels for every portfolio batch.

### 8.1 Proposed lifecycle

```mermaid
flowchart LR
    A[Model + query + schema + config] --> B[Analyze and optimize]
    B --> C[Compile preparation and recurrence]
    C --> D[CompiledPlan]
    D --> S[ExecutionSession]
    X[Batch 1, 2, ... N] --> S
    S --> R[Stream or aggregate results]
```

Illustrative public API:

```python
plan = model.compile(
    query=valuation,
    horizon=30,
    steps_per_unit=12,
    input_schema=schema,
    batch_size=8192,
    dtype=jnp.float32,
    engine="auto",
)

with plan.session(parameters=assumptions) as session:
    for batch in portfolio_batches:
        result = session.execute(**batch)
        consume(result)
```

A convenience `execute_portfolio` could manage fixed-size batching, padding, masking and aggregation automatically. The API names and signatures are proposals. Explicit input schemas or representative abstract inputs are necessary to compile compatible executable shapes.

### 8.2 Abstractions and lifetimes

| Object | Responsibility / lifetime |
| --- | --- |
| `Model` | Mathematical definitions and state topology |
| `Query` | Requested quantities and result expressions |
| Logical plan | Bound mathematical and query requirements |
| Numerical plan | Valid sampling, propagation and contribution algorithms |
| Physical plan | Chosen hardware execution strategy |
| `CompiledPlan` | Reusable compiled preparation and recurrence executables |
| `ExecutionSession` | Bound runtime assumptions, prepared values and device buffers |
| Batch inputs | Policy covariates, initial states, durations and other varying data |

Compiled code and prepared numerical values are different caches. A new mortality table with the same shape may reuse an executable while requiring its interpolated values to be recomputed. Shared prepared values can be reused across batches when their parameter values and sample domains remain valid.

### 8.3 Compatibility and invalidation

Cache keys must include the relevant model/function identity or structural fingerprint, query, static numerical settings, input PyTree shapes and types, batch/shard shape, backend/hardware/compiler configuration, and numerical policy. Changes to static topology or specialization assumptions require plan validation or recompilation. Ordinary runtime values should not trigger recompilation unless a deliberately chosen specialization depends on them.

Cross-solve numerical caching requires parameter identity/version or safe content keys; do not assume mutable arrays or closure data are unchanged. Keep cache lifetime and device memory bounded. Avoid retaining stale traced values across automatic differentiation transformations.

| Change | Expected behaviour with a compatible plan |
| --- | --- |
| New policy ages, salaries or durations | Rebind batch data |
| Shared rate values, same shape/type | Reuse code; invalidate dependent prepared values |
| Discount rate | Reuse code; recompute dependent weights/results |
| New batch size | Pad to a compiled shape or select/compile another specialization |
| New initial-state pattern | Reuse if represented by the same structural initial-state schema; otherwise replan |
| Changed state topology, mathematical function, query or grid | Revalidate and usually replan/recompile as needed |
| Changed precision/backend/device configuration | Select or compile a compatible executable |

For very large portfolios, stream fixed-size batches, use valid dummy inputs for the last incomplete batch and mask their contributions before aggregation. Padding must not introduce invalid interpolation, logarithms, NaNs or unwanted gradients. Maintain policy order and correct output dimensions. For portfolio-level ratios and other nonlinear results, combine sufficient statistics across batches before applying the final nonlinear operation.

Later, pipeline host/device transfers, preparation, propagation and result transfer where hardware and runtime permit. Keep shared data resident on device, and avoid returning full policy-level results when only aggregates are requested.

## 9. Differentiation and numerical correctness

Differentiability is a cross-cutting architectural requirement.

- The ordinary JAX path is the reference for supported gradients and transformations.
- Prepared mathematical subprograms must retain dependence on trainable table values, covariates and model parameters.
- Native accelerated execution initially may support forward evaluation only. Provide explicit capability reporting and a correct reference fallback for transformations.
- Investigate hybrid JAX tangent/adjoint computation, checkpointed recurrence and eventually native derivative kernels. Validate against the same discrete algorithm, not merely continuous equations.
- Cache compiled programs separately from numerical values; cached numerical values must not silently detach gradients.
- Use precision-aware numerical conformance, including interpolation knots and boundaries, exact initial points, duration events, clamping, same-step transitions, mass conservation, and payment attribution.
- Treat approximate duration compression, algebraic reassociation, approximate transcendental implementations and alternative numerical algorithms as explicit policy decisions.

No guarantee of bitwise identity across backends is implied. Establish justified tolerances and convergence checks. The optimization target is equivalent mathematical meaning and controlled numerical error.

## 10. Inspectability and benchmarking

Expose the plan through an `explain()` facility that reports mathematical outputs and dependencies, extracted subprograms, sampling contexts, state representations, preparation storage, residual primitive eligibility, chosen backend and reason, batch and device placement, output shapes, estimated resources and any approximations/fallbacks.

Example (illustrative, not measured output):

```text
Mathematical program
  incidence: policy × time × duration
  shared duration interpolation: duration
  attained-age interpolation: policy × time
  risk predictor: policy

Preparation
  shared duration samples: XLA
  policy-time samples: XLA, per batch
  policy risk score: XLA, per batch
  exact initial point samples: separate context

Numerical plan
  compact marginal states: 2
  duration-resolved states: 2
  annual snapshots; terminal PV accumulator

Physical plan
  backend: Pallas/Triton
  batch shape: 8192
  execution: persistent recurrence
  residual: fused additions and exponential
  compiled plan reuse: enabled
```

Benchmarks must distinguish cold compilation, warmed execution, preparation time, recurrence time, host/device transfers, output aggregation, peak memory and end-to-end throughput. Measure policy count, projection length, precision, model topology, query outputs, hardware and software versions, and numerical error. Do not extrapolate throughput from peak hardware FLOPS alone.

Maintain three comparable implementations where practical:

| Implementation | Purpose |
| --- | --- |
| General JAX solver | Numerical correctness and differentiation reference |
| Manually optimized solver | Achievable performance reference |
| Automatically optimized solver | Effectiveness of compiler transformations |

Compare equivalent numerical algorithms and outputs; where algorithms differ, also compare convergence and accuracy. Performance improvements must be measured, not inferred by multiplying separate speedups.

## 11. Integration with the existing codebase

The architecture builds on existing mechanisms rather than requiring an immediate rewrite.

| Existing component | Proposed evolution |
| --- | --- |
| `_derived.py` | Retain semantic field resolution; move placement decisions into unified planning |
| `_pallas.py::_specialize` | Extract combined mathematical tracing from GPU-specific specialization |
| `_gpu_callbacks.py` | Residual GPU lowering, including improved memory-backed lookup support |
| `_gpu_compat.py`, `_tracing.py` | Isolate compatibility-sensitive JAX/Pallas internals |
| `_sampling.py` | Extend common numerical sample contexts and preparation maps |
| `_planning.py` | Generalize shared solver planning and information requirements |
| `_cashflow_ir.py` | Extend contribution IR to declarative query reductions |
| `_physical.py` | Extend backend-specific storage, layout and execution decisions |
| `_gpu_resources.py` | GPU-specific resource and feasibility estimates |
| `_gpu_sharding.py` | Policy/device placement, padding and result assembly |
| `experimental.py` | Evolve engine selection and diagnostics toward reusable compiled plans |

Possible eventual package organization (illustrative, not an instruction to immediately reorganize):

```text
src/jact/
    model.py
    state_space.py
    cashflows.py
    probability.py
    query.py

    _compiler/
        frontend.py
        tracing.py
        math_ir.py
        dependencies.py
        partitioning.py
        optimization.py
        preparation.py
        query_ir.py

    _numerical/
        planning.py
        sampling.py
        storage.py
        contributions.py

    _execution/
        planning.py
        costs.py
        compiled_plan.py
        runtime.py
        jax_backend.py
        cpu_backend.py
        triton_backend.py
        mosaic_backend.py
```

Prefer incremental extraction and compatibility adapters over a disruptive file migration. Keep the existing reference implementation usable at every stage.

## 12. Development roadmap

### Phase 1 — Complete the Triton implementation

**Objective:** establish a mature accelerated execution backend and demonstrate what is computationally possible.

- Complete probability and cashflow functionality, including event and duration-limit semantics.
- Support ordinary interpolation, table lookups and realistic fitted models; avoid scalar-expanding large tables.
- Validate float32/float64, numerical correctness, memory/resource management and supported transformations.
- Establish physical multi-GPU scaling and correct uneven policy sharding.
- Investigate differentiation strategies, retaining JAX as the reference and fallback.
- Establish reproducible compilation and execution benchmarks, including manually prepared models.

**Exit criterion:** representative real actuarial models run correctly and efficiently on the accelerated backend, with documented limitations, reproducible benchmarks and a preserved Triton environment. Manual preparation is acceptable at this stage. Avoid excessive backend-specific tuning that does not validate the general concept.

### Phase 2 — Pointwise mathematical formulations

**Objective:** establish a stable mathematical frontend independent of execution strategy.

- Define scalar time and duration inputs, individual policy covariates and intrinsic feature dimensions.
- Establish input binding rules for shared versus policy-varying data and runtime parameters.
- Apply consistent local semantics to intensities, payments, derived fields, grouped predictors and valuation weights.
- Generate vectorized reference evaluation using JAX and integrate with the existing persistent solver.
- Preserve a legacy callback compatibility path; distinguish general array-aware callbacks from pointwise functions.
- Validate mathematical equivalence and benchmark the new interface before sophisticated optimization.

**Exit criterion:** equivalent pointwise and legacy models agree across reference and supported accelerated execution; the user no longer manages evaluation axes.

### Phase 3 — The Jact compiler

**Objective:** automatically discover efficient computational strategies from pointwise mathematics and queries.

| Milestone | Capability | Acceptance criterion |
| --- | --- | --- |
| C1 | Backend-independent Jaxpr tracing | Required model outputs trace into a common mathematical representation before GPU validation |
| C2 | Policy, time and duration dependency analysis | Correct conservative dependency metadata, including runtime parameter identity and nested-program handling |
| C3 | Automatic whole-function preparation | Independent interpolations and predictors can be prepared on correct numerical sample domains |
| C4 | Subexpression partitioning | Separate interpolations inside a jointly dependent log-link intensity without manual decomposition |
| C5 | Prepared expressions integrated into persistent kernels | XLA preparation plus Pallas residual recurrence matches manually prepared results and approaches its performance |
| C6 | Cross-callback expression sharing | Reuse identical pure expressions across fields, intensities and payments; prune unused expressions |
| C7 | Declarative query algebra | Existing output views lower to typed measure/evaluation/result expressions; add composition incrementally |
| C8 | Query-driven numerical optimization | Dynamics and queries jointly determine valid representations and contribution accumulators |
| C9 | Cost-based physical execution planning | Choose preparation, fusion, blocking and backend placement with measured cost/resource heuristics |
| C10 | Incremental computation and reuse across solves | Parameter-aware caching, reusable executable plans and streaming portfolio execution |

**Important sequencing refinement:** reusable plan boundaries and a minimal fixed-batch executable cache should be established early in C1–C5, not deferred until C10. C10 extends this to numerical cache invalidation, cross-solve reuse and richer runtime orchestration. Likewise, basic memory bounds and capability checks precede a sophisticated C9 cost optimizer.

### Parallel or subsequent backend tracks

- **Mosaic GPU:** after the Triton proof of concept is mature, validate hardware and primitive support, port a minimal persistent recurrence, and compare correctness and performance against the frozen Triton baseline. The mathematical frontend and numerical IR should remain unchanged.
- **CPU optimization:** develop shared mathematical compiler passes using JAX CPU as a validation target; add measured multicore blocking and layout selection. Consider native CPU only if optimized XLA is insufficient.
- **Differentiation:** progress from validated reference gradients to hybrid execution and, if justified, specialized derivative kernels.
- **Structured predictors:** extend representative-point and decomposition interfaces for XGBoost, splines and other fitted models without requiring model-specific dependencies in the core engine.

## 13. First decisive compiler experiment

Use a recurrent disability model with a natural pointwise log-link intensity containing an attained-age interpolation, duration interpolation and policy risk predictor. Include a realistic payment and a terminal discounted valuation. Ensure the test exercises regular grids and exact initial point durations.

Compare:

1. Ordinary JAX reference.
2. Manually prepared JAX.
3. Manually prepared persistent Pallas.
4. Automatically prepared persistent Pallas.

Use compatible numerical methods and outputs, and test at multiple portfolio sizes and precisions. Record exact sample domains, evaluation counts, preparation bytes, compiled-plan reuse, cold/warm timing, end-to-end throughput and numerical error. Add discontinuous tables, runtime changes in rates and uneven final batches. Check gradients where the selected execution path supports them.

The principal acceptance criterion is not an arbitrary speedup. It is **numerical agreement and performance approaching manually optimized preparation without requiring performance-oriented user code**. Include preparation and dispatch costs in the comparison. If automatic preparation is slower, identify whether the bottleneck is memory traffic, poor placement, compilation, redundant sampling or residual execution.

Once this succeeds, extend to decomposed XGBoost ensembles, multiple shared derived fields, more complex interactions, and query-dependent storage. These are successive tests of the same architecture, not separate optimization projects.

## 14. End state

Jact would bring together four complementary forms of optimization:

| Optimization | Knowledge exploited |
| --- | --- |
| Mathematical | Dependencies and structure of user-defined functions |
| Stochastic / numerical | State topology, propagation and numerical information requirements |
| Query | Requested contributions, reductions and result structure |
| Physical | Hardware resources, memory, parallelism and compilation costs |

The desired outcome is a single model and query that can be executed efficiently on CPU or GPU, differentiated through supported paths, compiled once for large batches, and reused for interactive assumption changes.

The original persistent GPU experiments establish a motivating performance baseline. Near-half-million-policy-per-second results on a specific probability workload are evidence that persistent execution has substantial potential, not a universal throughput guarantee. Million-policy-per-second execution on more capable hardware remains a research target that must be validated for actual models, outputs and end-to-end workflows.

The scope is deliberately constrained: the compiler need not optimize arbitrary Python programs, prove general mathematical equivalence, or always find the globally optimal physical plan. It should automate conservative and valuable transformations for supported pointwise mathematics and stochastic computations, then delegate general-purpose optimization to the underlying compilers.

**First establish what is possible. Then establish how the mathematics should be expressed. Finally, automate the transformation between the two.**

---

## References and status

This document consolidates the architecture discussed for Jact's experimental branch. It is a design proposal, not a report of newly implemented compiler features or newly executed benchmarks. The example APIs, IR class names, package structure and acceptance criteria are proposed and may evolve. Historical benchmark figures are taken from previously reviewed project notes; no new tests or hardware measurements were run for this document.

- [Jact experimental branch](https://github.com/stojl/jact/tree/perf/gpu-solver-throughput)
- [Existing numerical planning](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_planning.py)
- [Sampling contexts](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_sampling.py)
- [Derived field graph](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_derived.py)
- [Pallas solver](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_pallas.py)
- [GPU callback lowering](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/src/jact/_gpu_callbacks.py)
- [Execution planning and CPU experiments](https://github.com/stojl/jact/blob/perf/gpu-solver-throughput/notes/design/gpu_execution_plan.md)

# jact — API specification

## Overview

`jact` is a JAX framework for transition probabilities in multi-state models
with duration-dependent intensities. It is designed for the pipeline from
fitted hazard callables to probabilities and expected cashflow streams for
large cohorts.

The public API has five layers:

- `Model`: states and transitions paired with intensity callables.
- `StateSpace`: the topology of a model, which can be defined and reused separately.
- `CashflowDeclaration`: reusable named cashflow components declared from a
  `StateSpace`.
- `solve()`: a midpoint-quadrature solver over the reachable subgraph that can
  emit both probabilities and cashflows in one fused JAX program.
- `query()`: the same solve, returning only the requested occupancy,
  payments and measures as a `QueryResult`.

Use `import jact` for the main surface. The top-level names are
`jact.StateSpace`, `jact.Model`, `jact.InitialDistribution`,
`jact.ModelResult`, `jact.solve` and `jact.query`. Domain-specific types and fitted-model
helpers live under public submodules:

- `jact.cashflows` — declarations (`StateRate`, `TransitionLump`,
  `ScheduledEvent`, `DurationEvent`, `Scaled`, `CashflowDeclaration`) and views (`Raw`,
  `Group`, `Total`, `ByState`, `ByKind`), plus the `CashflowComponent` and
  `CashflowView` unions.
- `jact.probability` — output reducers (`StateProbability`,
  `DensityProbability`, `Density`, `PointMass`, `MarginalComponents`,
  `Tail`, `Full`) and the `ProbabilityOutput` union.
- `jact.queries` — [queries](#queries) (`Occupancy`, `Payments`,
  `TransitionCount`, `Exposure`, `QueryResult`, `QueryCoordinates`, `query`).
- `jact.typing` — callable protocols (`Intensity`, `GroupedIntensity`,
  `Payment`, `When`, `DurationAt`, `Weight`), the `Derived` mapping alias,
  and JAX's `ArrayLike` type.
- `jact.experimental` — [pointwise functions](#pointwise-functions)
  (`pointwise`, `Shared`, `InputSchema`, `InputSpec`), compiled plans
  (`compile_plan`, `CompiledPlan`, `PortfolioResult`) and
  [pointwise GPU execution](#experimental-pointwise-gpu-solver). It
  re-exports the query types of `jact.queries` as the same objects.
- `jact.wrappers` — fitted-model intensity helpers (`bind_intensity`,
  `bind_grouped_intensity`, `bind_exit_intensity`).

Advanced/internal inspection symbols are importable for users who need deeper
debugging hooks, but they are not part of the main top-level `jact` surface:
`StateCarry` is available as `jact.probability.StateCarry`; `ReducedModel` and
`TransitionInfo` live under `jact.model`.

Files under `archive/original_prototype/` and `notes/` are background material
only. They are not part of the public contract.

The installed package includes a PEP 561 `py.typed` marker, so type checkers
use these inline annotations without separate stub packages.

## Model

`Model` binds intensity callables to a `StateSpace`. Construct it directly
from states and intensity assignments, or use `state_space.build(...)` to
bind intensities to an existing topology.

### Constructing a model directly

```python
model = jact.Model(
    states=["healthy", "disabled", "dead"],
    transitions={
        ("healthy", "disabled"): onset,
        ("healthy", "dead"): mortality,
    },
)
result = model.solve(initial="healthy", horizon=10, steps_per_unit=12)
```

The keys in `transitions` and the edges listed in any `groups` define the
topology. Include every state in `states`, including states with no assigned
edges. Each edge must have one intensity assignment. In this example,
`disabled` and `dead` are absorbing states. Omit both assignment mappings to
construct a model with no edges.

The generated topology is available as `model.state_space` for cashflow
declarations, initial distributions, and topology queries. Use `groups` to
pair a multi-output intensity with an ordered list of edges. The `exits`
shortcut is available when building from an existing state space, whose
topology supplies the exit targets.

### Building from a state space

Use `StateSpace.build(...)` when multiple intensity specifications share a
fixed topology or when assigning intensities to all exits from a state.

Every declared transition must be assigned exactly once across these three
kwargs:

```python
model = state_space.build(
    transitions={...},
    exits={...},
    groups={...},
    derived={...},
)
```

Assignment modes:

| Kwarg | Coverage | Callable return shape |
|---|---|---|
| `transitions={(src, tgt): fn}` | Exactly one transition | broadcastable to `(batch, D)` |
| `exits={src: fn}` | Every exit from `src`, ordered by `state_space.targets(src)` | leading output axis, each selected output broadcastable to `(batch, D)` |
| `groups={fn: [(src, tgt), ...]}` | Arbitrary listed transitions | leading output axis, each selected output broadcastable to `(batch, D)` |

Notes:

- `exits` always means all exits from that source state. For partial coverage,
  use `groups`.
- `build()` rejects gaps, overlaps, unknown transitions, empty groups, and
  non-callable assignments.
- `exits` and `groups` are sliced at model-build time so the solver always sees
  one selected transition output, then broadcasts that output to `(batch, D)`.
- `derived` contributes reusable fields to the shared exogenous graph described
  below. It is stored on the model, not on the topology-only `StateSpace`.

### Shared derived fields

`Model`, `StateSpace.build`, `StateSpace.cashflows`, `Model.solve`, and
`jact.solve` accept an optional `derived` mapping. The three declaration scopes
compose into one graph at solve time. Scope determines ownership and reuse.
Every callable receives the same resolved fields through its existing
`**kwargs` interface.

```python
model = jact.Model(
    states=["healthy", "dead"],
    transitions={("healthy", "dead"): mortality},
    derived={
        "age": lambda t, baseline_age: baseline_age + t,
    },
)
cashflows = model.state_space.cashflows(
    {"premium": jact.cashflows.StateRate({"healthy": premium})},
    derived={"indexed_premium": lambda age, salary: salary * (1 + 0.01 * age)},
)
result = model.solve(
    initial="healthy", horizon=10, steps_per_unit=12,
    cashflows=cashflows,
    derived={"discount": lambda t, interest: jnp.exp(-interest * t)},
    baseline_age=baseline_age, salary=salary, interest=interest,
)
```

Each field function's named parameters are its dependencies. They may refer to
solve inputs, canonical solver fields `t` and `d`, or fields from any scope.
Definitions are independent of the evolving probability and cashflow state.
Fixed parameters can be captured in closures. Field functions need inspectable
signatures with named parameters; `*args`, `**kwargs`, and positional-only
parameters are rejected. An optional parameter with a default may omit its
dependency. Fields must return JAX-compatible values.

Before numerical solving, the combined graph rejects duplicate field names,
names colliding with solve inputs or `t`, `d`, `initial`, or
`initial_duration`, missing required dependencies, and cycles. Definitions do
not override one another. Inputs and derived values keep their declared shapes
and JAX pytree structure. Array-aware callables manage the duration axis
themselves; [pointwise functions](#pointwise-functions) never see it.

Named solve inputs may be JAX pytrees, including dictionaries, named tuples,
and registered classes. Their leaves must be numeric array-compatible values.
Scalar leaves are shared. Every nonscalar input leaf uses axis 0 as the batch
axis, and all such leaves must have the same batch size. Errors identify the
input and leaf path. A scalar-only or empty tree does not establish a batch
size. Homogeneous Python lists and tuples retain their array-input behavior;
use a named tuple or registered class when their structure matters. A shared
nonscalar parameter array cannot be distinguished from a batch input by shape;
bind it with [`jact.experimental.Shared`](#input-binding) so that it arrives
whole and does not set the batch size. Derived fields may return pytrees
with numeric leaves; their structure reaches dependent fields and callables
unchanged. Duration-derived leaves may have duration-grid dimensions.

Input-only fields are resolved once per solve or device shard. Time and duration
fields are resolved in the relevant solver evaluation context and reused by
intensities, grouped intensities, and payments in that context. The solver
applies each intensity or payment duration limit to `d` before resolving its
fields. At the midpoint of a step starting at `t`, an exact initial point
uses `d_0 + (t + 0.5 * step_size)` for both intensities and payments before
clamping. Event-time and duration-target callables receive input-only fields.
Cashflow view weights receive input-only and time-derived fields; they have no
state-duration context. Views consume fields but have no `derived` mapping.

### Reduction

`Model.reduce(initial_states)` extracts the reachable subgraph from a declared
initial-state set.

```python
reduced = model.reduce(("healthy", "disabled"))

reduced.initial_states
reduced.reachable_states
reduced.n_states
reduced.solver_matrix
```

Rules:

- `initial_states` may be a single state name or an iterable of state names.
- duplicates are rejected.
- reduced indices place declared initial states first in state-space order; the
  remaining reachable states follow in their original state-space order.

### Transition metadata

`model.info(src, tgt)` returns:

```python
TransitionInfo(source, target, assignment, callable, index)
```

`index` is `None` for `transitions` assignments and the output slot index for
`exits` and `groups`.

## StateSpace

`StateSpace` defines topology only. It carries no intensities and no data.

```python
state_space = jact.StateSpace(
    states=["healthy", "disabled", "dead"],
    transitions=[
        ("healthy", "disabled"),
        ("healthy", "dead"),
        ("disabled", "dead"),
    ],
)
```

Construction validates:

- no duplicate state names,
- no transitions to unknown states,
- no self-transitions,
- no duplicate transitions.

Surface:

| Name | Meaning |
|---|---|
| `states` | Tuple of state names in declared order |
| `n_states` | Number of states |
| `transitions` | `frozenset[(src, tgt)]` of declared transitions |
| `absorbing` | States with no outgoing transitions |
| `transient` | States with outgoing transitions |
| `exits(state)` | Outgoing transitions from `state`, ordered by target-state order |
| `targets(state)` | Outgoing target states from `state`, ordered by state order |
| `sources(state)` | Source states with a transition into `state`, ordered by state order |
| `has_transition(src, tgt)` | Whether `(src, tgt)` is declared |
| `state_index(state)` | Zero-based index in `states` |
| `reachable_from(state)` | Starting state first, then reachable states in original state order |
| `build(transitions=..., exits=..., groups=..., derived=...)` | Create a `Model` |
| `cashflows({...}, derived=..., cores=...)` | Create a `CashflowDeclaration` |
| `initial_at(state, duration=0.0)` | Create an `InitialDistribution` |
| `initial_distribution(components=..., normalise=True)` | Create an `InitialDistribution` |
| `initial_per_individual(...)` | Create an `InitialDistribution` from per-individual initial states |

Serialization:

```python
state_space.to_json("model.json")
loaded = jact.StateSpace.from_json("model.json")
```

## InitialDistribution

`InitialDistribution` has two jobs at `t = 0`:

1. declare the structural initial-state set,
2. provide the runtime `(state, duration)` distribution within that set.

That structural set drives model reduction. Reduction follows the states
declared by construction:

- the keys of `components`,
- the state passed to `at()`,
- the `initial_states` tuple passed to `per_individual()`,
- or the model's full state list when `per_individual(initial_states=None)`.

Runtime masses and runtime index values never shrink that structure. A declared
state with zero mass still remains part of the structural initial-state set.

Teach the constructors as a ladder from simple to powerful:

### 1. Single-state shorthand at solve entry

```python
model.solve(initial="healthy", horizon=30, steps_per_unit=12, ...)
```

This is the simplest entry path:

- one declared structural initial state,
- all mass starts there,
- duration is zero unless `initial_duration` is supplied.

It is convenience syntax for the explicit single-state form below.

### 2. Single-state explicit form

```python
jact.InitialDistribution.at("healthy", duration=2.0)
```

This exposes the object model directly:

- one declared structural initial state,
- one runtime duration assignment,
- reduction follows the declared state `"healthy"`.

### 3. Mixture over declared initial states

```python
jact.InitialDistribution(
    components={
        "healthy": {"mass": mass_h, "duration": d_h},
        "disabled": {"mass": mass_d, "duration": d_d},
    },
    normalise=True,
)
```

Here the state names are the declared structural initial-state set. `mass` and
`duration` are runtime numeric values attached to those states.

### 4. Per-individual indices into a declared initial-state tuple

```python
jact.InitialDistribution.per_individual(
    states=idx_array,
    duration=d_0_array,
    initial_states=("healthy", "disabled"),
)
```

`states` does not name model states directly in this mode. It indexes into the
declared `initial_states` tuple, and reduction follows that tuple.

### 5. Per-individual indices into the full model state list

```python
jact.InitialDistribution.per_individual(
    states=idx_array,
    duration=d_0_array,
    initial_states=None,
)
```

`initial_states=None` changes what the indices mean: they now refer to the
model's full state list, so no reduction is performed.

Core rules:

- `components` must be a non-empty mapping.
- each component payload must contain both `mass` and `duration`.
- `mass` and `duration` values may be scalars or `(batch,)` arrays.
- concrete `mass` and `duration` values must be non-negative.
- scalar and `(batch,)` component shapes must have compatible batch dimensions.
- masses are normalised per individual by default.
- `declared_initial_states` returns the structural initial-state tuple, or
  `None` for `per_individual(initial_states=None)`.
- `per_individual.states` is a traced `(batch,)` integer array.
- `per_individual.initial_states=<tuple>` means the indices are into that tuple
  and the solver reduces to the union of states reachable from it.
- `per_individual.initial_states=None` means the indices are into the model's
  full state list and no reduction is performed.

Reduction example:

```python
initial = jact.InitialDistribution(
    components={
        "healthy": {"mass": 1.0, "duration": 0.0},
        "disabled": {"mass": 0.0, "duration": 2.0},
    }
)
```

`"disabled"` is still part of the declared structural initial-state set even
though its runtime mass is zero, so reduction still follows the declared keys
`("healthy", "disabled")`.

Common confusions:

- Zero mass does not remove a declared state.
- Declared states are not inferred from runtime mass support.
- `per_individual(initial_states=(...))` and
  `per_individual(initial_states=None)` use different index spaces.
- `initial="healthy"` and `InitialDistribution.at("healthy", ...)` are the same
  model of the world; one is shorthand and the other is explicit.

State-space helpers perform eager name validation:

```python
state_space.initial_at(state, duration=0.0)
state_space.initial_distribution(components, normalise=True)
state_space.initial_per_individual(
    state_names=...,        # OR state_indices=...; exactly one is required
    state_indices=...,
    duration=0.0,
    initial_states=None,
)
```

`initial_per_individual()` is keyword-only. `state_names` are validated against
the state space and converted host-side. `state_indices` are a `(batch,)`
integer array indexing into `initial_states` if that tuple is supplied,
otherwise into the model's full state list.

## Pointwise functions

A pointwise function describes one policy at one time and one duration.
Jact owns the policy, time and duration axes and decides how to evaluate
the function over them. Pointwise functions are opt-in through
`jact.experimental` and can be mixed with the array-aware callables
described under [Intensity protocol](#intensity-protocol), which remain
valid.

```python
import jax.numpy as jnp
import jact
from jact.experimental import Shared, pointwise

@pointwise
def onset(t, d, *, attained_age, risk):
    return 0.004 * jnp.exp(0.06 * (attained_age - 40) + risk @ COEFFICIENTS)

@pointwise
def recovery(t, d, *, attained_age, selection):
    return jnp.interp(d, DURATION_KNOTS, selection) / (1 + 0.01 * attained_age)

@pointwise
def mortality(t, d, *, attained_age):
    return 0.0005 * jnp.exp(0.09 * (attained_age - 40))

model = jact.Model(
    states=("active", "disabled", "dead"),
    transitions={
        ("active", "disabled"): onset,
        ("disabled", "active"): recovery,
        ("active", "dead"): mortality,
        ("disabled", "dead"): mortality,
    },
    derived=pointwise({"attained_age": lambda t, age: age + t}),
)
result = model.solve(
    initial="active", horizon=30, steps_per_unit=12,
    age=ages,                      # (batch,)
    risk=features,                 # (batch, 4): one 4-vector per policy
    selection=Shared(selection),   # (20,): one table for every policy
)
```

### Scalar contract

`jact.experimental.pointwise(fn)` marks one function. Passing a mapping
marks every value, which is convenient for `derived`. The marked object
calls `fn` unchanged when called directly, so it can be tested with plain
scalars.

The solver evaluates a pointwise function as follows:

- `t` and `d` are scalars. `d` is the duration in the current state after
  any duration limit, including the exact duration of an initial point mass.
- Each policy input arrives without its policy axis and keeps its intrinsic
  feature axes. A solve input of shape `(batch, 4)` arrives as a 4-vector.
- `Shared` inputs and scalar inputs arrive whole.
- A pointwise derived field arrives as the value it returned for the same
  policy, time and duration. Fields can return any numeric PyTree.
- Only the keyword parameters the function names are passed. A function
  with `**kwargs` receives every available input and field.

| Function kind | Positional arguments | Return value for one policy and cell |
| --- | --- | --- |
| `transitions` intensity, payment, payment core | `t, d` | scalar |
| `exits` and `groups` intensity | `t, d` | vector with one entry per assigned transition |
| derived field | named `t`, `d` and dependencies | scalar, array or numeric PyTree |
| `Scaled` weight, view weight | `t` | scalar |
| `ScheduledEvent.when`, `DurationEvent` target | none | scalar |

Weights, event times and duration targets receive inputs and fields that do
not depend on duration, as for array-aware callables. A pointwise function
that names an unavailable field is an error. So is a wrong output rank, for
example a vector from a `transitions` intensity.

Pointwise functions must be pure and JAX-traceable. Reductions over a
policy's own feature axes are allowed. Python control flow on traced values
is a JAX tracing error; use `jnp.where` or `jax.lax.cond`. A pointwise
function cannot read another policy or duration cell, see the batch size or
branch on the grid size, because none of these is passed to it.

Jact evaluates a pointwise function by tracing it once for one cell and
mapping it with `jax.vmap` over only the axes its result depends on. A rate
that ignores `d` stays constant along the duration grid, so the solver can
use the same marginal storage as for an array-aware rate returning
`(batch, 1)`. Results agree with an equivalent array-aware model up to
floating-point rounding, and JAX derivatives with respect to policy and
shared inputs are available.

### Examples

```python
# Log-link intensity with a policy feature vector.
@pointwise
def lapse(t, d, *, features, coefficients):
    return jnp.exp(coefficients[0] + features @ coefficients[1:] - 0.2 * d)

# Interpolated table shared by every policy.
@pointwise
def mortality(t, d, *, attained_age, qx):
    return jnp.interp(attained_age, AGES, qx)

# Grouped predictor: one model predicts both exits from "active".
@pointwise
def active_exits(t, d, *, attained_age, risk):
    base = jnp.exp(-9.0 + 0.08 * attained_age + risk)
    return jnp.stack([0.3 * base, base])

model = space.build(exits={"active": active_exits}, transitions={...})

# Fitted trees: one prediction for one feature row.
@pointwise
def tree_rate(t, d, *, row, scale):
    return scale * jnp.exp(predict_trees(row[0], d, row[1] + t))

# Valuation weight.
discount = pointwise(lambda t, *, interest: jnp.exp(-interest * t))
views = {"pv": jact.cashflows.Total(weight=discount, terminal=True)}
```

`jact.wrappers.bind_intensity` and the other wrappers compose with the
marker: `pointwise(bind_intensity(apply_fn, params, feature_fn))` is
pointwise when `feature_fn` and `apply_fn` accept a single example.

### Input binding

Each named solve input is either a policy input or a shared input:

| Role | How to bind | Seen by a pointwise function |
| --- | --- | --- |
| policy | plain value; every nonscalar leaf has a leading policy axis | one policy's slice |
| shared | `Shared(value)` | the whole value |

Scalar leaves of a plain input are shared constants. Policy inputs set the
batch size and are split across devices. Shared inputs never set the batch
size and are replicated on every device. Use `Shared` for tables, fitted
parameters, neural network weights and any other array whose first axis is
not the policy axis. Wrap a whole input; to mix roles, pass two inputs.
Array-aware callables receive a shared input whole as well. A plain tuple
or list of equal-length tables is stacked into one array, like any
homogeneous sequence; bind a named tuple or dictionary to keep the tables
as separate operands.

Inputs are runtime operands: a solve inside `jax.jit` reuses its compiled
program when a shared table or policy value changes at the same shape, and
JAX can differentiate with respect to them. Values captured in a Python
closure are static parts of the program instead.

### Input schema

`jact.experimental.InputSchema` records the roles, PyTree structures,
intrinsic shapes and dtypes of the inputs without data:

```python
schema = jact.experimental.InputSchema.of(
    initial_states=("active", "disabled"),
    age=ages, risk=features, selection=Shared(selection),
)
schema.spec("risk").leaves      # (ShapeDtypeStruct((4,), float32),)
schema.shared                   # frozenset({"selection"})
schema.abstract(1024)           # shape-only inputs for 1,024 policies
bound, batch = schema.bind(dict(age=ages, risk=features, selection=selection))
```

`InputSchema.of` infers the schema from example values; the batch size is
not part of it. `bind` checks a batch against the schema, applies its
`Shared` bindings and returns the policy batch size. `abstract` returns
`jax.ShapeDtypeStruct` inputs for tracing without data. The optional
`initial_states` fix the declared initial-state set, which is structural.
The names `initial`, `initial_duration`, `callback` and `freeze_initial`
are rejected.

`pointwise_solver(model, schema=schema)` binds and checks every call's
inputs against the schema, so callers can pass plain arrays.

### Compiled plans

`jact.experimental.compile_plan(model, schema, *, horizon, steps_per_unit,
batch_size, dtype=None, engine="jax", probability=..., cashflows=None,
cashflow_views=None, record_every=1, occupancy=None, payments=None,
measures=None, checkpoint_every=None, policy_results=True, prepare=False,
reassociate=True, **options)`
compiles one executable
for `batch_size` policies before any data arrive. The schema must declare
`initial_states`. `options` are the keyword-only solve options such as
duration limits and `derived`. The outputs are either a
[query](#queries) (`occupancy`, `payments`, `measures` and
`checkpoint_every`, as for `PointwiseSolver.query`) or the legacy
`probability` and `cashflow_views`; passing both raises `TypeError`.

```python
plan = jact.experimental.compile_plan(
    model, schema, horizon=30, steps_per_unit=12, batch_size=4096,
    cashflows=cashflows, cashflow_views={"pv": jact.cashflows.Total(terminal=True)},
    record_every=12,
)
portfolio = plan.run(initial, age=ages, risk=features, selection=selection)
portfolio.result      # ModelResult for every policy, in input order
portfolio.totals      # {"pv": total over all policies}
portfolio.batches     # executions of the compiled program

plan = jact.experimental.compile_plan(
    model, schema, horizon=30, steps_per_unit=12, batch_size=4096,
    cashflows=cashflows, record_every=12,
    occupancy=Occupancy(),
    payments={"pv": Payments(weight=discount, terminal=True)},
    measures={"claims": TransitionCount(("active", "disabled"), terminal=True)},
)
portfolio = plan.run(initial, age=ages, risk=features, selection=selection)
portfolio.result      # QueryResult for every policy, in input order
portfolio.totals      # {"pv": ..., "claims": ...} over all policies
```

`plan.diagnostics` reports `compilations`, `executions`, the `selected`
candidate and `batch_size`. `argument_bytes`, `output_bytes` and
`temporary_bytes` describe one batch of the compiled executable, or are
`None` where the backend does not report them. `host_to_device_bytes` and
`device_to_host_bytes` accumulate over every `run` and `stream`.
`peak_device_bytes` is the allocator peak of the first device for the whole
process, or `None` without allocator statistics.

`run` and `stream` execute concrete batches on a compiled executable. They
cannot be differentiated or traced: inside `jax.grad` or `jax.jit` they
raise `TypeError`. Differentiate `Model.query` on a batch instead.

When `cashflows` is given, `compile_plan` traces every declared payment
once with abstract inputs from the schema, including components the
request does not select, and raises `ValueError` if one fails. Solves
outside compiled plans trace only the selected components.

`run(initial, **inputs)` takes any number of policies. It splits them into
batches of `batch_size`, pads the final batch with copies of its last
policy at zero initial mass and drops the padded rows. Every terminal
payment, measure or cashflow view leaf is also summed over the portfolio
in `totals`; the executable sums each batch under a valid-row mask, so
padded rows never contribute. `initial` is any form accepted by `solve`
whose declared initial states equal the schema's.

`portfolio.sums` has the structure of the result with every leaf summed
over valid policies: occupancy per snapshot and state, interval flows per
interval and terminal flows as scalars. A plan compiled with
`policy_results=False` returns only these sums (`portfolio.result` is
`None`), so the executable never materializes per-policy outputs.

`stream(chunks, **shared)` values a portfolio that arrives in pieces.
`chunks` yields `(initial, policy_inputs)` pairs of any size, held on the
host; shared inputs are passed once as keywords and stay on the device.
Batches are sliced from each chunk on the host and transferred one at a
time, so device memory depends on the batch and chunk size, not on the
portfolio. The last batch of each chunk is padded, so chunks that are
multiples of `batch_size` avoid that work. Per-policy results, if
compiled, are gathered on the host in input order. They are fetched one
batch behind the solve, so up to two batches of results are on the device.

```python
plan = jact.experimental.compile_plan(..., policy_results=False)
portfolio = plan.stream(read_chunks(), rates=tables)
portfolio.totals["pv"]        # portfolio present value
portfolio.sums.occupancy      # (snapshots, states) expected policy counts
```

Inputs bind through the schema, so shared inputs can be passed as plain
arrays. New values of the same shape and dtype, including new tables,
reuse the executable. `plan.compilations` stays at one and
`plan.executions` counts batches. A different initial-state set, input
structure, shape or dtype raises `ValueError`. The grid, horizon, outputs
and model are fixed when the plan is compiled; passing them to `run` raises
`TypeError`. Legacy compiled plans need a built-in probability output or
`None`. `engine` selects `"jax"`, `"pallas"` or `"auto"` as for
[`pointwise_solver`](#experimental-pointwise-gpu-solver).

### Mixing with array-aware callables

A pointwise function can read solve inputs and pointwise derived fields. It
cannot read a derived field computed by an array-aware function; mark that
field pointwise instead. An array-aware callable can read a pointwise field.
A field that depends on duration arrives with leading `(batch or 1,
duration or 1)` axes. Other fields arrive like solve inputs, with a leading
policy axis when they vary by policy.

## Intensity protocol

`jact.typing.Intensity` describes every single-transition intensity callable:

```python
def intensity(
    t: jnp.ndarray,
    d: jnp.ndarray,
    /,
    **kwargs: Any,
) -> jact.typing.ArrayLike: ...
```

Arguments:

| Arg | Type | Meaning |
|---|---|---|
| `t` | scalar float | Clock time |
| `d` | `(1, D)` | Duration grid broadcast over batch |
| `**kwargs` | arrays or JAX pytrees of arrays | Solve inputs and resolved derived fields |

Interpretation:

- `t` is clock time,
- `d` is duration in the current state,
- `**kwargs` include solve inputs and derived fields. Scalar input leaves with
  shape `()` are replicated constants and do not define batch size. Non-scalar
  input leaves use axis 0 as the batch axis. A rank-1 value such as
  `jnp.arange(batch_size)` is batched
  with one scalar per individual; a value with shape `(batch_size, 1)` is also
  batched, with one length-1 vector per individual.
- Batch size is inferred only from solver inputs: `InitialDistribution`
  masses/durations, per-individual `initial`, `initial_duration`, and
  non-scalar covariates. If none of those has a batch axis, the solve represents
  one individual. Callable outputs never define batch size.
- attained-age or calendar-time effects are expressed through covariates such
  as `baseline_age + t`.

Return shapes:

| Assignment mode | Shape |
|---|---|
| `transitions` | broadcastable to `(batch, D)` |
| `exits` | leading target axis; each selected output broadcastable to `(batch, D)` |
| `groups` | leading transition axis; each selected output broadcastable to `(batch, D)` |

The multi-output `exits` and `groups` forms implement
`jact.typing.GroupedIntensity`. The two protocols have the same Python call
signature; separate names document their different output-shape semantics.

Useful single-transition return shapes include scalar `()`, `(D,)`, `(1, D)`,
`(batch, 1)`, and `(batch, D)`.

All intensity callables must be pure and JIT-compatible.

## Fitted-model wrappers

The wrapper helpers adapt fitted model inference functions to the intensity
protocol above. They are framework-agnostic closures; no `StateSpace` or
solver changes are involved.

### Single intensity

```python
jact.wrappers.bind_intensity(
    apply_fn,
    params,
    feature_fn,
    *,
    model_state=None,
    apply_kwargs=None,
)
```

The returned callable has the ordinary intensity signature:

```python
intensity(t, d, **kwargs) -> jnp.ndarray
```

Call flow:

```python
features = feature_fn(t, d, **kwargs)
raw = apply_fn(params, features, **apply_kwargs)
```

If `model_state is not None`, the apply call receives a variable mapping:

```python
raw = apply_fn({"params": params, **model_state}, features, **apply_kwargs)
```

The raw output must be broadcastable to `(batch, D)`. The returned hazard is
`jnp.maximum(raw, 0.0)`.

### Grouped and exit intensities

```python
jact.wrappers.bind_grouped_intensity(
    apply_fn,
    params,
    feature_fn,
    *,
    output_count,
    output_axis=-1,
    model_state=None,
    apply_kwargs=None,
)

jact.wrappers.bind_exit_intensity(
    apply_fn,
    params,
    feature_fn,
    *,
    output_count,
    output_axis=-1,
    model_state=None,
    apply_kwargs=None,
)
```

`bind_exit_intensity()` is an alias-shaped helper for readability when the
callable is passed through `exits={...}`. Both helpers move `output_axis` to
the front and require `output_count` on that normalized leading axis. Each
selected output must be broadcastable to `(batch, D)`. For example, model
output `(batch, D, K)` uses `output_axis=-1`, while output `(K, batch, D)` uses
`output_axis=0`.

The returned grouped hazard is `jnp.maximum(normalized, 0.0)`.

Construction validation:

- `apply_fn` and `feature_fn` must be callable.
- `model_state` must be a mapping or `None`.
- `apply_kwargs` must be a mapping or `None`.
- `output_count` must be a positive integer.
- `output_axis` must be an integer.

## Cashflows

### Declaration

Use `model.state_space` to declare cashflows for the states and transitions in
the model.

```python
cashflows = model.state_space.cashflows({
    "premium": jact.cashflows.StateRate({"healthy": premium_fn}),
    "death": jact.cashflows.TransitionLump({("healthy", "dead"): death_fn}),
    "bonus": jact.cashflows.ScheduledEvent(
        when=event_time_fn,
        payments={"healthy": bonus_fn},
    ),
    "waiting_period": jact.cashflows.DurationEvent(
        at_durations={"disabled": 0.25},
        payments={"disabled": disability_bonus_fn},
    ),
})
```

The returned object is a `CashflowDeclaration` with this surface:

```python
cashflows.state_space
cashflows.names
cashflows.component("premium")
cashflows.derived
cashflows.cores
```

Validation is structural:

- `cashflows()` requires a non-empty component mapping,
- component names must be non-empty strings,
- `StateRate` keys must be declared states,
- `TransitionLump` keys must be declared transitions,
- `ScheduledEvent.payments` keys must be declared states,
- `DurationEvent.at_durations` and `DurationEvent.payments` keys must be the
  same declared states,
- every payment value must be a callable or a `Scaled` reference to a defined
  core; every `ScheduledEvent.when` must be callable,
- every `DurationEvent.at_durations` value must be a scalar or callable.

### Component kinds

- `StateRate(payments)` records expected payment rate while occupying an
  attached state.
- `TransitionLump(payments)` records expected payment when an attached
  transition occurs.
- `ScheduledEvent(when=..., payments=...)` records expected payment at one
  deterministic event time per individual, conditional on the occupied state at
  that time.
- `DurationEvent(at_durations=..., payments=...)` records a one-time expected
  payment when duration in an attached occupied state reaches that state's
  target duration.

`StateRate` and `TransitionLump` take their `payments` mapping positionally.

### Named payment cores

Use `Scaled(core: str, *, weight=1.0)` in any payment mapping to reuse the
integrated contribution of a named payment function:

```python
from jact import cashflows as cf

def eligible(t, d, **kwargs):
    return jnp.where(d >= 0.5, 1.0, 0.0)

cashflows = state_space.cashflows(
    {
        "income": cf.StateRate({
            "disabled": cf.Scaled(
                "eligible", weight=lambda t, **kw: 0.60 * kw["salary"],
            ),
        }),
        "pension": cf.StateRate({
            "disabled": cf.Scaled(
                "eligible", weight=lambda t, **kw: 0.10 * kw["salary"],
            ),
        }),
    },
    cores={"eligible": eligible},
)
```

`cores` is an optional keyword-only mapping of non-empty names to ordinary
`jact.typing.Payment` callables. Its entries are copied into an immutable
`CashflowDeclaration.cores` mapping. Names are local to that declaration and
independent of component and derived-field names. Each reference selects the
single registered definition; independently constructed payment declarations
can share by name without reusing a callable object. Unknown references are
rejected during declaration validation, including on unreachable attachments.
Unused definitions are allowed and are not evaluated.

The same core name shares a complete base contribution within each compatible
attachment context, once per inner step:

| Component kind | Additional context required for sharing |
| --- | --- |
| `StateRate` | Same occupied state |
| `TransitionLump` | Same transition |
| `ScheduledEvent` | Same occupied state and same `when` callable object |
| `DurationEvent` | Same occupied state and same scalar target value or target callable object |

Different kinds never share contributions. Distinct core names remain distinct,
even if they map to the same function. Ordinary payment callables continue to be
evaluated per attachment; use `Scaled("eligible")` for a unit-weight use of a
named core. The core itself is not an output component. Scaled consumers remain
separate named components for all views, including totals and attribution.

The weight may be `None` (unity), a Python scalar, a rank-zero array, or a
`jact.typing.Weight` callable `(t, **kwargs)` returning a scalar or a value
broadcastable to `(batch,)`. Per-individual weights are passed as solve inputs
and returned by a callable. Weight callables receive inputs and time-only
derived fields, without `d` or fields depending directly or indirectly on `d`.
Negative and zero weights are allowed.

Weights multiply the complete base contribution, including point masses and
same-step transfer corrections, before component aggregation and before view
weights. State-rate and transition-lump weights use the inner-step midpoint;
scheduled-event and duration-event weights use the step left endpoint under
the existing event rounding rules. Weights are applied before `record_every`
or terminal accumulation, so time-varying factors retain their inner-step
sampling. Payment duration limits apply to core evaluation as for ordinary
payments. Moving multiplication outside a reduction may change floating-point
rounding slightly.

`Scaled` is a declaration, not a callable. Its `core` must be a name; nested
wrappers and references inside `cores` are not supported. Core definitions must
follow the same pure, JAX-compatible callable conventions as ordinary payments.

### Callable protocols

Payment callables for all component kinds implement `jact.typing.Payment`:

```python
def payment(t, d, **kwargs) -> jact.typing.ArrayLike: ...
```

The `**kwargs` argument follows the same batch-axis rule as intensity
callables. The return value must be broadcastable to `(batch, D)`.

Scheduled-event timing implements `jact.typing.When`:

```python
def when(**kwargs) -> jact.typing.ArrayLike: ...
```

The `**kwargs` argument follows the same batch-axis rule as intensity
callables. The return value must be scalar or broadcastable to `(batch,)`: one
event time per individual.

Duration-event target duration callables implement `jact.typing.DurationAt`:

```python
def at_duration(**kwargs) -> jact.typing.ArrayLike: ...
```

`at_durations` values are target state durations. They may be Python scalars,
rank-0 arrays, or callables returning a scalar or value broadcastable to
`(batch,)`.

### Scheduled-event policy

Scheduled events are intentionally narrow:

- one event time per individual,
- event times may depend on solve-time covariates,
- times near a solver grid point are snapped to that grid point to absorb
  floating-point noise,
- other off-grid times are floored to the step that starts before the event,
- `event_time < 0` or an effective step outside the solver grid produces no
  payment,
- an event at the right boundary `t = horizon` produces no payment because no
  solver step starts there,
- payment evaluation uses the left endpoint `t_n` and the left duration grid,
  not the midpoint sample,
- state occupancy uses the pre-step convention: the event sees the state before
  transitions for that step are applied.

Multiple event times per component are out of scope.

### Duration-event policy

Duration events are keyed by target duration already spent in the occupied
state, not by calendar time or elapsed time since the solve started:

- each attached state has one target duration per individual,
- a state receives a duration-event payment only when it has both an
  `at_durations` target and a payment callable in the component declaration,
- target durations may depend on solve-time covariates,
- effective target durations lie on the solver duration grid,
- target durations near a solver grid point are snapped to that grid point to
  absorb floating-point noise,
- other off-grid target durations are floored to the duration-grid cell that
  starts before the supplied target, matching scheduled-event indexing,
- a negative target duration or an effective target duration outside the solver
  grid produces no payment,
- an event at duration `horizon` produces no payment because no solver step
  starts at the right boundary,
- payment evaluation uses the step left endpoint `t_n` and the effective target
  duration, not the midpoint sample,
- state occupancy uses the pre-step convention: the event sees mass occupying
  the state before transitions for that step are applied,
- point masses keep their exact starting duration, which need not lie on the
  solver grid,
- a point mass pays when its exact current duration reaches the effective target
  duration during the solve; starts already past the effective target do not
  pay, while starts exactly at the effective target pay at the first solver
  step,
- density mass pays from the matching effective duration-grid cell.

Duration events are one-time boundary events. They are not recurring rates for
all durations greater than or equal to the target duration.

### Recording semantics

Cashflow streams use interval accumulation:

- each streamed entry is the sum of all inner-step contributions in that record
  interval,
- scheduled events contribute to the unique interval containing their effective
  event time,
- probability output uses snapshot semantics instead and includes time zero.

Host-side post-processing:

- cumulative streamed output: `jnp.cumsum(stream, axis=0)`,
- terminal-from-stream output: `stream.sum(axis=0)`.

### Views

Aggregation and time-only weighting are declared per solve through
`cashflow_views`:

```python
cashflow_views = {
    "raw": jact.cashflows.Raw(),
    "benefits": jact.cashflows.Group(["death", "bonus"]),
    "total": jact.cashflows.Total(),
    "by_state": jact.cashflows.ByState(),
    "by_kind": jact.cashflows.ByKind(),
}
```

View types:

| View | Constructor | Output leaves |
|---|---|---|
| `Raw` | `Raw(name=None, *, weight=None, terminal=False)` | All declared components when `name is None`; one named component otherwise |
| `Group` | `Group(members, *, weight=None, terminal=False)` | One leaf summing the named components |
| `Total` | `Total(*, weight=None, terminal=False)` | One leaf summing all components |
| `ByState` | `ByState(*, weight=None, terminal=False)` | One leaf per reachable state in the reduced solve |
| `ByKind` | `ByKind(*, weight=None, terminal=False)` | One leaf per component kind |

Shared view fields:

- `weight`: `None`, a Python scalar, a rank-0 array, or a
  `jact.typing.Weight` callable
  `(t, **kwargs)` returning a scalar or value broadcastable to `(batch,)`.
  Rates and transition lumps use the inner-step midpoint. Scheduled and
  duration events use the left endpoint. A mixed view weights these subtotals
  separately before summing them. Callable weights receive solve inputs and
  duration-independent derived fields.
- discounting is one example of user-supplied weighting logic, for example
  `weight=lambda t, **kwargs: jnp.exp(-0.03 * t)`.
- more complex term-structure or valuation logic belongs in user code passed
  through `weight=`; `jact` does not provide a built-in discounting helper.
- `terminal`: `False` streams one entry per `record_every` interval.
  `True` collapses the time axis and returns one `(batch,)` accumulator per
  leaf.

Default and validation rules:

- if `cashflows` is supplied and `cashflow_views` is omitted or `None`, the
  solver uses `{"raw": Raw()}`,
- if `cashflows is None`, any non-`None` `cashflow_views` is rejected,
- `cashflow_views={}` is allowed and returns an empty `result.cashflows`
  mapping,
- view names must be non-empty strings,
- `Raw(name=...)` and `Group(members)` must reference declared component names,
- `Group.members` is frozen during validation,
- `terminal` must be `bool`,
- non-scalar array weights must be broadcastable to `(batch,)`.

Semantics:

- `Raw()` returns every declared component.
- `Raw(name)` returns one named component.
- `Group(members)` returns the sum of the named components.
- `Total()` returns the sum of all components.
- `ByState()` returns one key per reachable state in reduced order, including
  zero-valued leaves for reachable states with no contributions. `StateRate`
  contributes to the occupied state, `TransitionLump` contributes to the source
  state, and `ScheduledEvent` and `DurationEvent` contribute to the pre-step
  occupied state.
- `ByKind()` returns keys `"state_rate"`, `"transition_lump"`,
  `"scheduled_event"`, and `"duration_event"`, including zero-valued leaves
  when a kind is absent.

## Solver

Call through `model.solve(...)` or `jact.solve(model, ...)`.

```python
def flat_discount(t, **kwargs):
    return jnp.exp(-0.03 * t)


result = model.solve(
    initial="healthy",
    horizon=10,
    steps_per_unit=12,
    probability=jact.probability.StateProbability(),
    cashflows=cashflows,
    cashflow_views={"pv": jact.cashflows.Total(weight=flat_discount, terminal=True)},
    record_every=12,
    age=age_array,
)
```

Parameters:

| Parameter | Type | Meaning |
|---|---|---|
| `initial` | `str`, `(batch,)` int array, or `InitialDistribution` | Initial condition |
| `initial_duration` | float or `(batch,)` array | Only valid with `str` and `(batch,)` `initial` forms |
| `horizon` | positive int | Number of time units |
| `steps_per_unit` | positive int | Solver steps per time unit |
| `probability` | `ProbabilityOutput`, callable, or `None` | Probability reducer; default is `jact.probability.StateProbability()` |
| `cashflows` | `CashflowDeclaration` or `None` | Cashflow components to evaluate |
| `cashflow_views` | mapping or `None` | Solve-time views; requires `cashflows` |
| `record_every` | positive int | Must divide `horizon * steps_per_unit` |
| `devices` | int, sequence of `jax.Device`, or `None` | Optional local devices for batch-sharded execution |
| `intensity_duration_limit` | float, int, or `None` | Keyword-only; hold intensities constant in duration above this cutoff |
| `payment_duration_limit` | float, int, or `None` | Keyword-only; hold payment values constant in duration above this cutoff |
| `probability_duration_limit` | float, int, or `None` | Keyword-only; compress older continuous probability into a fixed-duration tail |
| `derived` | mapping or `None` | Solve-level named field functions, combined with model and cashflow fields |
| `**kwargs` | arrays | Scalar constants or covariates with a shared leading batch dimension |

Validation and defaults:

- `initial_duration` with an `InitialDistribution` is rejected,
- reserved covariate names `initial` and `initial_duration` are rejected,
- legacy kwargs `callback` and `freeze_initial` are rejected,
- `cashflows` must be declared on the model's topology: from
  `model.state_space` or from a state space with the same states in the same
  order and the same transitions,
- non-scalar covariate values must have shape `(batch, ...)` with a shared
  leading batch dimension; scalar covariates are replicated constants,
- `record_every` must divide `horizon * steps_per_unit`,
- `devices` must not be `bool`,
- integer `devices` counts must be positive,
- requested integer `devices` counts cannot exceed the number of available
  local devices,
- `devices=None` uses the single-device JIT path; `devices=1` also stays on
  that path; selecting two or more local devices splits the batch axis across
  devices and restores the documented output shapes.

### Experimental pointwise GPU solver

`jact.experimental.pointwise_solver(model, *, engine="auto", schema=None,
prepare=False, reassociate=True)` returns a reusable `PointwiseSolver`. Its `solve` method
takes the same arguments and returns the same `ModelResult` as
`model.solve`. Engine selection is separate so `engine` and `backend`
remain valid covariate names. An optional [`InputSchema`](#input-schema)
binds and checks the inputs of every call.

With `prepare=True` the solver traces eligible pointwise intensities,
payments, event dates and duration targets, `Scaled` weights and view or
query weights into one program. Pointwise derived fields participate in
the same graph. Pointwise `groups` and `exits` retain their original
vector slots after state pruning. Policy inputs form one row and `Shared`
inputs remain runtime parameters, so table changes at fixed shapes reuse
the executable.

The compiler can prepare expressions depending on policy, duration,
time or policy and time. A time-only lookup uses one series per clock.
Policy-only values can be shared across events and intensities. Scheduled
payments use the left grid and exact durations at the left endpoint.
Duration events use each policy's effective grid-aligned target, subject
to the payment limit. A weight spanning events and midpoint payments
keeps separate samples for both clocks. Array-aware callables and
callbacks with unknown keyword dependencies retain ordinary evaluation.

With `prepare=True`, the default `reassociate=True` allows sums and
products to combine operands with the same dependencies first. Grouping
can change rounding, cancellation, overflow and underflow, including
whether a result is infinite or NaN. The compiler can also factor a
common multiplier or combine `exp(a) * exp(b)` into `exp(a + b)` when
static bounds keep the products in the normal range. Factoring requires
terms that cannot cancel. No rule enables fast math.

Use `reassociate=False` to preserve written arithmetic. Both modes fold
literal constants and can evaluate a shared parameter-only scalar once
per solve. Its value and gradients follow the current parameters.
Prepared values are
runtime operands of the solve, so use it under `jax.jit` or in a
[compiled plan](#compiled-plans) (`compile_plan(..., prepare=True)`);
`explain` reports each prepared value and its bytes. Preparation stays
opt-in until its placement decisions come from measured costs.

**Calling the factory promises locality.** Each intensity, payment, weight
and derived field must give the same answer for a policy and duration cell
regardless of the batch, duration grid, padding or ordering. It can use the
clock, that duration, shared parameters, and that policy's inputs.
[Pointwise functions](#pointwise-functions) keep this promise by
construction. Array-aware callables are also accepted; for them,
normalizing across policies, broadcasting `d.mean()`, looking up
neighboring cells or branching on grid size violates the promise even if
the returned shapes are correct. Shape checks cannot establish
independence. Use ordinary `model.solve` for callbacks that need the full
grid or batch.

```python
import jax.numpy as jnp
import jact
from jact.experimental import pointwise

@pointwise
def recovery(t, d, *, age):
    return 0.8 * jnp.exp(-0.9 * d) / (1 + 0.01 * age)

model = jact.Model(
    states=("active", "disabled", "dead"),
    transitions={
        ("active", "disabled"): pointwise(lambda t, d: 0.04 * jnp.exp(-0.1 * d)),
        ("active", "dead"): pointwise(lambda t, d: 0.01),
        ("disabled", "active"): recovery,
        ("disabled", "dead"): pointwise(lambda t, d: 0.02),
    },
)
initial = model.state_space.initial_distribution({
    "active": {"mass": 0.9, "duration": 0.0},
    "disabled": {"mass": 0.1, "duration": 1.5},
})
inputs = dict(initial=initial, horizon=30, steps_per_unit=12,
              age=jnp.linspace(35, 75, 8192, dtype=jnp.float32))
solver = jact.experimental.pointwise_solver(model, engine="pallas")
decision = solver.explain(**inputs)
result = solver.solve(**inputs)
reference = model.solve(**inputs)
```

`explain` takes the same solve arguments and returns a `Decision` with
`engine` and `reason` before numerical execution. It can trace callbacks.
Invalid requests and kernel failures propagate to the caller.

The decision also reports the selected local `devices`, continuous state
`storage` in reduced order, and Pallas `stage_widths`. Storage is `empty`,
`marginal`, `window`, `grid` or `grid+tail`. Exact initial points are separate.
Storage follows each state's needs: a state without inflow is `empty` unless
the output exposes cells or tail. Under minimum-duration occupancy, JAX stores
an absorbing state as a `window` of cells below the largest minimum plus one
exact overflow cell. During tracing it also windows a state whose intensities
and payments do not depend on duration. Pallas keeps its grid.
JAX reports the initial plan and can further collapse uniform grids during
tracing. `output_bytes` estimates the requested arrays at the solve dtype
and is `None` for custom reducers. `checkpoint_bytes` estimates the largest
per-device carry passed between Pallas stages, including partial cashflows.
For Pallas, `carry_bytes_per_policy` describes the largest stage and
`callback_bytes_per_cell` estimates live callback values before compiler
optimization. `scalar_operations` estimates expansion during tracing.
`register_words_per_thread` models 32-bit words for replicated scalars and
lane-local slices of cohort vectors and callback values. `spill_bytes_per_thread`
reports the modeled excess above 255 words. These estimates omit compiler
temporaries, allocation overhead and optimization effects. Measure actual
peak memory and spills separately.

When the model or the cashflow declaration binds rates produced by automatic
preparation, `preparation` lists each value prepared outside the time loop
once, as a mapping with its sampling `domain`, `consumers`, `samples`,
`bytes` and `reason`, plus one `"loop"` record per rate naming the
operations left in the loop. `preparation_bytes` sums the prepared bytes.
Both are empty for models without prepared rates. Preparation adds the
terms of a sum that share their dependencies first, so a fitted ensemble
prepares one value per dependency class rather than per tree. Rounding
can differ from the written order.

- `"jax"` always uses the ordinary solver.
- `"pallas"` requests a forward solve on local NVIDIA CUDA 12 GPUs
  with matching grid and solver precision. Use float32 with x64 disabled
  or float64 with `JAX_ENABLE_X64=1`. JAX, jaxlib, `jax-cuda12-plugin` and
  `jax-cuda12-pjrt` must all be 0.4.38 or all be 0.7.2. See the
  [tested configurations](../notes/reflections/gpu_portability.md).
  Unsupported requests raise `ValueError`. Keep the CPU platform available
  for JAX validation callbacks when using traced initial indices.
- `"auto"` uses JAX for the entire solve outside the measured GPU workload
  or under JAX transformations, including `jit`. The current GPU selection
  covers eager float32 JAX 0.4.38 RTX A4000 calls with x64 disabled,
  8,192 policies, 360 monthly steps,
  a recurrent pair with competing exits to one absorbing state, two initial
  states, one float32 policy vector and bounded scalar callback work.
  Probability-only solves record each step. Payment solves record annually
  with one state rate, two exit lumps and a terminal total. See
  [GPU measurements](../notes/reflections/generated_gpu_solver.md).
  Hardware and workload thresholds are experimental.

Explicit Pallas accepts all seven built-in probability outputs, `None`,
and all three duration limits. It handles the default raw stream, all other
cashflow views, both event kinds, rates, lumps, shared cores and `Scaled`.
Terminal and streamed views can coexist. An empty view mapping stays empty.
A solve with no result leaves can be elided by the compiler.
Custom probability reducers require JAX. Explicit Pallas accepts a local
device count or a sequence of distinct local devices in the desired order.
With multiple visible GPUs, the default chooses the first and automatic
selection stays on JAX. Policy shards replicate scalar and `Shared` fields, repeat the
last valid policy and duration for padding and give padded rows zero mass.
Only single-GPU CUDA execution has been verified. See
[device sharding](#device-sharding).
Pallas supports forward `jit` and `vmap` on a single GPU. A mapped
scenario axis is independent of the policy axis. Both orders of `jit` and
`vmap` and nested maps are tested. Use `model.solve` for derivatives and
for combining policy sharding with transformations.
The [forward execution report](../notes/reflections/forward_execution.md)
lists the tested combinations and the automatic selection boundary.

Pallas checks callback output shapes on the applicable logical grid or
per-policy point vector. The generated expression then uses singleton
policy and duration axes. Scalars stay scalar and feature axes are
preserved. A pointwise function is traced directly on scalars, and
`Shared` inputs are loaded whole like captured arrays. The supported JAX
subset includes

- arithmetic, exponentials, `floor`, `ceil`, `square`, `tanh`, `relu` and
  `softplus`,
- stacking, static indexing, `lax.dynamic_slice` with static slice sizes
  and feature reductions with `sum`, `prod`, `min`, `max`, `any` and `all`,
- boolean selections, pure `lax.cond` branches, nested JIT functions and
  captured numerical arrays. Both branches must be supported. The compiler
  can evaluate both and select a result per cell.

Per-cell arrays must be nonempty and have type float32, int32 or
boolean. With x64 enabled, float64 and int64 are also supported. Empty
PyTree containers are allowed. JAX infers the solver dtype from the floating
initial masses, durations and covariate leaves. With x64 enabled, a strong
float32 input can keep the solver in float32 even though the grid uses
float64. Explicit Pallas rejects this mismatch. To request a double solve,
supply a float64 input, for example `initial_duration=jnp.float64(0)`.

A dot product with matching float32 or float64 operands can contract one
feature axis, including with a separate matrix per policy.
Request full precision with
`jnp.matmul(x, w, precision="highest")`. Default matmul precision can use
reduced-precision arithmetic on CUDA. The compiler expands these small
contractions to scalar operations. Use JAX for larger matrix products,
general gathers and callbacks containing `lax.scan`.

The explicit solver requires a nonempty batch. The planner checks signed
32-bit buffer indexing, the device budget for results and checkpoints
when available, and a tracing budget of 4,096 scalar operations per cell
program. The latter includes inputs and constants, operands of reductions,
expanded contractions, dynamic windows and nested branches. These checks
cannot guarantee that a compiled program fits. They never shorten a
projection or insert a duration limit.

### Duration-limit approximations

All three limits default to `None`. Each accepts a finite, nonnegative Python
numeric scalar (`int` or `float`, excluding booleans), in the model's duration
units. Arrays and traced values are rejected. The limits are static JIT
configuration; changing one can recompile the solve. They are independent and
can be combined in any ordering. `StateSpace` and model construction do not
change. With all three disabled, numerical behavior and output structures are
unchanged.

`intensity_duration_limit=L` evaluates intensities at `min(d, L)` while keeping
clock time `t` unchanged. The solver evaluates only existing duration samples
through `L` and, when needed, one shared threshold sample; older grid cells
reuse its value. `payment_duration_limit` applies the same rule to `StateRate`,
`TransitionLump`, `ScheduledEvent`, and duration-event payment values. Separate
compact layouts preserve midpoint and left-endpoint sampling. Payment limits
do not affect probabilities. Event timing and cashflow weights do not change.
Both function limits apply to initial point masses at their actual evolving
durations, as well as to continuous probability.

For `probability_duration_limit=P`, let `N = horizon * steps_per_unit`. The
regular grid retains `K = min(N, floor(P * steps_per_unit) + 1)` cells, with
near-integer products snapped before flooring (absolute tolerance `1e-10`).
Their left nodes are `k / steps_per_unit <= P`, apart from that rounding
tolerance. There is always at least one regular cell. Simulation still takes
`N` steps, independent of `K`.

When `K=N`, transport matches the uncompressed grid. The tail remains present
for diagnostics at duration `P`, but its mass stays zero because no regular
cells were omitted.

Surviving continuous probability shifting beyond the retained grid enters one
additional tail. Its mass starts at zero and its representative duration is
always exactly `P`; it never ages, including while empty. The tail obeys the
usual survival and competing-exit formulas. Exits reset destination duration
and take part in the usual same-step transfers. With one retained cell, the
part of midpoint inflow destined for the first omitted cell enters the tail.
Tail occupancy and exits contribute to state-rate, transition-lump, and
scheduled-event payments. Tail functions are evaluated at `P`, or at their
own smaller function limit, reusing the threshold sample when available.

Initial point masses remain separately tracked at their true durations, even
above `P`; they are never merged into the tail. Compression discards duration
heterogeneity and further aging only for older continuous probability.

`DurationEvent` keeps its existing snapping and horizon rules. Continuous
payments come only from retained regular cells; omitted cells contribute zero,
and the tail never triggers a duration event. Initial point-mass events still
trigger at their true durations, including targets above `P`. Scalar and
callable targets (including traced targets) are accepted without
compression-specific rejection or warnings. Consequently, targets beyond the
retained grid can miss continuous-probability payments. Choose cutoffs with
that approximation in mind.

Use `Tail()` or compressed `Full()` for tail diagnostics. `ModelResult` does not
automatically retain diagnostic fields or approximation settings. No automatic
cutoff selection, weighted-mean tails, multiple buckets, or public comparison
utility is provided.

### Device sharding

`devices` controls optional local multi-device execution. The public result
shapes are unchanged for every setting:

- `devices=None`: use the ordinary single-device `jax.jit` solver path,
- `devices=1`: explicitly select one local device and still use the
  single-device path,
- `devices=N` with `N >= 2`: select the first `N` local devices and run the
  solver with `jax.pmap`,
- `devices=(device0, device1, ...)`: run on the supplied local device
  sequence.

The experimental Pallas path uses `pmap` even for one explicitly selected
device to preserve placement when multiple GPUs are visible.

Multi-device execution shards only the leading batch axis. Every non-scalar
solver covariate in `**kwargs`, every initial mass/duration array, and every
solver carry leaf is padded if needed so the batch divides evenly by the
selected device count, then reshaped from `(batch, ...)` to
`(devices, per_device_batch, ...)`. Scalar covariates and inputs bound with
`jact.experimental.Shared` are passed to every device unchanged.

Inside intensity, payment, scheduled-event, and callable weight functions on
the multi-device path, each callable sees only its local shard:

```python
age = jnp.arange(5)          # public shape: (5,)
x = jnp.ones((5, 4))         # public shape: (5, 4)

result = model.solve(..., devices=2, age=age, x=x)
```

The batch is padded from 5 to 6, split across 2 devices, and each callable sees
local arrays shaped like:

```python
kwargs["age"].shape == (3,)
kwargs["x"].shape == (3, 4)
```

Scalar covariates with shape `()` keep that scalar shape inside callables on the
multi-device path.

The padded rows are internal only. Solver outputs are merged back and sliced to
the original public batch size, so probability leaves still use `(T, 5, ...)`,
streamed cashflow leaves still use `(T_out, 5)`, and terminal cashflow leaves
still use `(5,)`.

Only axis 0 is treated as the batch axis. For example:

| Public kwarg shape | Meaning |
|---|---|
| `(B,)` | one scalar per individual |
| `(B, 1)` | one length-1 vector per individual |
| `(B, K)` | one length-`K` vector per individual |
| `(B, T, K)` | one `(T, K)` array per individual |

All non-batch dimensions are preserved on each shard. Scalar covariates with
shape `()` are replicated constants and do not define the batch size.

Initial forms:

- `initial="healthy"` means all individuals start in that state at duration
  `initial_duration`,
- `initial=idx_array` means a traced `(batch,)` integer array indexing into the
  model's full state list and performs no reduction,
- `initial=InitialDistribution(...)` gives full control over masses, durations,
  and the declared initial-state set used for reduction.

Result:

`solve()` returns a `ModelResult[ProbabilityT]` dataclass with attribute-only
access. Editors infer `ProbabilityT` from the selected reducer or callback;
using the unparameterized `ModelResult` annotation remains supported:

```python
result.states         # tuple[str, ...] — always set
result.probability    # None when probability=None was passed
result.cashflows      # None when cashflows=None was passed
```

For example, the probability attribute is inferred without annotations at the
call site:

```python
default_result = model.solve("healthy", 10, 12)
default_result.probability  # jax.Array

point_result = model.solve(
    "healthy", 10, 12, probability=jact.probability.PointMass()
)
point_result.probability  # dict[str, jax.Array]

disabled_result = model.solve("healthy", 10, 12, probability=None)
disabled_result.probability  # None

def selected_density(state):
    return {"first": (state[0].density, [state[1].density])}

custom_result = model.solve(
    "healthy", 10, 12, probability=selected_density
)
custom_result.probability  # dict[str, tuple[jax.Array, list[jax.Array]]]
```

The cashflow payload is typed independently as a mapping whose values are
either arrays or grouped array mappings, and remains `None` when cashflows are
not requested.

`result.states` is the tuple of reachable states in reduced order. Disabled
outputs are `None` rather than missing attributes. `probability=None`
disables probability output entirely.

`ModelResult` is registered as a JAX PyTree, so `jax.jit(model.solve)` and
`jax.tree.map(...)` over the result both work. `states` is treated as static
aux data; `probability` and `cashflows` are children.

### Output shapes

Let `T_out = horizon * steps_per_unit / record_every`.

- probability output uses snapshot semantics and has a leading time axis of
  length `T_out + 1` because it includes the initial state at `t = 0`,
- streamed cashflow leaves have leading shape `(T_out, batch)`,
- terminal cashflow leaves have shape `(batch,)`,
- time is always the leading axis of streamed outputs.

Per view:

| View | `terminal=False` | `terminal=True` |
|---|---|---|
| `Raw(name)`, `Group`, `Total` | `(T_out, batch)` | `(batch,)` |
| `Raw()` | `{component_name: (T_out, batch)}` | `{component_name: (batch,)}` |
| `ByState` | `{state_name: (T_out, batch)}` | `{state_name: (batch,)}` |
| `ByKind` | `{kind_name: (T_out, batch)}` | `{kind_name: (batch,)}` |

### Solver state and update

The reduced solver state is one `StateCarry` per reachable state:

```python
class StateCarry(NamedTuple):
    density: jnp.ndarray
    point_mass: _PointMass | None
```

- `density` is the duration density on the solver grid, shape `(batch, D)`,
- `point_mass` is a per-individual Dirac `_PointMass(value, d_0)` or `None`.

Each solver step:

1. evaluates transition hazards with midpoint quadrature along the transported
   characteristic,
2. aggregates exits from the same source state into one competing-risks update,
3. shifts surviving density one duration slot to the right,
4. injects transferred mass into duration zero,
5. evolves point masses along `(t, d_0 + t)` with the same competing-risks
   logic and routes their outgoing mass into duration-zero density.

### Probability outputs

Built-in probability output reducers. Output shapes use `T` for the
recorded time axis (length `horizon * steps_per_unit / record_every + 1`),
`B` for batch, `S` for the number of reachable states (in `result.states`
order), and `D` for the duration grid:

| Reducer | Output |
|---|---|
| `StateProbability()` | `(T, B, S)` tensor — duration-marginal density plus point-mass `value` per state. |
| `DensityProbability()` | `(T, B, S)` tensor — duration-marginal density only; excludes point masses. |
| `Density()` | `(T, B, S, D)` tensor — continuous duration density per state; excludes point masses. |
| `PointMass()` | `{state_name: (T, B)}` — only states that carry a point mass appear. |
| `MarginalComponents()` | `{"density": (T, B, S), "point_mass": {state_name: (T, B)}}` |
| `Full()` | `{"density": (T, B, S, D), "point_mass": {state_name: (T, B)}}`; adds `"tail"` under compression. |
| `Tail()` | `{"mass": (T, B, S), "duration": (T, B, S)}`; both leaves are zero when compression is disabled. |

Under compression, `D = K` and `Density()` contains only retained regular
cells. `StateProbability()`, `DensityProbability()`, and the `"density"` leaf
of `MarginalComponents()` include tail mass in their duration marginals.
`Full()["tail"]` has the same payload as `Tail()`, in state order. Its duration
leaf stays at the supplied cutoff even when mass is zero. Without compression,
`Full()` retains its original two-key structure.

These types live under `jact.probability` and form the
`ProbabilityOutput` union. Built-in reducers do not expose point-mass
duration. If a downstream consumer needs `_PointMass.d_0`, supply a custom
probability callable and read it directly from the internal `StateCarry`
objects.

After marginalizing over duration, `StateProbability` combines continuous
and point-mass probability into total state occupancy.

For an absorbing state with no attached state-rate or event payments, the
solver can accumulate continuous probability directly when outputs only need
marginal probability or point masses. This works with a probability duration
limit because the continuous marginal includes both the regular grid and the
tail. The order of floating-point additions can differ from a solve that
records the duration distribution.

A state with no incoming transitions can only carry its initial point mass.
For these same outputs, the solver can skip its empty continuous grid while
still evaluating point-mass transitions and payments at their durations.

The solver can also accumulate the continuous marginal of a state whose exit
intensities and attached payment amounts all broadcast from a single value
along the duration axis. For example, a callable may return a scalar or
`(batch, 1)` array. The solver uses the usual grid inputs to determine this
from output shapes during JIT tracing. A duration event on the state requires
its grid, even when its payment amount broadcasts across duration.

Custom probability callables have signature
`(state: tuple[StateCarry, ...]) -> PyTree`. Their returned PyTree is
stacked by `jax.lax.scan` along a new leading time axis. `StateCarry` and
`_PointMass` are advanced/internal solver inspection symbols and live under
`jact.probability`; they are not part of the main top-level `jact` surface but
remain importable for advanced use. `StateCarry` appends an optional `tail`
field, defaulting to `None`; when present it exposes per-individual `mass` and
fixed `duration` arrays. Existing two-argument construction remains valid.

## Queries

`Model.query(*, occupancy=None, payments=None, measures=None,
checkpoint_every=None, **solve_arguments)`, and equivalently
`jact.query(model, ...)`, computes only the requested measures in one fused
solve on the JAX reference and returns a `QueryResult`. It takes the
keyword solve arguments of `solve` except `probability` and
`cashflow_views`, which queries replace. Covariates, `derived`, duration
limits, `record_every` and `devices` apply unchanged. The query types live
in `jact.queries`. Custom probability reducers are not queries; use
`solve` for them.

Queries are JAX functions like `solve`: `jax.jit`, `jax.vmap` and
`jax.grad` apply to `Model.query` and `jact.query`, and gradients equal
those of the equivalent legacy request. A `QueryResult` is a PyTree.

The [experimental pointwise solver](#experimental-pointwise-gpu-solver)
offers the same `query` with engine selection, preparation and input
schemas, and `explain_query`. [Compiled plans](#compiled-plans) take the
same requests. The experimental module re-exports the query types as the
same objects.

```python
from jact.queries import Exposure, Occupancy, Payments, TransitionCount

result = model.query(
    initial=initial, horizon=30, steps_per_unit=12, record_every=12,
    cashflows=cashflows,
    occupancy={
        "all": Occupancy(),
        "duration": Occupancy(weight="duration"),
        "settled": Occupancy(minimum_duration=0.5),
    },
    payments={
        "pv": Payments(weight=discount, terminal=True),
        "benefits": Payments(components=("income",), group_by="state"),
    },
    measures={
        "recoveries": TransitionCount(("disabled", "active"), terminal=True),
        "time_disabled": Exposure("disabled"),
    },
    age=ages,
)
mean_duration = result.ratio("duration", "all", zero=0.0)
mean_disabled_duration = mean_duration[..., result.states.index("disabled")]
result.occupancy["settled"]   # (snapshots, batch, states)
result.payments["pv"]         # (batch,)
result.measures["recoveries"] # (batch,)
```

| Query | Result |
| --- | --- |
| `Occupancy(minimum_duration=0.0, every=None, weight=None, part="state")` | Snapshots `(time, batch, state)` in reachable order, including initial points and tail mass; see occupancy parts below |
| `Payments(components=None, group_by=None, weight=None, terminal=False, every=None, cumulative=False, states=None, kinds=None, targets=None)` | One leaf or a mapping of static groups |
| `TransitionCount(edge, terminal=False, every=None, cumulative=False, weight=None)` | Expected transitions along `edge`, including same-step transfers; optionally weighted |
| `Exposure(state, terminal=False, every=None, cumulative=False, weight=None)` | Expected time spent in `state`; optionally weighted |

For each flow the default is an interval total. `cumulative=True` sums
the interval totals through each right endpoint with no extra row at zero.
It applies separately to each group. `terminal=True` sums over the horizon
and drops time. Terminal output excludes both `every` and `cumulative=True`.
Cumulative summation can differ from a terminal total by rounding.

`Exposure` and `TransitionCount` accept `weight="duration"`. This uses
the same duration as a state rate or transition lump paying `d` at each
contribution. Existing cohorts and exact points use midpoint duration,
surviving arrivals use half a step and chained exits use zero. Unweighted
and weighted measures may be requested together. The duration moment
requires an uncompressed probability grid and no `payment_duration_limit`.
An intensity limit still affects the dynamics.

A measure `weight` may also be a payment callable with the signature of a
declared payment, pointwise or array-aware. `Exposure(state, weight=fn)`
equals a declared `StateRate({state: fn})` and
`TransitionCount(edge, weight=fn)` equals a declared
`TransitionLump({edge: fn})`, at the same clocks and with the same
duration limits. They stay measures, so they never enter payment totals.
Requests with the same state or edge and the same callable share one
computation. Use this for an inline benefit without a cashflow
declaration.

Payment filters intersect. Each of `components`, `states`, `kinds` and
`targets` accepts a nonempty tuple of distinct names. State names refer
to reachable states. For a transition lump, `states` selects sources and
`targets` selects destinations. A target filter excludes all other payment
kinds. A valid selection with no matching attachments gives zero.

`group_by` accepts one dimension name or a nonempty tuple of distinct
dimensions. The groups follow these orders.

| Dimension | Coordinates |
| --- | --- |
| `"component"` | Selected components in declaration order |
| `"state"` | Reachable states in result order, with transitions attributed to their source |
| `"target"` | Reachable destinations in result order, for selections restricted to transition lumps |
| `"kind"` | `state_rate`, `transition_lump`, `scheduled_event`, `duration_event` |

A single dimension uses string keys. A tuple uses tuple keys in the given
axis order. The coordinate product varies the last axis fastest and
includes zeros for combinations with no contributions. Use the coordinate
metadata for ordering because JAX may sort mapping keys.

```python
payments = {
    "by_source": Payments(group_by=("state", "kind"), cumulative=True),
    "deaths": Payments(targets=("dead",), group_by=("state", "target")),
}
measures = {
    "duration_exposure": Exposure("disabled", weight="duration", every=12),
    "claims": TransitionCount(("active", "disabled"), terminal=True),
    "active": Exposure("active", terminal=True),
}
```

`QueryResult` has `states`, `occupancy`, `payments` and `measures` and is a
JAX PyTree with static state labels and recording coordinates.
`occupancy` is `None` without an
occupancy query, one array for a single `Occupancy` and a mapping for a
mapping of them. `payments` and `measures` are separate mappings, so a
payment total never includes a count or exposure. Payment and measure
names must be distinct.

`result.coordinates(name)` returns a static `QueryCoordinates` with
`emission` (snapshot, interval, cumulative or terminal), total `steps`, `steps_per_unit`
and `every` (steps per record, or `None` for terminal flows). Its
`boundaries` range includes zero and the final step. Snapshots have a
value at each boundary, intervals have a value between each consecutive
pair, cumulative flows cover the origin through each right endpoint,
and terminal flows have one value over the entire horizon. Occupancy
coordinates include `states` in reachable order. Grouped payments include
`group_by` and the ordered `groups`. Use the empty name for unnamed
occupancy. If a name refers to both occupancy and a flow, coordinate
lookup and composition reject it as ambiguous.

`result.array(name, group=None)` returns one leaf. Pass `group=` for a
grouped payment, for example `group=("disabled", "state_rate")`.
`result.dimensions(name)` returns its axis names in order, drawn from
`time`, `policy` and `state`. Portfolio sums omit `policy`.
Outside JIT, `result.rows(name)` iterates host dictionaries with group
labels, zero-based policy index, state, time and interval start where
applicable, and `value`. Times use model units.

The experimental `solver.explain_query(...)` takes the same arguments as
`query` and reports dispatch, output bytes and prepared values for that selection.
`Decision.outputs` lists each output as bound, in request order, as a
mapping with `name` and `kind` (`occupancy`, `payment` or `measure`).
Occupancy records give `part`, `minimum_duration`, `weight`, `every` in
steps and `shares_history_with`: the names reduced from the same
snapshot history (same minimum and weight). Flow records give
`emission`, `every`, `groups`, `weighted`, `shares_contributions_with`
(outputs reading a common bound component, whose per-step contributions
are computed once) and `duplicate_of` (the first output equal in everything
but name). In a query, equal payment or measure requests are bound once and
share that output's accumulator. The result repeats the shared arrays under
each requested name. Legacy views that are equal keep one accumulator each. `explain` reports the
same records for legacy requests; a custom reducer has part `custom`.

`result.combine(left, operation, right)` applies `"+"`, `"-"` or `"*"`
elementwise to two named outputs. `result.ratio(numerator, denominator,
*, zero)` divides them. Both methods accept pairs of occupancy snapshots
or pairs of flows from the same result. For grouped payments, supply
`group=` to select the same key on both operands. Shapes, recording
schedules and coordinates must match. Neither method broadcasts inputs.
For division supply a scalar `zero` to return wherever the denominator is
zero. Those entries have zero derivative with respect to the operands.
For example, given transition counts named `claims` and exposure named
`active` on the same schedule, use the following expressions.

```python
policy_incidence = result.ratio("claims", "active", zero=0.0)
portfolio_incidence = portfolio.sums.ratio("claims", "active", zero=0.0)
```

The second expression divides counts summed over all valid policies by
exposure summed over the same policies, including across streamed chunks.
It works with `policy_results=False`. Averaging the first expression gives
each policy equal weight and generally yields a different value.

On per-policy results, `ratio(..., reduction="sum")` sums the individual
ratios and `reduction="mean"` averages them, including the supplied zero
replacement. `reduction="ratio_of_sums"` sums the numerator and denominator
over policies first and applies the zero rule to the aggregate. These
reductions preserve any time and state axes. A result containing only
portfolio sums cannot recover individual ratios.

`Occupancy(weight="duration")` sums mass times duration in model time
units for each state after applying the inclusive minimum. Regular cells
use the same left nodes as `Full`, including the final cell that retains
overflow. Exact points use initial duration plus elapsed time, including
at time zero. A probability limit that omits regular cells is rejected
because compressed mass alone cannot recover this moment. Dividing by
unweighted occupancy with the same minimum gives conditional mean
duration. On `portfolio.sums` this is the mass-weighted portfolio mean.

`minimum_duration` is in time units, like duration limits and duration
events, and must be a multiple of `1 / steps_per_unit`. Only mass that has
stayed in its state at least that long counts; with probability
compression it must lie below the tail cutoff. `every` overrides
`record_every` for one schedule and must divide the step count. Streamed
payments and measures default to `record_every`; snapshots always include
time zero.

`checkpoint_every` sets the reverse-mode checkpoint interval in steps for
several occupancy schedules. It must be a multiple of their common base
interval and divide the step count. Larger intervals save fewer carries
and rematerialize the steps in between: on the measured disability
gradient an 18-step group used 86% less scratch and took 28% longer than
checkpointing every step. Results and forward times do not change.

### From `probability` and `cashflow_views` to queries

Each row returns the same values in the same layout as the legacy request.
Pass the same `cashflows` declaration to the query. Weights keep their own
clocks in both forms: rate and lump weights at the midpoint, event weights
at the left endpoint.

| Legacy `solve` argument | Query | Result |
| --- | --- | --- |
| `probability=StateProbability()` (default) | `occupancy=Occupancy()` | `result.occupancy` |
| `record_every=k` | `record_every=k`, or `Occupancy(every=k)` for one schedule | Snapshots every `k` steps from time zero |
| `probability=None` | Omit `occupancy` | `result.occupancy is None` |
| `Raw()` | `Payments(group_by="component")` | Mapping by component |
| `Raw("x")` | `Payments(components=("x",))` | One leaf |
| `Group(members)` | `Payments(components=tuple(members))` | One leaf |
| `Total()` | `Payments()` | One leaf |
| `ByState()` | `Payments(group_by="state")` | Mapping by reachable state |
| `ByKind()` | `Payments(group_by="kind")` | Mapping over all four kinds |
| `terminal=True`, `weight=w` on a view | `terminal=True`, `weight=w` | No time axis when terminal |
| `cashflow_views` omitted | `payments={"raw": Payments(group_by="component")}` | Same as the default view |
| `DensityProbability()` | `Occupancy(part="continuous")` | Continuous mass with tail, without exact points |
| `Density()` | `Occupancy(part="cells")` | Regular cells `(time, batch, state, duration)` |
| `PointMass()` | `Occupancy(part="point")` | Mapping by initial state |
| `Tail()` | `Occupancy(part="tail")` | Mapping of `mass` and `duration` |
| `MarginalComponents()` | `{"density": Occupancy(part="continuous"), "point_mass": Occupancy(part="point")}` | Same mapping |
| `Full()` | `{"density": Occupancy(part="cells"), "point_mass": Occupancy(part="point"), "tail": Occupancy(part="tail")}` | Same mapping; no `tail` without compression |
| `Raw` of a `StateRate` paying `fn` in `s` | `measures={...: Exposure(s, weight=fn)}`; omit `weight` for a unit rate | `result.measures`, never in payment totals |
| `Raw` of a `TransitionLump` paying `fn` on `edge` | `measures={...: TransitionCount(edge, weight=fn)}`; omit `weight` for a unit lump | `result.measures`, never in payment totals |

Queries add per-output schedules (`every`), cumulative flows, filters by
state, kind and target, joint groups, minimum durations, duration weights,
aligned arithmetic and policy reductions.

Custom probability callables have no query form; request them through
`solve`, which runs them on the JAX reference.

### Occupancy parts

`Occupancy(part=...)` selects one component of the numerical state instead
of whole occupancy (`"state"`). `"continuous"` is the duration density
summed over cells plus compressed tail mass, without exact points.
`"cells"` is the regular cells with a trailing duration axis at the left
nodes `k / steps_per_unit`. `"point"` maps each declared initial state to
its exact point mass. `"tail"` maps `mass` and `duration` to the compressed
tail, which is zero without a probability limit. A part takes no
`minimum_duration`, `weight` or `every`.

A single part returns the layout of the corresponding reducer in the table
above. In a mapping each name holds its part's result. A mapping whose
names and parts equal `MarginalComponents` or `Full` returns that reducer's
result exactly, so `Full` omits `tail` without compression. Parts in one
query must be distinct. `"state"` cannot be combined with parts, and at
most one of `"continuous"` and `"cells"` may be requested, because each
engine writes one of them per solve. Part outputs report `part` in
`result.coordinates(name)`. `dimensions` adds `duration` for cells, groups
points by state and groups the tail by quantity, as `rows` does.

## Numerical and JIT contract

Midpoint quadrature is second-order when hazards are smooth on the traversed
characteristic segment. For discontinuous hazards, keep jumps aligned with the
solver grid in `t` and `d` when possible; jumps strictly inside a traversed
cell can reduce convergence order.

Static at trace time:

- reduced transition-matrix sparsity pattern,
- probability reducer callable identity,
- presence or absence of point mass per reachable state,
- declared initial-state set,
- `step_size`, `record_every`, and all three duration limits,
- cashflow component names, kinds, and attachment points,
- named-core references and their callable definitions,
- payment, `when`, and weight callable identities,
- derived graph names, dependencies, and callable identities,
- cashflow view names, kinds, and `terminal` flags.

Traced at runtime:

- covariate arrays,
- parameters captured inside existing callables,
- per-individual initial-state index arrays,
- per-individual masses and durations,
- `PointMass.value` and `PointMass.d_0`.

Changing a structural item retraces. Changing only runtime values inside an
existing structure does not.

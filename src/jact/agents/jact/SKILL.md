---
name: jact
description: Use when helping users model transition probabilities, semi-Markov state systems, duration-dependent hazards, fitted intensity models, expected cashflows, or actuarial state occupancy with jact.
---

# jact Modeling Skill

Use this skill when helping users model transition probabilities, semi-Markov
state systems, duration-dependent hazards, fitted intensity models, or expected
cashflows with `jact`.

This is application guidance for using the installed package. Do not rely on
repository-only files such as `notes/` or `archive/`, and do not include
development commands, release steps, or contributor conventions in user-facing
answers.

## Modeling Workflow

When helping a user, first identify:

- states and allowed transitions,
- which transitions have known formulas versus fitted models,
- covariates, their JAX pytree structure, and leaf batch shapes,
- the initial condition and any starting durations,
- whether the user needs one solve or repeated fixed-shape batch processing,
- whether the desired output is state occupancy, duration diagnostics,
  component cashflows, grouped cashflows, or a terminal value.

1. Construct `jact.Model(states=..., transitions=...)` with a callable for each
   edge. Use `groups` for an intensity covering several specified edges.
2. Choose an initial state, per-individual initial states, or an
   `InitialDistribution`.
3. Call `model.solve(...)` with horizon, grid resolution, output reducers, and
   user covariates.

Use `model.state_space` for cashflow declarations and initial distribution
helpers. Use `StateSpace.build(...)` when comparing intensity assumptions on a
fixed topology or assigning all exits from a state with `exits`. Each build
requires one assignment per declared edge.

Before choosing an output form, classify the requested quantity by intent:

- Use probability reducers for snapshot state occupancy or duration diagnostics.
- Use cashflows for expected path integrals, event values, scheduled values, and
  accumulated terminal values.
- If the next step would be "sum over time" or "integrate over duration",
  check whether a cashflow component already expresses that integral.

Core pattern:

```python
import jax.numpy as jnp
import jact


def disability_onset(t, d, *, age):
    return jnp.full((age.shape[0], d.shape[-1]), 0.03)


def healthy_mortality(t, d, *, age):
    attained_age = jnp.broadcast_to(
        age[:, None] + t,
        (age.shape[0], d.shape[-1]),
    )
    return 0.002 * jnp.exp(0.08 * (attained_age - 50.0))


def disabled_mortality(t, d, *, age):
    return 2.0 * healthy_mortality(t, d, age=age)


model = jact.Model(
    states=["healthy", "disabled", "dead"],
    transitions={
        ("healthy", "disabled"): disability_onset,
        ("healthy", "dead"): healthy_mortality,
        ("disabled", "dead"): disabled_mortality,
    }
)

ages = jnp.array([40.0, 55.0, 70.0])
result = model.solve(
    initial="healthy",
    horizon=20,
    steps_per_unit=12,
    record_every=12,
    probability=jact.probability.StateProbability(),
    age=ages,
)

annual_state_probabilities = result.probability
reachable_states = result.states
```

## Application Contracts

- Single-transition intensity callables use `fn(t, d, **kwargs)` and return
  non-negative arrays broadcastable to `(batch, D)`. Useful shapes include
  scalar `()`, `(D,)`, `(1, D)`, `(batch, 1)`, and `(batch, D)`.
- Grouped intensity callables and exit callables keep a leading output axis
  shaped `(K, ...)`, where `K` is the number of covered transitions. Each
  selected output must be broadcastable to `(batch, D)`.
- `t` is scalar-like for the current solver time. `d` is the duration grid with
  the duration axis last; use `d.shape[-1]` for `D`.
- User covariates are passed as keyword arguments to `solve`, then forwarded to
  intensity and cashflow callables. A named input may be a JAX pytree, such as a
  dictionary, named tuple, or registered domain class. Its numeric leaves keep
  their structure. Every nonscalar solve-input leaf uses leading shape
  `(batch, ...)`, and all such leaves must agree on batch size. Scalar leaves
  with shape `()` are shared constants and do not define batch size.
- Batch size is inferred from initial masses/durations, per-individual initial
  states, `initial_duration`, and nonscalar solve-input leaves. Derived fields
  and callable outputs do not determine batch size; scalar-only inputs solve one
  individual.
- Recorded probability outputs and streamed cashflow outputs use time as the
  leading axis. Probability snapshots include `t=0`; streamed cashflows do not.
- `result.states` gives the reachable-state order used by probability tensors.
- Treat a built `Model` as immutable. Build a new model when topology or
  transition assignments change.

## JIT and Large Batches

`jact` is designed for efficient JAX JIT execution. Treat `model.solve(...)` as
crossing a compilation boundary: repeated production solves should keep the
compiled problem shape stable whenever possible.

For repeated solves, prefer reusing the same built `Model` and keeping these
inputs fixed:

- solver configuration: `horizon`, `steps_per_unit`, and `record_every`,
- output structure: probability reducer, cashflow declarations, and cashflow
  views,
- execution mode: selected devices,
- covariate tree structure, leaf array shapes, and initial-condition shapes,
  especially the leading batch dimension.

When the dataset is too large to solve in one call, process it in fixed-size
batches with the same leading batch dimension. Pad the final partial batch to
the regular batch size, call `solve`, then trim result arrays back to the real
row count. This avoids compiling a separate solve for the final smaller batch.

Do not suggest variable-size chunks for large workloads unless compile overhead
is irrelevant. If batch sizes must vary, explain that shape changes may trigger
additional JIT compilation.

## Shared Derived Fields

Use `derived={...}` to share expensive exogenous features across transition
intensities and cashflows. Fields may be declared on `Model(...)`,
`model.state_space.cashflows(...)`, or an individual `solve(...)`. A field
function's named parameters declare its dependencies on solve inputs, `t`, `d`,
or other fields. Use pure JAX operations in the field function.

For compiled performance, separate an expensive duration-only calculation from
any time-dependent calculation that consumes it. On fixed density grids, `jact`
resolves a field that depends on `d` but not `t` once per distinct grid before
the solver scan and reuses it across steps and consumers. A field that also
depends on `t` still runs per step, using its prepared duration-only inputs.
Point-mass duration changes with time, so the same duration field is evaluated
on each point context.

Inputs and derived fields may hold pytrees. A field still depends on a whole
named input or field; dependent fields and intensity or payment callables receive
the returned tree intact. For example, a `policy` named tuple with batched
`age` and `rate` leaves can feed a structured field:

```python
from typing import NamedTuple
import jax.numpy as jnp

class Policy(NamedTuple):
    age: jnp.ndarray
    rate: jnp.ndarray

derived = {
    "risk": lambda t, policy: {
        "hazard": policy.rate + 0.001 * (policy.age + t)
    }
}
# An intensity can read kw["risk"]["hazard"][:, None] + 0 * d.
```

Register custom domain classes as JAX pytrees. Keep their tree structure stable
across JIT calls. Homogeneous Python lists and tuples retain their existing
array-input behavior; use a named tuple or registered class when their
structure matters. A nonscalar shared parameter array is interpreted as a
batched solve-input leaf, so do not put one inside a solve-input tree. Derived
values involving `d` may contain duration-grid leaves such as `(1, D)`.

```python
import jax.numpy as jnp
import jact


def duration_basis(d, scale):
    return jnp.sin(d * scale[:, None])


def mortality(t, d, **kwargs):
    return 0.02 + 0.01 * kwargs["duration_basis"] + 0.001 * t


model = jact.Model(
    states=["active", "dead"],
    transitions={("active", "dead"): mortality},
    derived={"duration_basis": duration_basis},
)
cashflows = model.state_space.cashflows(
    {
        "premium": jact.cashflows.StateRate(
            {"active": lambda t, d, **kw: 1_000 * (1 + 0.1 * kw["duration_basis"])}
        )
    }
)
result = model.solve(
    initial="active", horizon=20, steps_per_unit=12,
    cashflows=cashflows,
    scale=jnp.array([0.8, 1.2]),
)
```

Pass batched inputs such as `scale` to `solve` so they remain dynamic JAX values
and establish the batch size. Consider this pattern when several callables use
the same costly feature; compare warmed, synchronized solves to confirm a
speedup for the actual workload.

## Initial Conditions

Use the simplest initial condition that represents the problem:

- `initial="healthy"` for a shared point-mass start in one state.
- `initial=model.state_space.initial_at("disabled", duration=durations)` for explicit
  starting duration in one state.
- `initial=model.state_space.initial_per_individual(...)` when each individual starts
  in a possibly different state.
- `initial=model.state_space.initial_distribution(...)` for mixed starting masses
  across multiple states.

Pass `initial_duration=...` only with shorthand starts: `initial="healthy"` or
a `(batch,)` integer array of initial-state indices. For helper-based starts,
pass duration through the helper's `duration=...` argument.

Example mixed initial distribution:

```python
initial = model.state_space.initial_distribution(
    {
        "healthy": {"mass": jnp.array([0.9, 0.7]), "duration": 0.0},
        "disabled": {"mass": jnp.array([0.1, 0.3]), "duration": jnp.array([2.0, 5.0])},
    }
)

result = model.solve(
    initial=initial,
    horizon=15,
    steps_per_unit=12,
    age=jnp.array([45.0, 60.0]),
)
```

## Queries

Prefer `model.query(...)` (or `jact.query(model, ...)`) when the user needs
specific quantities. It takes the `solve` arguments except `probability` and
`cashflow_views`, computes only what it names in one fused solve, and returns
a `jact.queries.QueryResult` with `occupancy`, `payments` and `measures`.

```python
from jact.queries import Exposure, Occupancy, Payments, TransitionCount

result = model.query(
    initial="healthy", horizon=30, steps_per_unit=12, record_every=12,
    cashflows=cashflows,
    occupancy={
        "all": Occupancy(),
        "waiting": Occupancy(minimum_duration=0.25),  # in time units
    },
    payments={"pv": Payments(weight=lambda t, **kw: jnp.exp(-0.03 * t), terminal=True)},
    measures={
        "claims": TransitionCount(("healthy", "disabled"), terminal=True),
        "exposure": Exposure("healthy", terminal=True),
    },
    age=ages,
)
incidence = result.ratio("claims", "exposure", zero=0.0)
```

- `Occupancy()` equals `StateProbability()`. `minimum_duration` keeps
  only mass that has stayed in its state at least that long; it must lie
  on the duration grid. `weight="duration"` gives the duration moment.
- `Occupancy(part=...)` replaces the diagnostic reducers: `"continuous"`
  (`DensityProbability`), `"cells"` (`Density`), `"point"` (`PointMass`)
  and `"tail"` (`Tail`).
- `Payments(components=..., group_by=..., weight=..., terminal=...)`
  replaces `Raw`, `Group`, `Total`, `ByState` and `ByKind` views.
- `Exposure(state)` and `TransitionCount(edge)` are expected time and
  expected transitions. They never enter payment totals. Pass a payment
  callable as `weight` for an inline benefit without declaring a component.
- `every` sets a schedule in solver steps for one output; snapshots
  include time zero. Use `result.ratio(..., zero=...)` for ratios with an
  explicit zero-denominator value.
- Legacy `probability` and `cashflow_views` remain supported. Custom
  probability callables still need `solve`.

## Probability Output Guidance

Choose the smallest reducer that answers the user's question:

- Use `jact.probability.StateProbability()` for compact actuarial state
  occupancy. This is usually the right default.
- Use `jact.probability.DensityProbability()` when continuous duration density
  should be marginalized over duration but point masses should be excluded.
- Use `jact.probability.Density()`, `jact.probability.PointMass()`, or
  `jact.probability.Full()` only when the user needs duration-level diagnostics
  or point-mass inspection.
- Use `probability=None` for cashflow-only valuation.

Do not emit full duration density just to manually integrate it. If the user's
quantity is an expected accumulated value, first try to express it as a
cashflow with a terminal view.

Do not use string probability modes such as `"state"` or `"full"`. Pass reducer
instances from `jact.probability` or a custom callable.

## Fitted Intensity Models

When feature construction and model application are separate, wrap fitted models
with `jact.wrappers` instead of mixing feature logic into the transition map.
The wrappers validate broadcast compatibility, clamp hazards to non-negative
values, and normalize grouped output axes.

```python
import jax.numpy as jnp
import jact


def features(t, d, *, age, smoker):
    attained_age = jnp.broadcast_to(age[:, None] + t, (age.shape[0], d.shape[-1]))
    duration = jnp.broadcast_to(d, attained_age.shape)
    smoker_x = jnp.broadcast_to(smoker[:, None], attained_age.shape)
    return jnp.stack([attained_age, duration, smoker_x], axis=-1)


def apply(params, x):
    linear = params["intercept"] + jnp.sum(x * params["coef"], axis=-1)
    return jnp.exp(linear)


# Example fitted parameter container. Use the equivalent structure for the
# fitted model being wrapped.
fitted_params = {
    "intercept": -7.0,
    "coef": jnp.array([0.08, 0.02, 0.4]),
}

mortality = jact.wrappers.bind_intensity(apply, fitted_params, features)

model = jact.Model(
    states=["healthy", "disabled", "dead"],
    transitions={
        ("healthy", "disabled"): disability_onset,
        ("healthy", "dead"): mortality,
        ("disabled", "dead"): disabled_mortality,
    }
)
```

For one fitted model that emits several hazards at once, use
`jact.wrappers.bind_grouped_intensity(..., output_count=K)` with
`groups={wrapped_fn: [(source, target), ...]}` or
`jact.wrappers.bind_exit_intensity(..., output_count=K)` with
`exits={"state": wrapped_fn}`.

Complete exit-wrapper pattern:

```python
def exit_features(t, d, *, age):
    attained_age = jnp.broadcast_to(age[:, None] + t, (age.shape[0], d.shape[-1]))
    duration = jnp.broadcast_to(d, attained_age.shape)
    return jnp.stack([attained_age, duration], axis=-1)


def exit_apply(params, x):
    # Returns hazards for healthy->disabled and healthy->dead on the last axis.
    linear = params["intercept"] + x @ params["coef"]
    return jnp.exp(linear)


fitted_exit_params = {
    "intercept": jnp.array([-4.0, -7.0]),
    "coef": jnp.array(
        [
            [0.04, 0.08],
            [0.01, 0.02],
        ]
    ),
}

healthy_exits = jact.wrappers.bind_exit_intensity(
    exit_apply,
    fitted_exit_params,
    exit_features,
    output_count=2,
)

state_space = jact.StateSpace(
    states=["healthy", "disabled", "dead"],
    transitions=[("healthy", "disabled"), ("healthy", "dead"), ("disabled", "dead")],
)
model = state_space.build(
    exits={"healthy": healthy_exits},
    transitions={("disabled", "dead"): disabled_mortality},
)
```

The order of a multi-output exit callable follows `state_space.exits(source)`,
which is ordered by target-state order. For `groups={fn: [...]}`, output axis 0
follows the transition-list order supplied for that grouped callable.

## Debugging Shape Errors

Most modeling mistakes are shape mistakes. Check these before changing the
state-space topology:

- Single-transition intensity outputs must be broadcastable to `(batch, D)`.
  Scalars, `(D,)`, `(1, D)`, `(batch, 1)`, and `(batch, D)` are natural choices.
- Do not return `(batch,)` for a grid intensity unless it is genuinely
  broadcastable to the current `(batch, D)` shape. Use `(batch, 1)` for one
  per-individual value shared across all duration-grid cells.
- Use `jnp.broadcast_to(d, (batch, d.shape[-1]))` when an intensity depends on
  duration and downstream feature code needs the explicit batch axis.
- For grouped, exit, or fitted multi-output models, normalize to
  a leading output axis of length `K`. If the fitted model emits
  `(batch, D, K)`, use `jact.wrappers.bind_grouped_intensity(..., output_axis=-1)`.
- All nonscalar leaves of covariates passed to `solve` must agree on the leading
  batch dimension. Scalar leaves are shared constants; a mismatch error names
  the input and leaf path.

## Cashflow Guidance

Declare cashflow components with `model.state_space`, then select solve-time
views:

- `jact.cashflows.Raw()` returns component-level streams for inspection.
- `jact.cashflows.Group([...])` aggregates selected components.
- `jact.cashflows.Total(...)` aggregates all components and is the usual choice
  for present value-style outputs.
- Set `terminal=True` on a view when the user wants one accumulated value per
  individual instead of a time stream.
- Use `weight=` for discounting, accumulation, or other time-dependent weights.

Cashflows can also act as integrators for non-monetary quantities:

- `StateRate({"state": payment_fn})` integrates occupancy in a state over time.
- A constant payment of `1.0` gives expected time spent in that state.
- A payment equal to `d` gives expected accumulated duration while in that
  state.
- A payment such as `jnp.where(d > threshold, 1.0, 0.0)` gives expected time in
  the state with duration above `threshold`.
- `terminal=True` returns the accumulated integral per individual;
  `terminal=False` returns streamed interval contributions.
- Use `probability=None` when only the integral is needed.

```python
import jax.numpy as jnp
import jact


def annual_premium(t, d, *, age):
    return jnp.full((age.shape[0], d.shape[-1]), -1_200.0)


def death_benefit(t, d, *, age):
    return jnp.full((age.shape[0], d.shape[-1]), 100_000.0)


cashflows = model.state_space.cashflows(
    {
        "premium": jact.cashflows.StateRate({"healthy": annual_premium}),
        "death_benefit": jact.cashflows.TransitionLump(
            {
                ("healthy", "dead"): death_benefit,
                ("disabled", "dead"): death_benefit,
            }
        ),
    }
)

result = model.solve(
    initial="healthy",
    horizon=30,
    steps_per_unit=12,
    record_every=12,
    probability=None,
    cashflows=cashflows,
    cashflow_views={
        "raw": jact.cashflows.Raw(),
        "benefits": jact.cashflows.Group(["death_benefit"]),
        "pv": jact.cashflows.Total(
            weight=lambda t, **kwargs: jnp.exp(-0.03 * t),
            terminal=True,
        ),
    },
    age=ages,
)

component_streams = result.cashflows["raw"]
benefit_stream = result.cashflows["benefits"]
present_value = result.cashflows["pv"]
```

Example: expected future time spent disabled with duration greater than one.
This uses the cashflow machinery as the integrator instead of emitting full
duration density and manually summing it.

```python
def disabled_after_one_year(t, d, *, age):
    return jnp.broadcast_to(
        jnp.where(d > 1.0, 1.0, 0.0),
        (age.shape[0], d.shape[-1]),
    )


cashflows = model.state_space.cashflows(
    {
        "disabled_duration_gt_1": jact.cashflows.StateRate(
            {"disabled": disabled_after_one_year}
        ),
    }
)

result = model.solve(
    initial=initial,
    horizon=10,
    steps_per_unit=12,
    probability=None,
    cashflows=cashflows,
    cashflow_views={
        "expected_time": jact.cashflows.Raw(
            "disabled_duration_gt_1",
            terminal=True,
        ),
    },
    age=ages,
)

expected_time = result.cashflows["expected_time"]
```

## Shared Payment Cores

When several payments have the form `weight(t, inputs) * core(t, d, inputs)`,
register the core once with `model.state_space.cashflows(..., cores={...})` and use
`jact.cashflows.Scaled("core_name", weight=...)` in each payment mapping.
Derived fields share exogenous feature evaluations; named cores also share the
complete integrated payment contribution, including point masses and transfer
corrections. Both features can be used together.

For example, disability income and pension contributions can share eligibility
after six months while paying different fractions of annual salary:

```python
import jax.numpy as jnp
import jact
from jact import cashflows as cf

model = jact.Model(
    states=["disabled", "dead"],
    transitions={("disabled", "dead"): lambda t, d, **kw: 0.02},
)


def eligible(t, d, **kwargs):
    return jnp.where(d >= 0.5, 1.0, 0.0)


cashflows = model.state_space.cashflows(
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
result = model.solve(
    initial="disabled", horizon=10, steps_per_unit=12,
    probability=None, cashflows=cashflows,
    cashflow_views={"benefits": cf.Raw(terminal=True)},
    salary=jnp.array([40_000.0, 60_000.0]),
)
income = result.cashflows["benefits"]["income"]
pension = result.cashflows["benefits"]["pension"]
```

- Core definitions use the ordinary payment contract `(t, d, **kwargs)`.
  Names are local to the declaration, which copies and freezes the registry.
  Independently factory-created payment declarations can reference the same
  name; each name has one authoritative definition. Unknown names are errors.
- `Scaled` is a declaration, not a callable; its first argument is a name.
  Use `Scaled("eligible")` for unity weighting. Distinct names and ordinary
  payment callables do not implicitly share, even when their functions match.
- Weights accept a scalar, rank-zero array, `None` for unity, or a callable
  `(t, **kwargs)` returning a scalar or `(batch,)`-broadcastable value. Pass
  per-person arrays through solve inputs and return them from a weight callable,
  without adding a duration axis. Weights may use time and duration-independent
  derived fields, but cannot read `d` or fields depending directly or indirectly
  on it. Keep duration dependence in the core.
- Sharing requires the same core name and compatible attachment context within
  one component kind: the same state for `StateRate`, the same transition for
  `TransitionLump`, the same state and `when` callable object for `ScheduledEvent`,
  or the same state and scalar target value/target callable object for
  `DurationEvent`. Different states or transitions have different integration
  measures and require separate contributions.
- Component weights are applied at every inner step before accumulation and
  view weights. Rates and transition lumps use the midpoint; both event kinds
  use the left endpoint under existing event rounding rules. Do not move a
  time-varying weight outside an accumulated output interval.
- Consumers remain named components for `Raw`, `Group`, `Total`, `ByState`, and
  `ByKind`. A registry core is not an extra output component or an extra payment
  in totals. View weights can still apply discounting to the scaled payments.

## Experimental GPU execution

Use `jact.experimental.pointwise_solver(model, engine="pallas")` only when
each callback depends on its own policy and duration cell. Reductions over a
policy's feature axes are allowed. A broadcast of `d.mean()` needs the full
grid and belongs on `model.solve`. Call `solver.explain(**inputs)` with the
same arguments as `solver.solve` to check the selected engine and output
size. The forward solver accepts built-in probability outputs, duration
limits and streamed or terminal cashflows. Small fitted callbacks can use
`jax.nn.softplus` and per-policy matrix products with
`jnp.matmul(x, w, precision="highest")`. Check the scalar tracing budget
and the supported operations in the API spec. Use matching
float32 solver and grid dtypes or enable x64 and supply float64 inputs.
Forward jit and vmap are supported. Use ordinary JAX for custom reducers
and gradients. Single-GPU execution
is verified. Multi-GPU sharding still needs hardware validation.

## Avoid

- Do not import domain types such as `StateRate`, `Raw`, or `StateProbability`
  from the top-level `jact` namespace. Use `jact.cashflows`,
  `jact.probability`, `jact.queries`, `jact.typing`, and `jact.wrappers`.
- Do not compute full duration density just to integrate it manually when a
  cashflow component and terminal view can express the same integral.
- Do not mutate model topology or transition assignments after construction.
  Create a new `StateSpace` or `Model`.
- Do not build performance-sensitive examples that loop over variable-size
  chunks. Use fixed-size batches, pad the final batch, and trim outputs.
- Do not treat `notes/`, `archive/`, benchmark scripts, or development docs as
  public API.
- Do not answer modeling questions with repository development instructions.
  Point users to the public API spec when they need details beyond this skill:
  `https://github.com/stojl/jact/blob/main/docs/api_spec.md`.

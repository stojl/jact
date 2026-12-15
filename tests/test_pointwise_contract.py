"""Scalar pointwise contract, input binding and equivalence with array-aware models."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

import jact
from jact import cashflows as cf
from jact.experimental import InputSchema, Shared, pointwise, pointwise_solver

B = 6
KNOTS = jnp.linspace(20.0, 100.0, 9)
TABLE = 0.001 * jnp.exp(0.08 * (KNOTS - 20.0))


def _close(a: Any, b: Any, rtol: float = 2e-5, atol: float = 1e-6) -> None:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(la, lb, strict=True):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


def _space() -> jact.StateSpace:
    return jact.StateSpace(
        states=("active", "disabled", "dead"),
        transitions=(
            ("active", "disabled"),
            ("active", "dead"),
            ("disabled", "active"),
            ("disabled", "dead"),
        ),
    )


# Two formulations of the same recurrent disability model. The pointwise
# version never mentions a policy or duration axis.


PARAMS = jnp.array([0.001, 0.08])


def pointwise_model(space: jact.StateSpace, lookup: bool = True) -> jact.Model:
    @pointwise
    def onset(t, d, *, attained, risk):
        return 0.02 * jnp.exp(0.03 * (attained - 40.0) + 0.2 * jnp.sum(risk))

    @pointwise
    def recovery(t, d, *, attained, risk):
        return 0.8 * jnp.exp(-0.9 * d) / (1.0 + 0.01 * attained) * jnp.exp(risk[0])

    @pointwise
    def deaths(t, d, *, attained, rates):
        if lookup:
            base = jnp.interp(attained, KNOTS, rates)
        else:
            base = rates[0] * jnp.exp(rates[1] * (attained - 20.0))
        return jnp.stack([base, base * (1.2 + 0.1 * jnp.exp(-d))])

    return space.build(
        transitions={
            ("active", "disabled"): onset,
            ("disabled", "active"): recovery,
        },
        groups={deaths: [("active", "dead"), ("disabled", "dead")]},
        derived=pointwise({"attained": lambda t, age: age + t}),
    )


def legacy_model(space: jact.StateSpace, lookup: bool = True) -> jact.Model:
    def onset(t, d, *, attained, risk, **kw):
        score = 0.03 * (attained - 40.0) + 0.2 * jnp.sum(risk, axis=-1)
        return 0.02 * jnp.exp(score)[:, None]

    def recovery(t, d, *, attained, risk, **kw):
        return (
            0.8
            * jnp.exp(-0.9 * d)
            / (1.0 + 0.01 * attained[:, None])
            * jnp.exp(risk[:, :1])
        )

    def deaths(t, d, *, attained, **kw):
        if lookup:
            base = jnp.interp(attained, KNOTS, TABLE)[:, None]
        else:
            base = (PARAMS[0] * jnp.exp(PARAMS[1] * (attained - 20.0)))[:, None]
        return jnp.stack([base * jnp.ones_like(d), base * (1.2 + 0.1 * jnp.exp(-d))])

    return space.build(
        transitions={
            ("active", "disabled"): onset,
            ("disabled", "active"): recovery,
        },
        groups={deaths: [("active", "dead"), ("disabled", "dead")]},
        derived={"attained": lambda t, age: age + t},
    )


def pointwise_cashflows(space: jact.StateSpace) -> cf.CashflowDeclaration:
    return space.cashflows(
        {
            "income": cf.StateRate(
                {
                    "disabled": pointwise(
                        lambda t, d, *, salary: 0.6 * salary * (d >= 0.25)
                    )
                }
            ),
            "death": cf.TransitionLump(
                {("active", "dead"): pointwise(lambda t, d, *, salary: 2.0 * salary)}
            ),
            "bonus": cf.ScheduledEvent(
                when=pointwise(lambda *, age: 0.05 * (age - 30.0)),
                payments={"active": pointwise(lambda t, d, *, salary: 0.1 * salary)},
            ),
            "recovery_bonus": cf.DurationEvent(
                at_durations={"disabled": pointwise(lambda *, age: 0.5 + 0.0 * age)},
                payments={"disabled": pointwise(lambda t, d, *, salary: 0.05 * salary)},
            ),
            "pension": cf.StateRate(
                {
                    "disabled": cf.Scaled(
                        "eligible", weight=pointwise(lambda t, *, salary: 0.1 * salary)
                    )
                }
            ),
        },
        cores={"eligible": pointwise(lambda t, d: jnp.where(d >= 0.5, 1.0, 0.0))},
    )


def legacy_cashflows(space: jact.StateSpace) -> cf.CashflowDeclaration:
    return space.cashflows(
        {
            "income": cf.StateRate(
                {
                    "disabled": lambda t, d, *, salary, **kw: (
                        0.6 * salary[:, None] * (d >= 0.25)
                    )
                }
            ),
            "death": cf.TransitionLump(
                {
                    ("active", "dead"): lambda t, d, *, salary, **kw: (
                        2.0 * salary[:, None]
                    )
                }
            ),
            "bonus": cf.ScheduledEvent(
                when=lambda *, age, **kw: 0.05 * (age - 30.0),
                payments={
                    "active": lambda t, d, *, salary, **kw: 0.1 * salary[:, None]
                },
            ),
            "recovery_bonus": cf.DurationEvent(
                at_durations={"disabled": lambda *, age, **kw: 0.5 + 0.0 * age},
                payments={
                    "disabled": lambda t, d, *, salary, **kw: 0.05 * salary[:, None]
                },
            ),
            "pension": cf.StateRate(
                {
                    "disabled": cf.Scaled(
                        "eligible", weight=lambda t, *, salary, **kw: 0.1 * salary
                    )
                }
            ),
        },
        cores={"eligible": lambda t, d, **kw: jnp.where(d >= 0.5, 1.0, 0.0)},
    )


def _inputs(dtype=jnp.float32) -> dict[str, Any]:
    return dict(
        age=jnp.linspace(30.0, 60.0, B, dtype=dtype),
        salary=jnp.linspace(1.0, 2.0, B, dtype=dtype),
        risk=jnp.stack(
            [
                jnp.linspace(-0.2, 0.2, B, dtype=dtype),
                jnp.linspace(0.1, -0.1, B, dtype=dtype),
            ],
            axis=1,
        ),
    )


def _initial(space: jact.StateSpace, dtype=jnp.float32):
    return space.initial_distribution(
        {
            "active": {"mass": 0.85, "duration": 0.0},
            "disabled": {
                "mass": 0.15,
                "duration": jnp.linspace(0.0, 1.7, B, dtype=dtype),
            },
        }
    )


def _views(pointwise_weights: bool):
    discount = (
        pointwise(lambda t: jnp.exp(-0.03 * t))
        if pointwise_weights
        else (lambda t, **kw: jnp.exp(-0.03 * t))
    )
    return {
        "raw": cf.Raw(),
        "pv": cf.Total(weight=discount, terminal=True),
        "by_state": cf.ByState(weight=discount),
    }


def _solve(kind: str, dtype=jnp.float32, **options):
    space = _space()
    pw = kind == "pointwise"
    model = pointwise_model(space) if pw else legacy_model(space)
    flows = pointwise_cashflows(space) if pw else legacy_cashflows(space)
    inputs = _inputs(dtype)
    if pw:
        inputs["rates"] = Shared(TABLE.astype(dtype))
    return model.solve(
        initial=_initial(space, dtype),
        horizon=3,
        steps_per_unit=12,
        cashflows=flows,
        cashflow_views=_views(pw),
        record_every=6,
        **inputs,
        **options,
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"probability": jact.probability.Full()},
        {
            "intensity_duration_limit": 1.0,
            "payment_duration_limit": 0.75,
            "probability_duration_limit": 1.5,
        },
    ],
    ids=["default", "full", "limits"],
)
def test_pointwise_matches_array_aware(options):
    _close(_solve("pointwise", **options), _solve("legacy", **options))


def test_pointwise_matches_array_aware_in_float64():
    with enable_x64():
        _close(
            _solve("pointwise", jnp.float64),
            _solve("legacy", jnp.float64),
            rtol=1e-12,
            atol=1e-12,
        )


def test_gradients_match_array_aware():
    space = _space()

    def total(kind, age, salary, table):
        pw = kind == "pointwise"
        model = pointwise_model(space) if pw else legacy_model(space)
        flows = pointwise_cashflows(space) if pw else legacy_cashflows(space)
        extra: dict[str, Any] = {"rates": Shared(table)} if pw else {}
        result = model.solve(
            initial=_initial(space),
            horizon=2,
            steps_per_unit=12,
            cashflows=flows,
            cashflow_views={"pv": cf.Total(terminal=True)},
            age=age,
            salary=salary,
            risk=_inputs()["risk"],
            **extra,
        )
        return result.cashflows["pv"].sum() + result.probability[..., 2].sum()

    inputs = _inputs()
    args = (inputs["age"], inputs["salary"], TABLE)
    gp = jax.grad(lambda *a: total("pointwise", *a), argnums=(0, 1, 2))(*args)
    gl = jax.grad(lambda *a: total("legacy", *a), argnums=(0, 1))(*args)
    _close(gp[:2], gl, rtol=1e-4, atol=1e-5)
    # The legacy model captures its table; finite differences check the
    # pointwise table gradient.
    eps = 1e-3
    bump = jnp.zeros_like(TABLE).at[4].set(eps)
    fd = (
        total("pointwise", args[0], args[1], TABLE + bump)
        - total("pointwise", args[0], args[1], TABLE - bump)
    ) / (2 * eps)
    np.testing.assert_allclose(gp[2][4], fd, rtol=2e-2)


def test_scalar_contract_shapes():
    seen: dict[str, Any] = {}

    @pointwise
    def rate(t, d, *, age, risk, table, field):
        seen.update(
            t=jnp.shape(t),
            d=jnp.shape(d),
            age=jnp.shape(age),
            risk=jnp.shape(risk),
            table=jnp.shape(table),
            field=jax.tree.map(jnp.shape, field),
        )
        return 0.01 + 0.0 * (t + d + age + risk.sum() + table.sum() + field["a"])

    model = jact.Model(
        states=("alive", "dead"),
        transitions={("alive", "dead"): rate},
        derived={
            "field": pointwise(
                lambda t, d, age: {"a": age + t + d, "b": jnp.stack([age, d])}
            )
        },
    )
    model.solve(
        initial="alive",
        initial_duration=jnp.zeros(B),
        horizon=1,
        steps_per_unit=4,
        **_inputs(),
        table=Shared(jnp.ones((3, 2))),
    )
    assert seen == dict(
        t=(),
        d=(),
        age=(),
        risk=(2,),
        table=(3, 2),
        field={"a": (), "b": (2,)},
    )


def test_cell_analysis_is_traced_once_per_signature():
    # Each call site evaluates the function once. The dependency trace runs
    # only for a cell signature the function has not seen before.
    calls = []

    @pointwise
    def rate(t, d, *, age):
        calls.append(None)
        return 0.01 + 0.001 * age + 0.0 * d

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    inputs: dict[str, Any] = dict(
        initial="a", initial_duration=jnp.zeros(B), horizon=1, steps_per_unit=4
    )

    def solve(age):
        calls.clear()
        result = model.solve(**inputs, age=age)
        return result, len(calls)

    age = _inputs()["age"]
    first, traced = solve(age)
    again, evaluated = solve(age + 1.0)
    assert evaluated < traced
    _close(again.probability, model.solve(**inputs, age=age + 1.0).probability)
    assert not np.allclose(first.probability, again.probability)
    # A different cell signature is analysed afresh.
    _, retraced = solve(age.astype(jnp.int32))
    assert retraced > evaluated


def test_duration_independent_rates_stay_narrow():
    # A rate that ignores duration must not be broadcast over the grid, so
    # the solver keeps marginal storage exactly as for a scalar callback.
    pw = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): pointwise(lambda t, d, *, age: 0.01 * age)},
    )
    legacy = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): lambda t, d, *, age, **kw: 0.01 * age[:, None]},
    )
    inputs: dict[str, Any] = dict(
        initial="a", horizon=2, steps_per_unit=12, age=_inputs()["age"]
    )
    decision_pw = pointwise_solver(pw, engine="jax").explain(**inputs)
    decision_legacy = pointwise_solver(legacy, engine="jax").explain(**inputs)
    assert decision_pw.storage == decision_legacy.storage
    _close(pw.solve(**inputs), legacy.solve(**inputs))


def test_exits_and_scalar_rates():
    space = jact.StateSpace(
        states=("a", "b", "c"), transitions=(("a", "b"), ("a", "c"))
    )
    model = space.build(
        exits={"a": pointwise(lambda t, d, *, age: jnp.array([0.01 * age, 0.02]))}
    )
    legacy = space.build(
        exits={
            "a": lambda t, d, *, age, **kw: jnp.stack(
                [0.01 * age[:, None], jnp.full((B, 1), 0.02)]
            )
        }
    )
    inputs: dict[str, Any] = dict(
        initial="a", horizon=2, steps_per_unit=12, age=_inputs()["age"]
    )
    _close(model.solve(**inputs), legacy.solve(**inputs))


def test_array_aware_callables_read_pointwise_fields():
    pw_field = pointwise({"attained": lambda t, age: age + t, "dd": lambda d: 2.0 * d})
    model = jact.Model(
        states=("a", "b"),
        transitions={
            ("a", "b"): lambda t, d, *, attained, dd, **kw: (
                1e-3 * attained[:, None] + 0.0 * dd
            )
        },
        derived=pw_field,
    )
    legacy = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): lambda t, d, *, age, **kw: 1e-3 * (age + t)[:, None]},
    )
    inputs: dict[str, Any] = dict(
        initial="a", horizon=2, steps_per_unit=12, age=_inputs()["age"]
    )
    _close(model.solve(**inputs), legacy.solve(**inputs))


def test_pointwise_rejects_array_aware_fields():
    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): pointwise(lambda t, d, *, attained: 1e-3 * attained)},
        derived={"attained": lambda t, age: age + t},
    )
    with pytest.raises(TypeError, match="array-aware derived field 'attained'"):
        model.solve(initial="a", horizon=1, steps_per_unit=4, age=_inputs()["age"])


def test_weights_must_not_depend_on_duration_axes():
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **k: 0.1}
    )
    flows = model.state_space.cashflows(
        {"r": cf.StateRate({"a": lambda t, d, **k: 1.0})}
    )
    with pytest.raises(ValueError, match="unavailable field 'dd'"):
        model.solve(
            initial="a",
            horizon=1,
            steps_per_unit=4,
            cashflows=flows,
            cashflow_views={"pv": cf.Total(weight=pointwise(lambda t, dd: dd))},
            derived=pointwise({"dd": lambda d: d}),
        )


def test_shared_inputs_do_not_set_the_batch():
    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): pointwise(lambda t, d, *, rates: rates[1])},
    )
    result = model.solve(
        initial="a",
        horizon=1,
        steps_per_unit=4,
        rates=Shared(jnp.array([0.1, 0.2, 0.3])),
    )
    assert result.probability.shape == (5, 1, 2)
    np.testing.assert_allclose(result.probability[-1, 0, 0], np.exp(-0.2), rtol=1e-5)


def test_shared_table_updates_reuse_the_compiled_solve():
    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): pointwise(lambda t, d, *, rates: rates[0] + 0.0 * d)},
    )
    traces = []

    @jax.jit
    def run(table):
        traces.append(1)
        return model.solve(
            initial="a", horizon=1, steps_per_unit=4, rates=Shared(table)
        ).probability[-1, :, 0]

    a = run(jnp.array([0.1, 0.0]))
    b = run(jnp.array([0.3, 0.0]))
    assert len(traces) == 1
    np.testing.assert_allclose([a[0], b[0]], np.exp([-0.1, -0.3]), rtol=1e-5)


def test_vmap_over_scenarios():
    model = pointwise_model(_space())
    inputs = _inputs()

    def pv(scale):
        return model.solve(
            initial=_initial(_space()),
            horizon=1,
            steps_per_unit=6,
            rates=Shared(TABLE * scale),
            **inputs,
        ).probability[-1, :, 2]

    scales = jnp.array([1.0, 2.0])
    _close(jax.vmap(pv)(scales), jnp.stack([pv(s) for s in scales]))


def test_pointwise_marker():
    def rate(t, d, *, age):
        return age

    marked = pointwise(rate)
    assert pointwise(marked).fn is rate
    assert marked(0.0, 0.0, age=3.0) == 3.0
    assert getattr(marked, "__name__") == "rate"
    with pytest.raises(TypeError):
        pointwise(3)  # type: ignore[arg-type]


def test_input_schema_round_trip():
    inputs = _inputs()
    schema = InputSchema.of(
        initial_states=("active", "disabled"), **inputs, rates=Shared(TABLE)
    )
    assert schema.shared == {"rates"}
    assert schema.spec("risk").leaves[0].shape == (2,)
    assert schema.spec("rates").leaves[0].shape == (9,)
    abstract = schema.abstract(10)
    assert abstract["age"].shape == (10,)
    assert isinstance(abstract["rates"], Shared)
    assert abstract["rates"].value.shape == (9,)

    bound, batch = schema.bind({**inputs, "rates": TABLE})
    assert batch == B and isinstance(bound["rates"], Shared)
    with pytest.raises(ValueError, match="missing"):
        schema.bind(inputs)
    with pytest.raises(ValueError, match="expected"):
        schema.bind({**inputs, "age": inputs["age"][:, None], "rates": TABLE})
    with pytest.raises(ValueError, match="policy input"):
        schema.bind({**inputs, "age": Shared(inputs["age"]), "rates": TABLE})
    with pytest.raises(ValueError, match="Reserved"):
        InputSchema.of(initial_duration=jnp.zeros(3))


def test_schema_on_the_solver_binds_and_checks():
    space = _space()
    model = pointwise_model(space)
    schema = InputSchema.of(
        initial_states=("active", "disabled"), **_inputs(), rates=Shared(TABLE)
    )
    solver = pointwise_solver(model, engine="jax", schema=schema)
    common = dict(initial=_initial(space), horizon=2, steps_per_unit=12)
    result = solver.solve(**common, **_inputs(), rates=TABLE)
    _close(result, model.solve(**common, **_inputs(), rates=Shared(TABLE)))
    with pytest.raises(ValueError, match="Initial states"):
        solver.solve(
            initial="active", horizon=2, steps_per_unit=12, **_inputs(), rates=TABLE
        )


@pytest.mark.native_pallas
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires CUDA")
@pytest.mark.parametrize("probability", ["state", "full", "limits"])
def test_pointwise_pallas_matches_array_aware_jax(probability):
    # Run with and without JAX_ENABLE_X64=1 to cover both precisions.
    x64 = jax.config.read("jax_enable_x64")
    dtype = jnp.float64 if x64 else jnp.float32
    space = _space()
    options: dict[str, Any] = {
        "state": {},
        "full": {"probability": jact.probability.Full()},
        "limits": {
            "intensity_duration_limit": 1.0,
            "payment_duration_limit": 0.75,
            "probability_duration_limit": 1.5,
        },
    }[probability]
    common: dict[str, Any] = dict(
        initial=_initial(space, dtype),
        horizon=3,
        steps_per_unit=12,
        record_every=6,
        **_inputs(dtype),
        **options,
    )
    solver = pointwise_solver(pointwise_model(space, lookup=False), engine="pallas")
    assert (
        solver.explain(
            cashflows=pointwise_cashflows(space),
            cashflow_views=_views(True),
            rates=Shared(PARAMS.astype(dtype)),
            **common,
        ).engine
        == "pallas"
    )
    result = solver.solve(
        cashflows=pointwise_cashflows(space),
        cashflow_views=_views(True),
        rates=Shared(PARAMS.astype(dtype)),
        **common,
    )
    reference = legacy_model(space, lookup=False).solve(
        cashflows=legacy_cashflows(space), cashflow_views=_views(False), **common
    )
    tolerance = dict(rtol=1e-10, atol=1e-10) if x64 else dict(rtol=5e-5, atol=1e-5)
    _close(result, reference, **tolerance)


def test_output_rank_errors():
    vector = pointwise(lambda t, d: jnp.array([0.1, 0.2]))
    model = jact.Model(states=("a", "b"), transitions={("a", "b"): vector})
    with pytest.raises(ValueError, match="must return a scalar"):
        model.solve(initial="a", horizon=1, steps_per_unit=4)
    space = jact.StateSpace(
        states=("a", "b", "c"), transitions=(("a", "b"), ("a", "c"))
    )
    scalar = space.build(exits={"a": pointwise(lambda t, d: 0.1)})
    with pytest.raises(ValueError, match="one entry per transition"):
        scalar.solve(initial="a", horizon=1, steps_per_unit=4)


def test_unread_fields_are_pruned_from_the_plan():
    from jact._planning import prepare_solve

    fields = pointwise(
        {
            "attained": lambda t, age: age + t,
            "unused": lambda t, age: jnp.sort(jnp.stack([age, t]))[0],
        }
    )
    rate = pointwise(lambda t, d, *, attained: 1e-3 * attained)
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): rate}, derived=fields
    )
    inputs: dict[str, Any] = dict(
        initial="a", horizon=1, steps_per_unit=4, age=_inputs()["age"]
    )
    plan, _, _ = prepare_solve(model, **inputs)
    assert [node.name for node in plan.fields.nodes] == ["attained"]
    # An array-aware consumer may read anything, so nothing is pruned.
    legacy = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): lambda t, d, **kw: 1e-3 * kw["attained"][:, None]},
        derived=fields,
    )
    plan, _, _ = prepare_solve(legacy, **inputs)
    assert {node.name for node in plan.fields.nodes} == {"attained", "unused"}
    _close(model.solve(**inputs), legacy.solve(**inputs))

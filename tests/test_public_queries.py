"""Phase 3.2: public occupancy, payment and measure queries."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact._queries import Occupancy as PrivateOccupancy
from jact._queries import prepare_queries
from jact.experimental import (
    Exposure,
    Occupancy,
    Payments,
    QueryResult,
    TransitionCount,
    pointwise,
    pointwise_solver,
)


def _close(a: Any, b: Any, rtol: float = 2e-5, atol: float = 1e-6) -> None:
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


def _model():
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): pointwise(lambda t, d, *, age: 0.001 * age),
            ("disabled", "active"): pointwise(lambda t, d: 0.6 * jnp.exp(-d)),
            ("active", "dead"): pointwise(lambda t, d: 0.01 + 0.0 * t),
            ("disabled", "dead"): pointwise(lambda t, d: 0.05),
        },
    )
    flows = model.state_space.cashflows(
        {
            "benefit": cf.StateRate({"disabled": pointwise(lambda t, d: 1.0)}),
            "premium": cf.StateRate({"active": pointwise(lambda t, d: -0.1)}),
            "death": cf.TransitionLump(
                {
                    ("active", "dead"): pointwise(lambda t, d: 5.0),
                    ("disabled", "dead"): pointwise(lambda t, d: 5.0),
                }
            ),
        }
    )
    inputs: dict[str, Any] = dict(
        initial=model.state_space.initial_distribution(
            {
                "active": {"mass": 0.9, "duration": 0.0},
                "disabled": {"mass": 0.1, "duration": jnp.linspace(0.0, 1.0, 5)},
            }
        ),
        horizon=3,
        steps_per_unit=12,
        record_every=6,
        age=jnp.linspace(30.0, 50.0, 5),
    )
    return model, flows, inputs


DISCOUNT = pointwise(lambda t: jnp.exp(-0.03 * t))


def test_occupancy_and_payments_match_legacy_outputs():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    result = solver.query(
        occupancy=Occupancy(),
        payments={
            "total": Payments(),
            "pv": Payments(weight=DISCOUNT, terminal=True),
            "by_component": Payments(group_by="component"),
            "by_state": Payments(group_by="state"),
            "benefits": Payments(components=("benefit", "death")),
        },
        cashflows=flows,
        **inputs,
    )
    assert isinstance(result, QueryResult)
    legacy = model.solve(
        cashflows=flows,
        cashflow_views={
            "total": cf.Total(),
            "pv": cf.Total(weight=DISCOUNT, terminal=True),
            "by_component": cf.Raw(),
            "by_state": cf.ByState(),
            "benefits": cf.Group(["benefit", "death"]),
        },
        **inputs,
    )
    assert result.states == legacy.states
    _close(result.occupancy, legacy.probability)
    _close(result.payments, legacy.cashflows)
    assert result.measures == {}


def test_measures_stay_separate_from_payments():
    model, flows, inputs = _model()
    result = pointwise_solver(model, engine="jax").query(
        payments={"total": Payments(terminal=True)},
        measures={
            "recoveries": TransitionCount(("disabled", "active"), terminal=True),
            "time_disabled": Exposure("disabled"),
        },
        cashflows=flows,
        **inputs,
    )
    assert result.occupancy is None
    assert set(result.payments) == {"total"}
    assert set(result.measures) == {"recoveries", "time_disabled"}
    # Counts and exposure equal unit payments in a legacy declaration.
    unit = model.state_space.cashflows(
        {
            "count": cf.TransitionLump({("disabled", "active"): lambda t, d, **k: 1.0}),
            "exposure": cf.StateRate({"disabled": lambda t, d, **k: 1.0}),
        }
    )
    legacy = model.solve(
        cashflows=unit,
        cashflow_views={
            "count": cf.Raw("count", terminal=True),
            "exposure": cf.Raw("exposure"),
        },
        probability=None,
        **inputs,
    )
    legacy_flows = cast(Any, legacy.cashflows)
    _close(result.measures["recoveries"], legacy_flows["count"])
    _close(result.measures["time_disabled"], legacy_flows["exposure"])
    payments = model.solve(
        cashflows=flows, cashflow_views={"t": cf.Total(terminal=True)}, **inputs
    )
    _close(result.payments["total"], cast(Any, payments.cashflows)["t"])


def test_duration_thresholds_in_time_units():
    model, _, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    result = solver.query(
        occupancy={
            "all": Occupancy(),
            "settled": Occupancy(minimum_duration=0.5),
            "annual": Occupancy(minimum_duration=0.25, every=12),
        },
        **inputs,
    )
    plan = prepare_queries(
        model,
        occupancy={
            "all": PrivateOccupancy(),
            "settled": PrivateOccupancy(minimum_steps=6),
            "annual": PrivateOccupancy(minimum_steps=3, every=12),
        },
        **inputs,
    )
    private = solver._execute(*plan)
    _close(result.occupancy, private.probability)
    assert result.occupancy["annual"].shape[0] == 4
    with pytest.raises(ValueError, match="duration grid"):
        solver.query(occupancy=Occupancy(minimum_duration=0.1), **inputs)
    with pytest.raises(ValueError, match="nonnegative"):
        solver.query(occupancy=Occupancy(minimum_duration=-1.0), **inputs)


def test_checkpoint_interval_keeps_gradients():
    model, _, inputs = _model()
    solver = pointwise_solver(model, engine="jax")

    def loss(age, every):
        result = solver.query(
            occupancy={"a": Occupancy(every=2), "b": Occupancy(every=3)},
            checkpoint_every=every,
            **{**inputs, "record_every": 1, "age": age},
        )
        return sum(jnp.sum(x[..., 1]) for x in result.occupancy.values())

    age = inputs["age"]
    _close(jax.grad(loss)(age, None), jax.grad(loss)(age, 12), rtol=1e-5)
    with pytest.raises(ValueError, match="multiple"):
        loss(age, 5)


def test_query_validation():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    with pytest.raises(TypeError, match="probability"):
        solver.query(
            occupancy=Occupancy(), probability=jact.probability.Full(), **inputs
        )
    with pytest.raises(TypeError, match="cashflow_views"):
        solver.query(
            payments={"p": Payments()},
            cashflows=flows,
            cashflow_views={"r": cf.Raw()},
            **inputs,
        )
    with pytest.raises(ValueError, match="at least one"):
        solver.query(**inputs)
    with pytest.raises(ValueError, match="require cashflows"):
        solver.query(payments={"p": Payments()}, **inputs)
    with pytest.raises(ValueError, match="distinct"):
        solver.query(
            payments={"x": Payments()},
            measures={"x": Exposure("active")},
            cashflows=flows,
            **inputs,
        )
    with pytest.raises(TypeError, match="TransitionCount or Exposure"):
        solver.query(measures={"x": Payments()}, **inputs)  # type: ignore[dict-item]


def test_query_results_are_pytrees():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")

    @jax.jit
    def run(age):
        return solver.query(
            occupancy=Occupancy(),
            measures={"e": Exposure("disabled", terminal=True)},
            **{**inputs, "age": age},
        )

    out = run(inputs["age"])
    assert isinstance(out, QueryResult) and out.states[0] == "active"
    assert out.measures["e"].shape == (5,)


@pytest.mark.native_pallas
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires CUDA")
def test_queries_on_pallas():
    model, flows, inputs = _model()
    inputs = jax.tree.map(
        lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x, inputs
    )
    request: dict[str, Any] = dict(
        occupancy={
            "all": Occupancy(),
            "settled": Occupancy(minimum_duration=0.5),
            "duration": Occupancy(weight="duration"),
            "held": Occupancy(minimum_duration=0.5, weight="duration", every=12),
        },
        payments={"pv": Payments(weight=DISCOUNT, terminal=True)},
        measures={"count": TransitionCount(("disabled", "active"))},
        cashflows=flows,
        **inputs,
    )
    result = pointwise_solver(model, engine="pallas").query(**request)
    reference = pointwise_solver(model, engine="jax").query(**request)
    _close(result, reference, rtol=5e-5, atol=1e-5)


@pytest.mark.parametrize(
    "request_kind", ["occupancy", "settled", "payments", "measures", "everything"]
)
def test_output_bytes_match_requirements_without_dense_history(request_kind):
    # Query-driven planning: the executable returns exactly the requested
    # leaves and its scratch stays far below one dense duration history.
    model, flows, inputs = _model()
    n = 64
    inputs = {
        **inputs,
        "horizon": 10,
        "record_every": 12,
        "age": jnp.linspace(30.0, 50.0, n),
        "initial": model.state_space.initial_distribution(
            {
                "active": {"mass": 0.9, "duration": 0.0},
                "disabled": {"mass": 0.1, "duration": jnp.linspace(0.0, 1.0, n)},
            }
        ),
    }
    queries: dict[str, Any] = {
        "occupancy": dict(occupancy=Occupancy()),
        "settled": dict(occupancy=Occupancy(minimum_duration=0.5)),
        "payments": dict(payments={"pv": Payments(weight=DISCOUNT, terminal=True)}),
        "measures": dict(measures={"e": Exposure("disabled", terminal=True)}),
        "everything": dict(
            occupancy=Occupancy(),
            payments={"pv": Payments(terminal=True), "s": Payments(group_by="state")},
            measures={"c": TransitionCount(("disabled", "active"))},
        ),
    }[request_kind]
    solver = pointwise_solver(model, engine="jax")

    def run(age):
        return solver.query(cashflows=flows, **queries, **{**inputs, "age": age})

    compiled = jax.jit(run).lower(inputs["age"]).compile()
    out = compiled(inputs["age"])
    requested = sum(x.nbytes for x in jax.tree.leaves(out))
    memory = cast(Any, compiled.memory_analysis())
    # XLA adds one 8-byte buffer pointer per output to a tuple result.
    leaves = len(jax.tree.leaves(out))
    overhead = 8 * leaves if leaves > 1 else 0
    assert memory.output_size_in_bytes == requested + overhead
    steps = 10 * 12
    dense_history = steps * n * steps * len(out.states) * 4
    assert memory.temp_size_in_bytes < dense_history / 20


def test_ratio_requires_aligned_flows_and_masks_zero_derivatives():
    model, flows, inputs = _model()
    result = pointwise_solver(model, engine="jax").query(
        cashflows=flows,
        payments={"paid": Payments(), "groups": Payments(group_by="state")},
        measures={
            "time": Exposure("disabled"),
            "annual": Exposure("active", every=12),
            "terminal": Exposure("active", terminal=True),
        },
        **inputs,
    )
    actual = jax.jit(lambda r: r.ratio("paid", "time", zero=0.0))(result)
    assert result.coordinates("time").boundaries == range(0, 37, 6)
    assert result.coordinates("terminal").emission == "terminal"
    assert result.coordinates("groups").group_by == "state"
    assert result.coordinates("groups").groups == result.states
    assert actual.shape == (6, 5)
    np.testing.assert_allclose(
        actual, result.payments["paid"] / result.measures["time"]
    )
    for other in ("annual", "terminal"):
        with pytest.raises(ValueError, match="schedule"):
            result.ratio("time", other, zero=0.0)
    with pytest.raises(ValueError, match="ungrouped"):
        result.ratio("groups", "time", zero=0.0)

    def loss(b):
        r = QueryResult((), None, {}, {"n": jnp.ones_like(b), "d": b})
        return r.ratio("n", "d", zero=-1.0).sum()

    value, grad = jax.value_and_grad(loss)(jnp.array([0.0, 2.0]))
    np.testing.assert_allclose(value, -0.5)
    np.testing.assert_allclose(grad, [0.0, -0.25])


def test_snapshot_schedules_share_one_history_per_minimum():
    from jact._planning import OccupancySet, OccupancySnapshot
    from jact.probability import StateCarry

    requests = OccupancySet(
        (
            OccupancySnapshot(("fast",), 1, 1),
            OccupancySnapshot(("slow",), 1, 2),
            OccupancySnapshot(("all",), 0, 1),
        ),
        steps_per_unit=4,
    )
    state = (StateCarry(density=jnp.array([[0.3, 0.7]]), point_mass=None, tail=None),)
    histories = jax.vmap(lambda i: requests(state, i))(jnp.arange(5))
    assert set(histories) == {(0, False), (1, False)}
    selected = requests.select(histories)
    assert selected["fast"].shape == (5, 1, 1)
    assert selected["slow"].shape == (3, 1, 1)
    np.testing.assert_array_equal(selected["slow"], selected["fast"][::2])
    np.testing.assert_allclose(selected["fast"], 0.7)
    np.testing.assert_allclose(selected["all"], 1.0)


def test_duration_weighted_snapshots_match_full_and_compose():
    model, _, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    result = solver.query(
        occupancy={
            "mass": Occupancy(),
            "duration": Occupancy(weight="duration"),
            "held": Occupancy(weight="duration", minimum_duration=0.5, every=12),
        },
        **inputs,
    )
    grid = result.coordinates("duration")
    assert grid.states == result.states
    assert grid.emission == "snapshot" and grid.steps_per_unit == 12
    assert grid.boundaries == range(0, 37, 6)
    full = model.solve(**inputs, probability=jact.probability.Full()).probability
    ages = np.arange(36) / 12
    for name, minimum, stride in (("duration", 0, 1), ("held", 0.5, 2)):
        expected = np.asarray(full["density"]) @ np.where(ages >= minimum, ages, 0)
        for state, point in full["point_mass"].items():
            initial = np.linspace(0, 1, 5) if state == "disabled" else 0
            elapsed = initial + np.arange(7)[:, None] / 2
            expected[..., result.states.index(state)] += np.asarray(point) * np.where(
                elapsed >= minimum, elapsed, 0
            )
        _close(result.occupancy[name], expected[::stride])
    mean = jax.jit(lambda r: r.ratio("duration", "mass", zero=-1))(result)
    np.testing.assert_allclose(mean[0, :, 1], np.linspace(0, 1, 5))
    np.testing.assert_array_equal(mean[0, :, 2], -1)
    _close(
        result.combine("mass", "*", "duration"),
        result.occupancy["mass"] * result.occupancy["duration"],
    )
    with pytest.raises(ValueError, match="schedule"):
        result.ratio("held", "mass", zero=0)
    with pytest.raises(ValueError, match="uncompressed"):
        solver.query(
            occupancy=Occupancy(weight="duration"),
            probability_duration_limit=1,
            **inputs,
        )


def test_duration_gradient_at_exact_initial_point():
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): pointwise(lambda t, d: 0.0)}
    )
    solver = pointwise_solver(model, engine="jax")

    def total(duration):
        return solver.query(
            initial="a",
            initial_duration=duration,
            horizon=1,
            steps_per_unit=2,
            occupancy=Occupancy(weight="duration"),
        ).occupancy.sum()

    value, derivative = jax.value_and_grad(total)(jnp.array([0.25]))
    np.testing.assert_allclose(value, 2.25)
    np.testing.assert_allclose(derivative, [3])


def test_annual_valuation_against_full_and_unit_payments():
    """Q4 worked valuation, including a padded final batch."""
    from jact.experimental import InputSchema, compile_plan

    model, flows, inputs = _model()
    initial, age = inputs.pop("initial"), inputs.pop("age")
    inputs["record_every"] = 12
    plan = compile_plan(
        model,
        InputSchema.of(initial_states=("active", "disabled"), age=age),
        batch_size=3,
        cashflows=flows,
        occupancy={"mass": Occupancy(), "moment": Occupancy(weight="duration")},
        payments={
            "income": Payments(components=("benefit",)),
            "pv": Payments(components=("benefit",), weight=DISCOUNT, terminal=True),
        },
        measures={
            "claims": TransitionCount(("active", "disabled"), terminal=True),
            "exposure": Exposure("active", terminal=True),
        },
        **inputs,
    )
    portfolio = plan.run(initial, age=age)
    result = cast(QueryResult, portfolio.result)
    sums = cast(QueryResult, portfolio.sums)
    reference = model.solve(
        initial=initial,
        age=age,
        cashflows=model.state_space.cashflows(
            {
                "income": flows.component("benefit"),
                "claims": cf.TransitionLump(
                    {("active", "disabled"): lambda t, d, **kw: 1.0}
                ),
                "exposure": cf.StateRate({"active": lambda t, d, **kw: 1.0}),
            }
        ),
        cashflow_views={
            "annual": cf.Raw(),
            "pv": cf.Raw("income", weight=DISCOUNT, terminal=True),
        },
        probability=jact.probability.Full(),
        **inputs,
    )
    cash = cast(Any, reference.cashflows)
    annual = cash["annual"]
    assert result.coordinates("income").boundaries == range(0, 37, 12)
    assert result.coordinates("mass").states == reference.states
    assert result.payments["income"].shape == (3, 5)
    _close(result.payments["income"], annual["income"])
    _close(result.payments["pv"], cash["pv"])
    _close(sums.payments["pv"], cash["pv"].sum())
    for name in ("claims", "exposure"):
        _close(result.measures[name], annual[name].sum(0))
    _close(
        sums.ratio("claims", "exposure", zero=np.nan),
        annual["claims"].sum() / annual["exposure"].sum(),
    )

    disabled = reference.states.index("disabled")
    full = reference.probability
    grid = full["density"][..., disabled, :]
    points = full["point_mass"]["disabled"]
    elapsed = jnp.arange(4)[:, None] + jnp.linspace(0, 1, 5)
    moment = grid @ (jnp.arange(36) / 12) + points * elapsed
    mass = grid.sum(-1) + points
    _close(result.occupancy["mass"][..., disabled], mass)
    _close(result.ratio("moment", "mass", zero=np.nan)[..., disabled], moment / mass)


def test_cumulative_duration_flows_and_joint_groups():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    edge = ("disabled", "active")
    requests: dict[str, Any] = dict(
        cashflows=flows,
        payments={
            "joint": Payments(group_by=("state", "component"), cumulative=True),
            "death": Payments(
                kinds=("transition_lump",), states=("disabled",), targets=("dead",)
            ),
            "edges": Payments(group_by=("state", "target"), components=("death",)),
            "zero": Payments(targets=("active",)),
            "interval": Payments(),
            "to_date": Payments(cumulative=True),
        },
        measures={
            "time": Exposure("disabled", weight="duration", every=12, cumulative=True),
            "plain": Exposure("disabled", every=12),
            "depart": TransitionCount(edge, weight="duration", terminal=True),
            "count": TransitionCount(edge, cumulative=True),
        },
        **inputs,
    )
    result = solver.query(**requests)
    unit = pointwise(lambda t, d: d)
    reference = model.solve(
        **inputs,
        cashflows=model.state_space.cashflows(
            {
                "time": cf.StateRate({"disabled": unit}),
                "plain": cf.StateRate({"disabled": pointwise(lambda t, d: 1.0)}),
                "depart": cf.TransitionLump({edge: unit}),
                "count": cf.TransitionLump({edge: pointwise(lambda t, d: 1.0)}),
                "death": cf.TransitionLump(
                    {("disabled", "dead"): pointwise(lambda t, d: 5.0)}
                ),
            }
        ),
    )
    raw = cast(Any, reference.cashflows)["raw"]
    _close(result.measures["time"], raw["time"].cumsum(0)[1::2])
    _close(result.measures["plain"], raw["plain"][::2] + raw["plain"][1::2])
    _close(result.measures["depart"], raw["depart"].sum(0))
    _close(result.measures["count"], raw["count"].cumsum(0))
    _close(result.payments["death"], raw["death"])
    _close(result.array("edges", group=("disabled", "dead")), raw["death"])
    np.testing.assert_array_equal(result.payments["zero"], 0)
    _close(result.payments["to_date"], result.payments["interval"].cumsum(0))
    _close(sum(result.payments["joint"].values()), result.payments["to_date"])
    assert result.coordinates("joint").groups == tuple(
        (s, c) for s in result.states for c in flows.names
    )
    np.testing.assert_array_equal(result.array("joint", group=("dead", "benefit")), 0)
    assert result.dimensions("joint") == ("time", "policy")
    record = next(result.rows("joint"))
    assert record == dict(
        state="active", component="benefit", time=0.5, start=0.0, policy=0, value=0.0
    )
    with pytest.raises(ValueError, match="coordinates"):
        result.ratio("interval", "to_date", zero=0)
    if jax.default_backend() == "gpu":
        _close(
            pointwise_solver(model, engine="pallas").query(**requests),
            result,
            rtol=5e-5,
        )


def test_flow_validation_and_empty_selection():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    for option in (
        dict(probability_duration_limit=1.0),
        dict(payment_duration_limit=0.5),
    ):
        with pytest.raises(ValueError, match="Duration-weighted"):
            solver.query(
                **inputs,
                **cast(dict[str, Any], option),
                measures={"d": Exposure("active", weight="duration")},
            )
    with pytest.raises(ValueError, match="mutually exclusive"):
        solver.query(
            **inputs, measures={"d": Exposure("active", terminal=True, cumulative=True)}
        )
    with pytest.raises(ValueError, match="states"):
        solver.query(
            **inputs, cashflows=flows, payments={"x": Payments(states=("missing",))}
        )
    result = solver.query(
        **inputs, cashflows=flows, payments={"x": Payments(targets=("active",))}
    )
    np.testing.assert_array_equal(result.array("x"), 0)

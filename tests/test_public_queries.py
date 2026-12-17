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
from jact._queries import Payments as PrivatePayments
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


def _unit(t, d, **kw):
    return 1.0


# The legacy-to-query table of the specification, one row per entry:
# (legacy solve arguments, query arguments). Rows naming "time" or
# "onsets" use declared unit components on the legacy side.
LEGACY_TO_QUERY: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "StateProbability": ({}, dict(occupancy=Occupancy())),
    "record_every": (
        dict(record_every=12),
        dict(record_every=12, occupancy=Occupancy()),
    ),
    "schedule": (dict(record_every=6), dict(occupancy=Occupancy(every=6))),
    "DensityProbability": (
        dict(probability=jact.probability.DensityProbability()),
        dict(occupancy=Occupancy(part="continuous")),
    ),
    "Density": (
        dict(probability=jact.probability.Density()),
        dict(occupancy=Occupancy(part="cells")),
    ),
    "PointMass": (
        dict(probability=jact.probability.PointMass()),
        dict(occupancy=Occupancy(part="point")),
    ),
    "Tail": (
        dict(probability=jact.probability.Tail()),
        dict(occupancy=Occupancy(part="tail")),
    ),
    "MarginalComponents": (
        dict(probability=jact.probability.MarginalComponents()),
        dict(
            occupancy={
                "density": Occupancy(part="continuous"),
                "point_mass": Occupancy(part="point"),
            }
        ),
    ),
    "Full": (
        dict(probability=jact.probability.Full()),
        dict(
            occupancy={
                "density": Occupancy(part="cells"),
                "point_mass": Occupancy(part="point"),
                "tail": Occupancy(part="tail"),
            }
        ),
    ),
    "Raw": (
        dict(cashflow_views={"v": cf.Raw()}),
        dict(payments={"v": Payments(group_by="component")}),
    ),
    "Raw(name)": (
        dict(cashflow_views={"v": cf.Raw("benefit")}),
        dict(payments={"v": Payments(components=("benefit",))}),
    ),
    "Group": (
        dict(cashflow_views={"v": cf.Group(["benefit", "death"])}),
        dict(payments={"v": Payments(components=("benefit", "death"))}),
    ),
    "Total": (
        dict(cashflow_views={"v": cf.Total()}),
        dict(payments={"v": Payments()}),
    ),
    "ByState": (
        dict(cashflow_views={"v": cf.ByState()}),
        dict(payments={"v": Payments(group_by="state")}),
    ),
    "ByKind": (
        dict(cashflow_views={"v": cf.ByKind()}),
        dict(payments={"v": Payments(group_by="kind")}),
    ),
    "terminal and weight": (
        dict(cashflow_views={"v": cf.Total(terminal=True, weight=DISCOUNT)}),
        dict(payments={"v": Payments(terminal=True, weight=DISCOUNT)}),
    ),
    "default views": (
        dict(cashflow_views=None),
        dict(payments={"raw": Payments(group_by="component")}),
    ),
    "unit state rate": (
        dict(cashflow_views={"v": cf.Raw("time")}),
        dict(measures={"v": Exposure("disabled")}),
    ),
    "unit transition lump": (
        dict(cashflow_views={"v": cf.Raw("onsets", terminal=True)}),
        dict(measures={"v": TransitionCount(("active", "disabled"), terminal=True)}),
    ),
}


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("row", list(LEGACY_TO_QUERY))
def test_legacy_to_query_table(row, engine):
    """Each documented mapping returns the legacy values in the same layout."""
    model, flows, inputs = _model()
    if engine == "pallas":
        inputs = jax.tree.map(
            lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x, inputs
        )
    legacy_arguments, query_arguments = LEGACY_TO_QUERY[row]
    units = model.state_space.cashflows(
        {
            "time": cf.StateRate({"disabled": pointwise(_unit)}),
            "onsets": cf.TransitionLump({("active", "disabled"): pointwise(_unit)}),
        }
    )
    solver = pointwise_solver(model, engine=engine)
    if "cashflow_views" in legacy_arguments:
        legacy_arguments = dict(
            legacy_arguments,
            probability=None,
            cashflows=units if "measures" in query_arguments else flows,
        )
    legacy = solver.solve(**{**inputs, **legacy_arguments})
    query = solver.query(**{**inputs, "cashflows": flows, **query_arguments})
    assert query.states == legacy.states
    if "occupancy" in query_arguments:
        _close(query.occupancy, legacy.probability)
    else:
        assert legacy.cashflows is not None
        flows_out = query.measures or query.payments
        _close(dict(flows_out), dict(legacy.cashflows))


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("limit", [None, 0.5])
def test_occupancy_parts_replace_diagnostic_reducers(engine, limit):
    """Each part returns its legacy reducer's result; named parts combine."""
    P = jact.probability
    model, _, inputs = _model()
    inputs = {**inputs, "horizon": 1, "probability_duration_limit": limit}
    if engine == "pallas":
        inputs = jax.tree.map(
            lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x, inputs
        )
    solver = pointwise_solver(model, engine=engine)
    reference = pointwise_solver(model, engine="jax")

    def legacy(output):
        return reference.solve(**inputs, probability=output).probability

    for part, output in (
        ("continuous", P.DensityProbability()),
        ("cells", P.Density()),
        ("point", P.PointMass()),
        ("tail", P.Tail()),
    ):
        result = solver.query(occupancy=Occupancy(part=cast(Any, part)), **inputs)
        _close(result.occupancy, legacy(output))
        assert result.coordinates("").part == part
    # Built-in layouts by name give the built-in result exactly.
    result = solver.query(
        occupancy={
            "density": Occupancy(part="continuous"),
            "point_mass": Occupancy(part="point"),
        },
        **inputs,
    )
    _close(result.occupancy, legacy(P.MarginalComponents()))
    # Other names and combinations keep each part's own result.
    full: Any = legacy(P.Full())
    result = solver.query(
        occupancy={
            "cells": Occupancy(part="cells"),
            "points": Occupancy(part="point"),
            "tail": Occupancy(part="tail"),
        },
        **inputs,
    )
    expected = {
        "cells": full["density"],
        "points": full["point_mass"],
        "tail": legacy(P.Tail()),
    }
    _close(result.occupancy, expected)
    assert result.dimensions("cells") == ("time", "policy", "state", "duration")
    assert result.dimensions("points") == ("time", "policy")
    assert result.coordinates("points").groups == ("active", "disabled")
    assert result.dimensions("tail") == ("time", "policy", "state")
    rows = list(result.rows("tail"))
    assert {r["quantity"] for r in rows} == {"mass", "duration"}
    result = solver.query(
        occupancy={
            "mass": Occupancy(part="continuous"),
            "tail": Occupancy(part="tail"),
        },
        **inputs,
    )
    _close(result.occupancy["mass"], legacy(P.DensityProbability()))
    _close(result.occupancy["tail"], legacy(P.Tail()))


def test_explain_query_reports_outputs_and_shared_work():
    model, flows, inputs = _model()
    decision = pointwise_solver(model, engine="jax").explain_query(
        occupancy={
            "all": Occupancy(),
            "settled": Occupancy(minimum_duration=0.5),
            "annual": Occupancy(minimum_duration=0.5, every=12),
        },
        payments={
            "pv": Payments(weight=DISCOUNT, terminal=True),
            "benefit": Payments(components=("benefit",)),
            "again": Payments(components=("benefit",)),
            "deaths": Payments(components=("death",), group_by="state"),
        },
        measures={"time": Exposure("disabled"), "time2": Exposure("disabled")},
        cashflows=flows,
        **inputs,
    )
    records = {r["name"]: r for r in decision.outputs}
    # Equal requests are bound once; their aliases follow the bound outputs.
    assert list(records) == [
        "all",
        "settled",
        "annual",
        "pv",
        "benefit",
        "deaths",
        "time",
        "again",
        "time2",
    ]
    assert records["settled"]["shares_history_with"] == ("annual",)
    assert records["all"]["shares_history_with"] == ()
    assert records["annual"]["every"] == 12
    assert records["settled"]["every"] == inputs["record_every"]
    assert records["annual"]["minimum_duration"] == 0.5
    assert records["pv"]["emission"] == "terminal" and records["pv"]["weighted"]
    assert records["again"]["duplicate_of"] == "benefit"
    assert records["benefit"]["duplicate_of"] is None
    assert records["benefit"]["shares_contributions_with"] == ("pv",)
    assert records["deaths"]["groups"] == result_states(model)
    # Measures read their own unit tasks, never payment contributions.
    assert records["time"]["kind"] == "measure"
    assert records["time"]["shares_contributions_with"] == ()
    assert records["time2"]["duplicate_of"] == "time"
    assert records["time2"]["kind"] == "measure"


def test_equal_streams_share_one_accumulator():
    model, flows, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    request: dict[str, Any] = dict(
        payments={
            "benefit": Payments(components=("benefit",)),
            "again": Payments(components=("benefit",)),
            "pv": Payments(weight=DISCOUNT, terminal=True),
            "pv2": Payments(weight=DISCOUNT, terminal=True),
        },
        measures={"time": Exposure("disabled"), "time2": Exposure("disabled")},
        cashflows=flows,
        **inputs,
    )
    from jact._queries import prepare_queries as private_prepare
    from jact.queries import _lower_requests

    lowered = _lower_requests(request, None, request["payments"], request["measures"])
    assert set(lowered[1]) == {"benefit", "pv"} and set(lowered[2]) == {"time"}
    result = solver.query(**request)
    separate = {
        name: solver.query(
            **{**request, "payments": {name: q}, "measures": {}}
        ).payments[name]
        for name, q in request["payments"].items()
    }
    _close(result.payments, separate)
    assert result.measures["time2"] is result.measures["time"]
    assert result.coordinates("pv2") == result.coordinates("pv")
    plan, _, _ = private_prepare(
        model,
        payments={"a": PrivatePayments(), "b": PrivatePayments()},
        cashflows=flows,
        **inputs,
    )
    # The private frontend binds what it is given; aliasing is a query step.
    assert len(plan.views) == 2
    legacy = pointwise_solver(model, engine="jax").explain(
        probability=jact.probability.Full(), **inputs
    )
    assert [(r["name"], r["part"]) for r in legacy.outputs] == [
        ("density", "cells"),
        ("point_mass", "point"),
    ]


def result_states(model: jact.Model) -> tuple[str, ...]:
    return model.reduce(("active", "disabled")).reachable_states


def test_occupancy_part_validation():
    model, _, inputs = _model()
    solver = pointwise_solver(model, engine="jax")
    for occupancy, error in (
        ({"a": Occupancy(), "b": Occupancy(part="point")}, "'state' alone"),
        (
            {"a": Occupancy(part="cells"), "b": Occupancy(part="continuous")},
            "at most one",
        ),
        ({"a": Occupancy(part="point"), "b": Occupancy(part="point")}, "distinct"),
        (Occupancy(part="cells", minimum_duration=0.5), "minimum duration"),
        (Occupancy(part="tail", every=6), "schedule"),
        (Occupancy(part=cast(Any, "grid")), "part must be one of"),
        (Occupancy(part=cast(Any, "density")), "named 'cells'"),
    ):
        with pytest.raises(ValueError, match=error):
            solver.query(occupancy=occupancy, **inputs)


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_callable_measure_weights_match_declared_components(engine):
    """An inline weight equals a declared component but stays a measure."""
    model, flows, inputs = _model()
    if engine == "pallas":
        inputs = jax.tree.map(
            lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x, inputs
        )
    income = pointwise(
        lambda t, d, *, age: (1.0 + 0.01 * age) * (1 + d) * jnp.exp(-0.03 * t)
    )
    onset = pointwise(lambda t, d, *, age: 2.0 + 0.1 * age + d)
    declared = model.state_space.cashflows(
        {
            "income": cf.StateRate({"disabled": income}),
            "onset": cf.TransitionLump({("active", "disabled"): onset}),
        }
    )
    solver = pointwise_solver(model, engine=engine)
    measures = {
        "income": Exposure("disabled", weight=income),
        "onset": TransitionCount(("active", "disabled"), weight=onset, terminal=True),
        "pv": Exposure("disabled", weight=income, terminal=True),
    }
    result = solver.query(
        measures=measures,
        payments={"total": Payments(terminal=True)},
        cashflows=flows,
        **inputs,
    )
    legacy: Any = solver.solve(
        probability=None,
        cashflows=declared,
        cashflow_views={
            "income": cf.Raw("income"),
            "onset": cf.Raw("onset", terminal=True),
            "pv": cf.Raw("income", terminal=True),
        },
        **inputs,
    ).cashflows
    _close(result.measures, legacy)
    # The inline weights never enter the declared payment total.
    total: Any = solver.solve(
        probability=None,
        cashflows=flows,
        cashflow_views={"total": cf.Total(terminal=True)},
        **inputs,
    ).cashflows
    _close(result.payments["total"], total["total"])
    records = {
        r["name"]: r for r in solver.explain_query(measures=measures, **inputs).outputs
    }
    assert records["pv"]["shares_contributions_with"] == ("income",)
    if engine == "jax":

        def inline(age):
            out = solver.query(
                measures={"pv": measures["pv"]}, **{**inputs, "age": age}
            )
            return out.measures["pv"].sum()

        def reference(age):
            out: Any = solver.solve(
                probability=None,
                cashflows=declared,
                cashflow_views={"pv": cf.Raw("income", terminal=True)},
                **{**inputs, "age": age},
            ).cashflows
            return out["pv"].sum()

        _close(jax.grad(inline)(inputs["age"]), jax.grad(reference)(inputs["age"]))
    with pytest.raises(ValueError, match="payment callable"):
        solver.query(
            measures={"x": Exposure("disabled", weight=cast(Any, "rate"))}, **inputs
        )


def test_stable_query_surface():
    """jact.queries holds the query types; Model.query runs on JAX."""
    import jact.experimental as experimental
    import jact.queries as queries

    for name in (
        "Occupancy",
        "Payments",
        "Exposure",
        "TransitionCount",
        "QueryResult",
        "QueryCoordinates",
    ):
        assert getattr(experimental, name) is getattr(queries, name)
    assert jact.query is queries.query
    model, flows, inputs = _model()
    reference = pointwise_solver(model, engine="jax")
    for _, request in LEGACY_TO_QUERY.values():
        arguments = {**inputs, "cashflows": flows, **request}
        expected = reference.query(**arguments)
        for result in (model.query(**arguments), jact.query(model, **arguments)):
            assert isinstance(result, queries.QueryResult)
            for a, b in zip(
                jax.tree.leaves(result), jax.tree.leaves(expected), strict=True
            ):
                assert jnp.array_equal(a, b)
            assert jax.tree.structure(result) == jax.tree.structure(expected)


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


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("limit", [None, 1.5])
def test_minimum_duration_storage_per_state(engine, limit):
    """Duration needs are decided per state, not for the whole query.

    A state without inflow stays empty. An absorbing state keeps cells below
    the largest minimum and one overflow cell on JAX; Pallas keeps its grid.
    Values match the full state reduced by hand, with exact points and tail.
    """
    model = jact.Model(
        states=("new", "a", "b", "dead"),
        transitions={
            ("new", "a"): pointwise(lambda t, d: 0.7),
            ("a", "b"): pointwise(lambda t, d, *, scale: scale * (0.2 + 0.1 * d)),
            ("b", "a"): pointwise(lambda t, d: 0.5 * jnp.exp(-d)),
            ("a", "dead"): pointwise(lambda t, d: 0.05 + 0.02 * t),
            ("b", "dead"): pointwise(lambda t, d: 0.3),
        },
    )
    durations = jnp.array([0.0, 0.25, 0.5])
    inputs: dict[str, Any] = dict(
        initial=model.state_space.initial_distribution(
            {
                "new": {"mass": 0.6, "duration": 0.0},
                "b": {"mass": 0.4, "duration": durations},
            }
        ),
        horizon=3,
        steps_per_unit=4,
        scale=jnp.array([1.0, 1.5, 0.5]),
        probability_duration_limit=limit,
    )
    occupancy = {
        "all": Occupancy(),
        "settled": Occupancy(minimum_duration=0.5),
        "short": Occupancy(minimum_duration=0.25, every=2),
    }
    solver = pointwise_solver(model, engine=engine)
    grid = "grid" if limit is None else "grid+tail"
    absorbing = "window" if engine == "jax" else grid
    storage = solver.explain_query(occupancy=occupancy, **inputs).storage
    assert storage == ("empty", grid, grid, absorbing)
    weighted = {"held": Occupancy(minimum_duration=0.5, weight="duration")}
    if limit is None:
        storage = solver.explain_query(occupancy=weighted, **inputs).storage
        assert storage == ("empty", grid, grid, grid)

    result = solver.query(occupancy=occupancy, **inputs)
    states = result.states
    dead = states.index("dead")

    def reference(scale):
        full: Any = model.solve(
            **{**inputs, "scale": scale}, probability=jact.probability.Full()
        ).probability
        density = np.asarray(full["density"])
        tail = 0 if limit is None else np.asarray(full["tail"]["mass"])
        boundaries = np.arange(density.shape[0])[:, None]
        values = {}
        for name, minimum, stride in (("settled", 2, 1), ("short", 1, 2)):
            mass = density[..., minimum:].sum(-1) + tail
            for state, point in full["point_mass"].items():
                initial = np.asarray(durations) if state == "b" else 0.0
                held = initial >= (minimum - boundaries) / 4
                mass[..., states.index(state)] += np.where(held, np.asarray(point), 0)
            values[name] = mass[::stride]
        return values

    scale = inputs["scale"]
    for name, expected in reference(scale).items():
        _close(result.occupancy[name], expected)
    if engine == "jax":

        def total(scale):
            out = solver.query(occupancy=occupancy, **{**inputs, "scale": scale})
            return out.occupancy["settled"][..., dead].sum()

        def expected_total(scale):
            full: Any = model.solve(
                **{**inputs, "scale": scale}, probability=jact.probability.Full()
            ).probability
            tail = 0 if limit is None else full["tail"]["mass"][..., dead]
            return (full["density"][..., dead, 2:].sum(-1) + tail).sum()

        _close(jax.grad(total)(scale), jax.grad(expected_total)(scale))


@pytest.mark.parametrize("limit", [None, 1.0])
def test_minimum_duration_window_for_uniform_states(monkeypatch, limit):
    """A state with duration-independent rates keeps a window on JAX.

    Its cells share one hazard, so the overflow cell is exact. Occupancy,
    exposure, counts and gradients match the full state reduced by hand.
    """
    import jact.solver as solver_module

    chosen: list[Any] = []
    plan_uniform = solver_module._plan_uniform_densities

    def spy(*args: Any, **kwargs: Any) -> Any:
        found = plan_uniform(*args, **kwargs)
        chosen.append((found[0], args[2].uniform_window))
        return found

    monkeypatch.setattr(solver_module, "_plan_uniform_densities", spy)
    model = jact.Model(
        states=("healthy", "sick", "dead"),
        transitions={
            ("healthy", "sick"): pointwise(
                lambda t, d, *, scale: scale * (0.2 + 0.05 * t)
            ),
            ("sick", "healthy"): pointwise(lambda t, d: 0.5 * jnp.exp(-d)),
            ("healthy", "dead"): pointwise(lambda t, d: 0.05 + 0.02 * t),
            ("sick", "dead"): pointwise(lambda t, d: 0.3),
        },
    )
    durations = jnp.array([0.0, 0.25, 0.75])
    inputs: dict[str, Any] = dict(
        initial=model.state_space.initial_at("healthy", duration=durations),
        horizon=3,
        steps_per_unit=4,
        scale=jnp.array([1.0, 1.5, 0.5]),
        probability_duration_limit=limit,
    )
    request: dict[str, Any] = dict(
        occupancy={"settled": Occupancy(minimum_duration=0.5)},
        measures={
            "time": Exposure("healthy"),
            "onsets": TransitionCount(("healthy", "sick"), terminal=True),
        },
    )
    solver = pointwise_solver(model, engine="jax")
    result = solver.query(**request, **inputs)
    healthy = result.states.index("healthy")
    assert chosen and chosen[-1] == (frozenset({healthy}), 3)

    def reference(scale):
        full: Any = model.solve(
            **{**inputs, "scale": scale}, probability=jact.probability.Full()
        ).probability
        tail = 0 if limit is None else full["tail"]["mass"]
        mass = full["density"][..., 2:].sum(-1) + tail
        steps = jnp.arange(mass.shape[0])[:, None]
        point = full["point_mass"]["healthy"]
        held = jnp.where(durations >= (2 - steps) / 4, point, 0)
        return mass.at[..., healthy].add(held)

    _close(result.occupancy["settled"], reference(inputs["scale"]))
    plain = solver.query(measures=request["measures"], **inputs)
    _close(result.measures, plain.measures)

    def total(scale):
        out = solver.query(**request, **{**inputs, "scale": scale})
        return (
            out.occupancy["settled"][..., healthy].sum() + out.measures["onsets"].sum()
        )

    def expected(scale):
        out = solver.query(measures=request["measures"], **{**inputs, "scale": scale})
        return reference(scale)[..., healthy].sum() + out.measures["onsets"].sum()

    _close(jax.grad(total)(inputs["scale"]), jax.grad(expected)(inputs["scale"]))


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

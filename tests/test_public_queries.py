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
        occupancy={"all": Occupancy(), "settled": Occupancy(minimum_duration=0.5)},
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

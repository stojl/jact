"""Phase 3.1: one executable for fixed-size batches of a portfolio."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact.experimental import InputSchema, Shared, compile_plan, pointwise
from tests import product_workload as product

N = 11


def _close(a: Any, b: Any) -> None:
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=1e-6)


def _setup(n: int = N):
    members = product.portfolio(n)
    model, flows = product.pointwise_model()
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 1.0 - members["claim_share"], "duration": 0.0},
            "disabled": {
                "mass": members["claim_share"],
                "duration": members["claim_duration"],
            },
        },
        normalise=False,
    )
    inputs = {
        k: v for k, v in members.items() if k not in ("claim_duration", "claim_share")
    }
    views = {
        "pv": cf.Raw(weight=pointwise(lambda t: jnp.exp(-0.025 * t)), terminal=True),
        "annual": cf.ByState(),
    }
    request: dict[str, Any] = dict(
        horizon=5,
        steps_per_unit=12,
        record_every=12,
        cashflows=flows,
        cashflow_views=views,
    )
    return model, initial, inputs, request


def _schema(inputs):
    return InputSchema.of(
        initial_states=("active", "disabled"),
        **inputs,
        rates=Shared(product.tables()),
    )


@pytest.mark.parametrize("batch_size", [4, 11, 16])
def test_batches_match_one_solve(batch_size):
    model, initial, inputs, request = _setup()
    plan = compile_plan(model, _schema(inputs), batch_size=batch_size, **request)
    out = plan.run(initial, **inputs, rates=product.tables())
    expected = model.solve(
        initial=initial, **request, **inputs, rates=Shared(product.tables())
    )
    _close(out.result, expected)
    assert out.batches == -(-N // batch_size)
    assert plan.compilations == 1 and plan.executions == out.batches
    flows = cast(Any, expected.cashflows)
    totals = cast(Any, out.totals)
    assert set(totals) == {"pv"}
    for name, leaf in flows["pv"].items():
        np.testing.assert_allclose(totals["pv"][name], leaf.sum(), rtol=2e-5)


def test_padding_has_no_effect_on_valid_rows():
    model, initial, inputs, request = _setup()
    plan = compile_plan(model, _schema(inputs), batch_size=8, **request)
    whole = plan.run(initial, **inputs, rates=product.tables()).result
    # The same first eight policies on their own fill one batch exactly.
    first = jax.tree.map(lambda x: x[:8], inputs)
    head = model.state_space.initial_distribution(
        {
            "active": {"mass": jnp.ones(8) * 0.9, "duration": 0.0},
            "disabled": {"mass": jnp.ones(8) * 0.1, "duration": jnp.ones(8)},
        },
        normalise=False,
    )
    a = plan.run(head, **first, rates=product.tables())
    b = model.solve(initial=head, **request, **first, rates=Shared(product.tables()))
    _close(a.result, b)
    assert plan.compilations == 1
    assert cast(Any, whole.probability).shape[1] == N


def test_table_change_updates_without_recompiling():
    model, initial, inputs, request = _setup()
    plan = compile_plan(model, _schema(inputs), batch_size=4, **request)
    base = product.tables()
    first = plan.run(initial, **inputs, rates=base)
    bumped = {**base, "recovery": base["recovery"] * 0.7}
    second = plan.run(initial, **inputs, rates=bumped)
    assert plan.compilations == 1
    expected = model.solve(initial=initial, **request, **inputs, rates=Shared(bumped))
    _close(second.result, expected)
    pv = cast(Any, first.totals)["pv"]["benefit"]
    assert float(cast(Any, second.totals)["pv"]["benefit"]) > float(pv)


def test_structure_changes_are_rejected():
    model, initial, inputs, request = _setup()
    plan = compile_plan(model, _schema(inputs), batch_size=4, **request)
    # A different initial-state set changes the reachable graph.
    with pytest.raises(ValueError, match="Initial states"):
        plan.run(
            jact.InitialDistribution.at("active", duration=0.0),
            **inputs,
            rates=product.tables(),
        )
    # A different table shape changes the compiled program.
    with pytest.raises(ValueError, match="expected"):
        plan.run(initial, **inputs, rates={**product.tables(), "recovery": jnp.ones(3)})
    with pytest.raises(ValueError, match="expected"):
        plan.run(
            initial,
            **{**inputs, "age": inputs["age"].astype(jnp.int32)},
            rates=product.tables(),
        )
    # The grid and model are fixed at compile time.
    with pytest.raises(TypeError):
        plan.run(initial, **inputs, rates=product.tables(), horizon=10)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="initial"):
        compile_plan(model, _schema(inputs), batch_size=4, initial="active", **request)
    with pytest.raises(ValueError, match="initial_states"):
        compile_plan(model, InputSchema.of(**inputs), batch_size=4, **request)
    with pytest.raises(ValueError, match="batch_size"):
        compile_plan(model, _schema(inputs), batch_size=0, **request)
    assert plan.compilations == 1


def test_scalar_initial_and_probability_only():
    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): pointwise(lambda t, d, *, rate: rate)},
    )
    rate = jnp.linspace(0.01, 0.1, 7)
    schema = InputSchema.of(initial_states="a", rate=rate)
    plan = compile_plan(model, schema, horizon=2, steps_per_unit=4, batch_size=3)
    out = plan.run("a", rate=rate)
    _close(out.result, model.solve(initial="a", horizon=2, steps_per_unit=4, rate=rate))
    assert out.totals is None and out.batches == 3


@pytest.mark.native_pallas
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires CUDA")
def test_pallas_plan_reuses_one_executable():
    model = jact.Model(
        states=("a", "b", "c"),
        transitions={
            ("a", "b"): pointwise(lambda t, d, *, age, p: p[0] * jnp.exp(p[1] * age)),
            ("b", "a"): pointwise(lambda t, d: 0.5 * jnp.exp(-d)),
            ("a", "c"): pointwise(lambda t, d, *, age: 1e-4 * jnp.exp(0.08 * age)),
            ("b", "c"): pointwise(lambda t, d, *, age: 2e-4 * jnp.exp(0.08 * age)),
        },
    )
    flows = model.state_space.cashflows(
        {"benefit": cf.StateRate({"b": pointwise(lambda t, d: 1.0 * (d >= 0.25))})}
    )
    age = jnp.linspace(30.0, 60.0, 37, dtype=jnp.float32)
    p = jnp.array([1e-3, 0.05], jnp.float32)
    schema = InputSchema.of(initial_states="a", age=age, p=Shared(p))
    request: dict[str, Any] = dict(
        horizon=3,
        steps_per_unit=12,
        record_every=12,
        cashflows=flows,
        cashflow_views={"pv": cf.Total(terminal=True)},
    )
    plan = compile_plan(
        model, schema, batch_size=16, dtype=jnp.float32, engine="pallas", **request
    )
    for scale in (1.0, 2.0):
        out = plan.run("a", age=age, p=p * scale)
        expected = model.solve(initial="a", age=age, p=Shared(p * scale), **request)
        _close(out.result, expected)
    assert plan.compilations == 1 and plan.executions == 6
    assert "triton" in str(cast(Any, plan._executable).as_text()).lower()

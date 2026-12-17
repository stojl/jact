"""Phase 3.1: one executable for fixed-size batches of a portfolio."""

from __future__ import annotations

from functools import cache
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact.experimental import Exposure, InputSchema, Shared, compile_plan, pointwise
from tests import product_workload as product

N = 11


def _close(a: Any, b: Any) -> None:
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=1e-6)


# Tests share one model so equal reference solves compile once.
@cache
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


def _queries():
    from jact.experimental import Occupancy, Payments, TransitionCount

    discount = pointwise(lambda t: jnp.exp(-0.025 * t))
    return dict(
        occupancy={"all": Occupancy(), "settled": Occupancy(minimum_duration=0.25)},
        payments={
            "pv": Payments(weight=discount, terminal=True),
            "benefits": Payments(components=("benefit",), group_by="state"),
        },
        measures={
            "claims": TransitionCount(("active", "disabled"), terminal=True),
            "time_disabled": Exposure("disabled"),
        },
    )


def test_queries_compile_once_and_update_parameters():
    model, initial, inputs, request = _setup()
    request = {k: v for k, v in request.items() if k != "cashflow_views"}
    plan = compile_plan(model, _schema(inputs), batch_size=4, **request, **_queries())
    solver = jact.experimental.pointwise_solver(model, engine="jax")
    base = product.tables()
    for rates in (
        base,
        # A new table and new coefficients at the same shapes.
        {**base, "recovery": base["recovery"] * 0.7},
        {**base, "occupation": base["occupation"] * 1.4},
    ):
        out = plan.run(initial, **inputs, rates=rates)
        expected = solver.query(
            initial=initial, **request, **_queries(), **inputs, rates=Shared(rates)
        )
        _close(out.result, expected)
        totals = cast(Any, out.totals)
        assert set(totals) == {"pv", "claims"}
        for name in totals:
            flows = {**expected.payments, **expected.measures}
            np.testing.assert_allclose(totals[name], flows[name].sum(), rtol=2e-5)
    assert plan.compilations == 1 and plan.executions == 3 * out.batches
    assert out.result.occupancy["settled"].shape[1] == N


def _chunks(model, shares, durations, inputs, sizes):
    """Host chunks of the portfolio, consumed one at a time."""
    start = 0
    for size in sizes:
        rows = slice(start, start + size)
        initial = model.state_space.initial_distribution(
            {
                "active": {"mass": 1.0 - shares[rows], "duration": 0.0},
                "disabled": {"mass": shares[rows], "duration": durations[rows]},
            },
            normalise=False,
        )
        yield initial, {k: np.asarray(v)[rows] for k, v in inputs.items()}
        start += size


def test_stream_aggregates_without_policy_results():
    model, initial, inputs, request = _setup()
    request = {k: v for k, v in request.items() if k != "cashflow_views"}
    members = product.portfolio(N)
    rows = (
        model,
        np.asarray(members["claim_share"]),
        np.asarray(members["claim_duration"]),
    )

    queries: dict[str, Any] = _queries()
    queries["occupancy"]["duration"] = jact.experimental.Occupancy(weight="duration")
    queries["measures"]["active"] = Exposure("active", terminal=True)
    aggregate = compile_plan(
        model,
        _schema(inputs),
        batch_size=7,
        policy_results=False,
        **request,
        **queries,
    )
    # Outputs of the executable carry no policy axis.
    for leaf in jax.tree.leaves(aggregate._executable.out_info):
        assert 7 not in leaf.shape
    whole = compile_plan(model, _schema(inputs), batch_size=7, **request, **queries)
    expected = whole.run(initial, **inputs, rates=product.tables())
    # Uneven chunks; each chunk's last batch is padded and masked.
    out = aggregate.stream(_chunks(*rows, inputs, (5, 4, 2)), rates=product.tables())
    assert out.result is None and out.batches == 3
    assert aggregate.compilations == 1 and aggregate.executions == 3
    reference = cast(Any, expected.result)
    sums = cast(Any, out.sums)
    assert sums.coordinates("duration") == reference.coordinates("all")
    _close(
        sums.ratio("duration", "all", zero=0),
        expected.sums.ratio("duration", "all", zero=0),
    )
    for name in ("all", "settled", "duration"):
        np.testing.assert_allclose(
            sums.occupancy[name], reference.occupancy[name].sum(1), rtol=2e-5
        )
    for name, value in {**reference.payments, **reference.measures}.items():
        flows = {**sums.payments, **sums.measures}
        axis = 0 if name in ("pv", "claims", "active") else 1
        _close(flows[name], jax.tree.map(lambda x: x.sum(axis), value))
    _close(out.totals, expected.totals)
    incidence = sums.ratio("claims", "active", zero=0.0)
    np.testing.assert_allclose(
        incidence,
        reference.measures["claims"].sum() / reference.measures["active"].sum(),
        rtol=2e-5,
    )
    policy_ratios = reference.ratio("claims", "active", zero=0.0)
    for op, value in (
        ("sum", policy_ratios.sum()),
        ("mean", policy_ratios.mean()),
        ("ratio_of_sums", incidence),
    ):
        _close(reference.ratio("claims", "active", zero=0.0, reduction=op), value)
    assert sums.dimensions("duration") == ("time", "state")
    with pytest.raises(ValueError, match="policy results"):
        sums.ratio("claims", "active", zero=0.0, reduction="mean")
    assert not np.isclose(
        incidence, reference.ratio("claims", "active", zero=0.0).mean()
    )
    # Per-policy results stream to the host in input order.
    streamed = whole.stream(_chunks(*rows, inputs, (6, 5)), rates=product.tables())
    _close(streamed.result, expected.result)
    with pytest.raises(ValueError, match="policy inputs only in chunks"):
        whole.stream(iter(()), age=inputs["age"])


def test_queries_replace_legacy_outputs():
    model, _, inputs, request = _setup()
    with pytest.raises(TypeError, match="Queries replace"):
        compile_plan(model, _schema(inputs), batch_size=4, **request, **_queries())
    request = {k: v for k, v in request.items() if k != "cashflow_views"}
    with pytest.raises(TypeError, match="Queries replace"):
        compile_plan(
            model,
            _schema(inputs),
            batch_size=4,
            probability=None,
            **request,
            **_queries(),
        )
    with pytest.raises(TypeError, match="requires a query"):
        compile_plan(
            model, _schema(inputs), batch_size=4, checkpoint_every=12, **request
        )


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

    from jact.experimental import Occupancy, Payments, TransitionCount

    queries: dict[str, Any] = dict(
        occupancy=Occupancy(),
        payments={"pv": Payments(terminal=True)},
        measures={"onsets": TransitionCount(("a", "b"), terminal=True)},
    )
    request.pop("cashflow_views")
    plan = compile_plan(
        model,
        schema,
        batch_size=16,
        dtype=jnp.float32,
        engine="pallas",
        policy_results=False,
        **request,
        **queries,
    )
    solver = jact.experimental.pointwise_solver(model, engine="jax")
    for scale in (1.0, 2.0):
        out = plan.run("a", age=age, p=p * scale)
        expected = solver.query(
            initial="a", age=age, p=Shared(p * scale), **request, **queries
        )
        sums = cast(Any, out.sums)
        np.testing.assert_allclose(sums.occupancy, expected.occupancy.sum(1), rtol=2e-5)
        for name in ("pv", "onsets"):
            flows = {**expected.payments, **expected.measures}
            np.testing.assert_allclose(
                cast(Any, out.totals)[name], flows[name].sum(), rtol=2e-5
            )
    assert plan.compilations == 1 and plan.executions == 6
    assert "triton" in str(cast(Any, plan._executable).as_text()).lower()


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
def test_prepared_plan_traces_derived_fields(engine):
    """Fields read by pointwise functions are prepared with them, no hand wiring.

    Preparation moves the interpolated tables out of the loop, so the model
    also lowers to Pallas.
    """
    model, initial, inputs, request = _setup()
    plan = compile_plan(
        model, _schema(inputs), batch_size=4, engine=engine, prepare=True, **request
    )
    base = product.tables()
    for rates in (base, {**base, "recovery": base["recovery"] * 0.7}):
        out = plan.run(initial, **inputs, rates=rates)
        expected = model.solve(
            initial=initial, **request, **inputs, rates=Shared(rates)
        )
        for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(out.result)):
            np.testing.assert_allclose(b, a, rtol=3e-5, atol=1e-4)
    assert plan.compilations == 1
    solver = jact.experimental.pointwise_solver(model, engine="jax", prepare=True)
    decision = solver.explain(initial=initial, **request, **inputs, rates=Shared(base))
    reasons = {r["reason"] for r in decision.preparation if r["bytes"]}
    assert "reuse across policies and steps" in reasons  # attained age, cover
    if engine == "pallas":
        assert "triton" in str(cast(Any, plan._executable).as_text()).lower()


def test_tuning_selects_a_measured_candidate_and_caches_it():
    from jact import _compiled

    model, initial, inputs, request = _setup()
    _compiled._TUNED.clear()
    plan = compile_plan(model, _schema(inputs), batch_size=4, tune=True, **request)
    assert plan.compilations == 3 and plan.selected is None
    out = plan.run(initial, **inputs, rates=product.tables())
    expected = model.solve(
        initial=initial, **request, **inputs, rates=Shared(product.tables())
    )
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(out.result)):
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=1e-4)
    records = {r["candidate"]: r for r in plan.tuning}
    assert set(records) == set(_compiled.TUNED_CANDIDATES)
    assert records[plan.selected]["status"] == "selected"
    assert all(r["max_scaled_error"] <= 1e-4 for r in records.values())
    assert all(len(r["samples_ms"]) == 5 for r in records.values())
    # An equivalent plan reuses the winner and compiles once.
    again = compile_plan(model, _schema(inputs), batch_size=4, tune=True, **request)
    assert again.selected == plan.selected and again.compilations == 1
    assert again.tuning == [dict(candidate=plan.selected, status="cached")]

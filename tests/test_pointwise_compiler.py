"""Private scalar program, sampling and placement regressions."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from benchmarks.benchmark_disability import (
    COMPRESSED,
    FULL,
    Tables,
    errors,
    inputs,
    rates,
    schedule,
    value,
)
from jact._pointwise import Domain, Expressions, PreparedRate, compile_rates, policies


@pytest.mark.parametrize(
    "shared,limits", [(False, FULL), (True, FULL), (True, COMPRESSED)]
)
def test_evaluations_and_planned_bytes(shared, limits):
    data = inputs(5)
    decisions = []

    def stage(x, prior, tables):
        bound = rates("automatic", x, prior, tables, shared, limits, 0, decisions)
        arrays = {}
        for fn in bound.values():
            assert isinstance(fn, PreparedRate)
            arrays.update({id(a): a for a in fn.operands})
        return tuple(arrays.values())

    # Count the actual batched operations in the traced preparation, independently
    # of the planner and of array identity in the result.
    program = jax.make_jaxpr(stage)(*data).jaxpr
    width = 13 if limits == COMPRESSED else 360
    expected = [(5,), (5, 360), (width,), (5, 360)]
    assert [
        eq.outvars[0].aval.shape
        for eq in program.eqns
        if eq.primitive.name == "tanh" or eq.params.get("name") == "_interp"
    ] == expected
    assert [v.aval.shape for v in program.outvars] == expected
    assert [row["samples"] for row in decisions if row["bytes"]] == [
        np.prod(shape) for shape in expected
    ]
    assert sum(row["bytes"] for row in decisions) == sum(
        np.prod(shape) * data[0].dtype.itemsize for shape in expected
    )
    if shared:
        assert set(decisions[0]["consumers"]) == {"recovery", "income", "onset"}
        assert set(decisions[1]["consumers"]) == {"recovery", "mortality", "onset"}
        assert decisions[1]["parameters"] == [0, 1]
        assert decisions[2]["parameters"] == [2, 3]
        assert (
            decisions[2]["consumers"]
            == decisions[3]["consumers"]
            == ["recovery", "mortality"]
        )


@pytest.mark.parametrize("limits", [FULL, COMPRESSED])
@pytest.mark.parametrize("queries", [False, True])
def test_shared_gradients(limits, queries):
    data = inputs(4)

    def gradients(mode, block):
        def total(*xs):
            result = value(
                mode,
                "jax",
                *xs,
                shared=True,
                limits=limits,
                block=block,
                queries=queries and mode != "ordinary",
            )
            assert result.cashflows is not None
            pv = result.cashflows["pv"]
            assert isinstance(pv, jax.Array)
            return pv.sum()

        return jax.jit(jax.grad(total, (0, 1, 2)))(*data)

    expected = gradients("ordinary", 0)
    for mode in ("pointwise", "manual", "automatic"):
        actual = gradients(mode, 3)
        for ref, observed in zip(
            jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
        ):
            np.testing.assert_allclose(observed, ref, rtol=1e-4, atol=2e-3)


ENGINES = [
    "jax",
    pytest.param(
        "pallas",
        marks=[
            pytest.mark.native_pallas,
            pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA required"),
        ],
    ),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "limits", [(0.0, 0.0, 0.0), (1.0, 0.25, 2.5), (2.0, None, 0.5)]
)
def test_cutoffs_and_changed_tables(engine, limits):
    x, _, tables = inputs(5)
    prior = jnp.array([0.0, 0.125, 0.5, 1.0 - 0.5 / 12, 2.0])
    fn = partial(value, "automatic", engine, shared=True, limits=limits, block=3)
    exe = jax.jit(fn).lower(x, prior, tables).compile()
    ref = jax.jit(partial(value, "ordinary", "jax", shared=True, limits=limits))
    changed = (*tables[:2], tables[2].at[3].set(1.0), tables[3] + 0.3)
    outputs = []
    for params in (tables, changed):
        result = exe(x, prior, params)
        errors(ref(x, prior, params), result)
        outputs.append(result.probability)
    assert not np.array_equal(*outputs)


@pytest.mark.parametrize("engine", ENGINES)
def test_distinct_sources_shared_grid_and_payment(engine):
    x, p, tables = inputs(3)
    times, plan = schedule(x.dtype, COMPRESSED)
    domains = {
        "a": Domain(plan.intensity, 0, p),
        "b": Domain(plan.intensity, 1, p + 1),
        "pay": Domain(plan.payment, 1, p + 1, True),
    }

    def fn(t, d, x, params):
        return 0.1 * jnp.exp(jnp.interp(d, params[2], params[3]))

    def solve(auto):
        if auto:
            bound = compile_rates(
                dict.fromkeys(domains, fn), domains, x, tables, times, 12
            )
            a, b = bound["a"].operands, bound["b"].operands
            assert a[0] is b[0] and a[1] is not b[1]
            assert bound["pay"].operands[0] is not b[0]
        else:
            bound = dict.fromkeys(
                domains, lambda t, d, **kw: fn(t, d, kw["features"], tables)
            )
        model = jact.Model(
            states=("a", "b"),
            transitions={("a", "b"): bound["a"], ("b", "a"): bound["b"]},
        )
        space = model.state_space
        initial = space.initial_distribution(
            {s: dict(mass=0.5, duration=domains[s].prior) for s in ("a", "b")}
        )
        cash = space.cashflows(
            {
                "income": jact.cashflows.StateRate({"b": bound["pay"]}),
                "lump": jact.cashflows.TransitionLump({("b", "a"): bound["pay"]}),
            }
        )
        solver = jact.experimental.pointwise_solver(
            model, engine=engine if auto else "jax"
        )
        return solver.solve(
            initial=initial,
            horizon=30,
            steps_per_unit=12,
            record_every=12,
            features=x,
            intensity_duration_limit=1.0,
            payment_duration_limit=0.25,
            probability_duration_limit=2.5,
            cashflows=cash,
            cashflow_views={"pv": jact.cashflows.Total(terminal=True)},
        )

    errors(solve(False), solve(True))


def test_parameter_identity_and_rejections():
    x, p, tables = inputs(4)
    times, plan = schedule(x.dtype, FULL)

    def apply(t, d, x, params):
        return jnp.exp(jnp.interp(d, params[0], params[1]))

    def other(t, d, x, params):
        return apply(t, d, x, params[2:])

    callbacks = {"a": apply, "b": other}
    bound = compile_rates(
        callbacks,
        dict.fromkeys(callbacks, Domain(plan.intensity, 0, p)),
        x,
        (*tables[:2], *tables[:2]),
        times,
        12,
    )
    assert bound["a"].operands[0] is not bound["b"].operands[0]
    with pytest.raises(ValueError, match="scalar"):
        Expressions.trace({"vector": lambda t, d, x, params: x}, x, tables)

    def effect(t, d, x, params):
        jax.debug.print("{}", t)
        return d

    with pytest.raises(ValueError, match="pure"):
        Expressions.trace({"effect": effect}, x, tables)


@pytest.mark.parametrize("engine", ENGINES)
def test_grouped_fitted_model(engine):
    """Two competing hazards share a fitted projection with runtime weights."""
    x, p, _ = inputs(5)
    times, plan = schedule(x.dtype, FULL)

    def predict(t, d, row, params):
        z = jnp.dot(row, params["coef"])
        return (0.02 * jnp.exp(z + 0.01 * t), 0.01 * jnp.exp(z - 0.1 * d))

    def solve(params):
        domains = dict.fromkeys(("onset", "death"), Domain(plan.intensity, 0, p))
        bound = compile_rates(
            {("onset", "death"): predict}, domains, x, params, times, 12
        )
        assert bound["onset"].operands[0] is bound["death"].operands[0]
        model = jact.Model(
            states=("a", "b", "c"),
            transitions={("a", "b"): bound["onset"], ("a", "c"): bound["death"]},
        )
        return (
            jact.experimental.pointwise_solver(model, engine=engine)
            .solve(
                initial="a",
                initial_duration=p,
                horizon=30,
                steps_per_unit=12,
                record_every=12,
                features=x,
            )
            .probability
        )

    params = {"coef": jnp.array([0.01, 0.2, -0.1, 0.1])}
    exe = jax.jit(solve).lower(params).compile()
    for scale in (1.0, 1.5):
        updated = jax.tree.map(lambda a: a * scale, params)
        observed = exe(updated)
        # Only state a has exits. Its initial point sees p + elapsed time.
        rates_a, rates_b = jax.vmap(
            lambda row, d: predict(times, d + times, row, updated)
        )(x, p)
        expected = jnp.exp(-jnp.cumsum(rates_a + rates_b, axis=1) / 12)[:, 11::12]
        np.testing.assert_allclose(observed[1:, :, 0], expected.T, rtol=3e-5, atol=2e-6)


def test_diagnostics_for_rejection_and_joint_terms():
    x, p, tables = inputs(2)
    times, plan = schedule(x.dtype, FULL)
    domain = {"bad": Domain(plan.intensity, 0, p)}
    decisions = []
    with pytest.raises(ValueError, match="scalar"):
        compile_rates(
            {"bad": lambda t, d, row, params: row},
            domain,
            x,
            tables,
            times,
            12,
            diagnostics=decisions,
        )
    assert decisions[0]["domain"] == "rejected" and decisions[0]["bytes"] == 0
    decisions.clear()
    compile_rates(
        {"bad": lambda t, d, row, params: jnp.exp(row[0] * t * d)},
        domain,
        x,
        tables,
        times,
        12,
        diagnostics=decisions,
    )
    assert len(decisions) == 1 and decisions[0]["domain"] == "loop"
    assert decisions[0]["operations"][-1] == "exp"


def test_default_blocking_preserves_logical_samples():
    decisions = []

    def stage(x, prior, tables):
        bound = rates("automatic", x, prior, tables, True, FULL, None, decisions)
        fn = bound["recovery"]
        assert isinstance(fn, PreparedRate)
        return fn.operands

    _, _, tables = inputs(1)
    shapes = jax.eval_shape(
        stage,
        jax.ShapeDtypeStruct((8192, 4), tables[0].dtype),
        jax.ShapeDtypeStruct((8192,), tables[0].dtype),
        tables,
    )
    assert [row["block"] for row in decisions if row["bytes"]] == [0, 1024, 0, 1024]
    assert [a.shape for a in shapes] == [(8192,), (8192, 360), (360,), (8192, 360)]


def _branches(t, d, row, params):
    """Fitted-tree-like sum: two duration, two attained-age and two policy terms."""
    age = row[0] + t
    terms = (
        jnp.where(d < 0.5, params[0][0], params[0][1]),
        jnp.where(age < 40.0, params[0][2], params[0][3]),
        jnp.where(row[1] < 0.0, params[0][4], params[0][1]),
        jnp.where(d < 2.0, params[0][3], params[0][0]),
        jnp.where(age < 55.0, params[0][1], params[0][4]),
        jnp.where(row[2] < row[3], params[0][2], params[0][0]),
    )
    return 0.1 * jnp.exp(sum(terms))


def test_sums_are_grouped_by_dependency_class():
    x, p, _ = inputs(6)
    params = (jnp.array([0.1, -0.2, 0.3, -0.1, 0.05]),)
    times, plan = schedule(x.dtype, FULL)
    kinds = {}
    for group in (False, True):
        ir = Expressions.trace({"rate": _branches}, x, params, group)
        kinds[group] = sorted(ir.placements()["rate"].values())
        # The rewritten program computes the same value up to rounding.
        run = ir.project(ir.outputs["rate"])
        for t, d, i in [(0.0, 0.0, 0), (1.5, 0.75, 3), (12.0, 3.0, 5)]:
            np.testing.assert_allclose(
                run(t, d, x[i], *params), _branches(t, d, x[i], params), rtol=1e-6
            )
    assert kinds[False] == [
        "duration",
        "duration",
        "policy",
        "policy",
        "policy_time",
        "policy_time",
    ]
    assert kinds[True] == ["duration", "policy", "policy_time"]

    onset = jact.experimental.pointwise(lambda t, d: 0.2)

    def solve(placement):
        decisions = []
        domain = {"rate": Domain(plan.intensity, 1, p)}
        rate = compile_rates(
            {"rate": _branches},
            domain,
            x,
            params,
            times,
            12,
            diagnostics=decisions,
            engine=placement,
        )["rate"]
        model = jact.Model(
            states=("a", "b"), transitions={("a", "b"): onset, ("b", "a"): rate}
        )
        result = jact.experimental.pointwise_solver(model, engine="jax").solve(
            initial=model.state_space.initial_distribution(
                {"a": dict(mass=0.5, duration=0.0), "b": dict(mass=0.5, duration=p)}
            ),
            horizon=30,
            steps_per_unit=12,
            features=x,
        )
        return result.probability, decisions

    reference = jact.Model(
        states=("a", "b"),
        transitions={
            ("a", "b"): onset,
            ("b", "a"): jact.experimental.pointwise(
                lambda t, d, *, features: _branches(t, d, features, params)
            ),
        },
    )
    expected = reference.solve(
        initial=reference.state_space.initial_distribution(
            {"a": dict(mass=0.5, duration=0.0), "b": dict(mass=0.5, duration=p)}
        ),
        horizon=30,
        steps_per_unit=12,
        features=x,
    ).probability
    # Duration terms split on duration, so exact points read a region table.
    every = [
        "evaluate once per duration region",
        "reuse across duration cells",
        "reuse across policies and steps",
        "reuse across steps and cells",
    ]
    # The JAX rule keeps branch-only time and duration terms in the loop.
    for placement, prepared in ((None, every), ("jax", every[3:4])):
        observed, decisions = solve(placement)
        np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=1e-6)
        # One prepared value per dependency class and sampling domain.
        reasons = [row["reason"] for row in decisions if row["bytes"]]
        assert sorted(reasons) == prepared


def test_jax_placement_keeps_interpolation_prepared():
    x, _, tables = inputs(5)

    def recovery(t, d, row, params):
        age = jnp.interp(row[0] + t, params[0], params[1])
        return jnp.exp(age + jnp.interp(d, params[2], params[3]))

    ir = Expressions.trace({"recovery": recovery}, x, tables)
    for engine in (None, "jax", "pallas"):
        assert sorted(ir.placements(engine)["recovery"].values()) == [
            "duration",
            "policy_time",
        ]
    with pytest.raises(ValueError, match="engine"):
        ir.placements("gpu")


def test_explain_reports_prepared_values():
    x, p, tables = inputs(6)
    decisions = []
    bound: dict = rates("automatic", x, p, tables, True, FULL, 0, decisions)
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): bound["onset"],
            ("active", "dead"): jact.experimental.pointwise(lambda t, d: 0.01),
            ("disabled", "active"): bound["recovery"],
            ("disabled", "dead"): bound["mortality"],
        },
    )
    space = model.state_space
    inputs_ = dict(
        initial=space.initial_distribution(
            {
                "active": {"mass": 0.8, "duration": 0.0},
                "disabled": {"mass": 0.2, "duration": p},
            }
        ),
        horizon=30,
        steps_per_unit=12,
        features=x,
    )
    solver = jact.experimental.pointwise_solver(model, engine="jax")
    without_payment = solver.explain(**inputs_)
    cash = space.cashflows(
        {"income": jact.cashflows.StateRate({"disabled": bound["income"]})}
    )
    decision = solver.explain(**inputs_, cashflows=cash)
    assert [id(r) for r in decision.preparation] != [
        id(r) for r in without_payment.preparation
    ]
    assert sorted(map(id, decision.preparation)) == sorted(map(id, decisions))
    assert decision.preparation_bytes == sum(r["bytes"] for r in decisions) > 0
    plain = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): jact.experimental.pointwise(lambda t, d: 0.1)},
    )
    empty = jact.experimental.pointwise_solver(plain, engine="jax").explain(
        initial="a", horizon=1, steps_per_unit=4, features=x
    )
    assert empty.preparation == () and empty.preparation_bytes == 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("limits", [FULL, COMPRESSED])
def test_public_model_prepares_without_hand_wiring(engine, limits):
    """The solver traces the public model into one graph and prepares it."""
    x, p, tables = inputs(5)
    hand: list = []
    rates("automatic", x, p, tables, True, limits, None, hand)
    solve = jax.jit(partial(value, shared=True, limits=limits), static_argnums=(0, 1))
    reference = solve("automatic", engine, x, p, tables)
    observed = solve("public-prepared", engine, x, p, tables)
    errors(reference, observed)
    errors(solve("ordinary", "jax", x, p, tables), observed)
    # New tables at the same shapes run on the same executable.
    exe = (
        jax.jit(partial(value, "public-prepared", engine, shared=True, limits=limits))
        .lower(x, p, tables)
        .compile()
    )
    changed = (*tables[:2], tables[2].at[3].set(1.0), tables[3] + 0.3)
    updated = exe(x, p, changed)
    errors(solve("ordinary", "jax", x, p, changed), updated)
    assert not np.array_equal(updated.probability, observed.probability)

    # The same decisions and prepared bytes as the hand-wired binding.
    callbacks: dict = rates("public-prepared", x, p, tables, True, limits, None)
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): callbacks["onset"],
            ("disabled", "active"): callbacks["recovery"],
            ("disabled", "dead"): callbacks["mortality"],
        },
    )
    space = model.state_space
    cash = space.cashflows(
        {"income": jact.cashflows.StateRate({"disabled": callbacks["income"]})}
    )
    decision = jact.experimental.pointwise_solver(
        model, engine="jax", prepare=True
    ).explain(
        initial=space.initial_distribution(
            {
                "active": {"mass": 0.8, "duration": 0.0},
                "disabled": {"mass": 0.2, "duration": p},
            }
        ),
        horizon=30,
        steps_per_unit=12,
        features=x,
        tables=jact.experimental.Shared(Tables(*tables)),
        intensity_duration_limit=limits[0],
        payment_duration_limit=limits[1],
        probability_duration_limit=limits[2],
        cashflows=cash,
    )
    assert decision.preparation_bytes == sum(r["bytes"] for r in hand)
    assert sorted(r["reason"] for r in decision.preparation if r["bytes"]) == sorted(
        r["reason"] for r in hand if r["bytes"]
    )


def test_policy_blocks_count_rows_of_input_trees():
    # A dict of policy inputs has one key but many policies.
    x = {"features": jnp.ones((8, 2))}
    program = jax.make_jaxpr(
        lambda x: policies(lambda row: row["features"].sum(), x, 4)
    )(x)
    assert any(eq.primitive.name == "scan" for eq in program.jaxpr.eqns)


def test_regional_cuts_are_exact_at_and_between_thresholds():
    """Duration splits read a region table instead of a policy-by-step array."""
    x, p, _ = inputs(4)
    params = (jnp.array([0.1, -0.2, 0.3, -0.1, 0.05]),)
    times, plan = schedule(x.dtype, FULL)
    decisions: list = []
    rate = compile_rates(
        {"rate": _branches},
        {"rate": Domain(plan.intensity, 1, p)},
        x,
        params,
        times,
        12,
        diagnostics=decisions,
    )["rate"]
    (regions,) = [f for f in rate.factors if f.kind == "regions"]
    assert regions.points is None and regions.regions is not None
    np.testing.assert_array_equal(regions.regions[0], [0.5, 2.0])
    stored = [
        r for r in decisions if r["reason"] == "evaluate once per duration region"
    ]
    # One value per interval and per threshold; thresholds are shared.
    assert stored and all(r["samples"] == 2 * 2 + 1 for r in stored)
    t = jnp.asarray(0.5 / 12, x.dtype)
    context = plan.intensity.point(1)
    below, above = jnp.nextafter(0.5, -1.0), jnp.nextafter(0.5, 3.0)
    for durations in ([0.0, 0.5, below, above], [1.0, 2.0, 2.5, 30.0]):
        d = jnp.asarray(durations, x.dtype)
        observed = rate.evaluate(context, t, d[:, None], x)[:, 0]
        expected = jax.vmap(lambda u, row: _branches(t, u, row, params))(d, x)
        np.testing.assert_allclose(observed, expected, rtol=2e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nested_duration_splits_in_public_solve(dtype):
    from jax.experimental import enable_x64

    with enable_x64(dtype == jnp.float64):
        _check_nested_splits(dtype)


def _check_nested_splits(dtype):
    from jact.experimental import Shared, pointwise, pointwise_solver

    @jax.jit
    def split(u, table):
        return table[(u < 1).astype(jnp.int32)]

    @pointwise
    def rate(t, d, *, scale, table):
        return scale * split(d, table) + split(2 * d, table)

    model = jact.Model(
        states=("a", "b", "c"),
        transitions={
            ("a", "b"): rate,
            ("a", "c"): pointwise(lambda t, d: 0.03),
        },
    )
    thresholds = jnp.array([0.5, 1.0], dtype)
    d = jnp.concatenate(
        (
            jnp.nextafter(thresholds, -jnp.inf),
            thresholds,
            jnp.nextafter(thresholds, jnp.inf),
        )
    )
    prior = d - 0.125
    np.testing.assert_array_equal(prior + 0.125, d)
    space = model.state_space
    args: dict[str, Any] = dict(
        initial=space.initial_distribution({"a": {"mass": 1.0, "duration": prior}}),
        horizon=1,
        steps_per_unit=4,
        scale=jnp.ones_like(d),
        table=Shared(jnp.array([0.1, 0.4], dtype)),
        cashflows=space.cashflows({"income": jact.cashflows.StateRate({"a": rate})}),
    )
    solver = pointwise_solver(model, engine="jax", prepare=True)
    records = solver.explain(**args).preparation
    assert any(r["reason"] == "evaluate once per duration region" for r in records)
    assert any(r["reason"] == "share exact durations within a source" for r in records)
    actual = solver.solve(**args)
    expected = pointwise_solver(model, engine="jax").solve(**args)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == dtype
        np.testing.assert_allclose(a, b, rtol=float(10 * jnp.finfo(dtype).eps))


def test_no_cut_keeps_pointwise_evaluation():
    from jact.experimental import pointwise, pointwise_solver

    model = jact.Model(
        states=("a", "b"),
        transitions={
            ("a", "b"): pointwise(lambda t, d, *, x: 0.1 * jnp.sin((x + t) * d) ** 2),
            ("b", "a"): pointwise(lambda t, d: 0.2),
        },
    )
    decision = pointwise_solver(model, engine="jax", prepare=True).explain(
        initial="a", horizon=1, steps_per_unit=4, x=jnp.ones(3)
    )
    assert decision.preparation == ()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("assignment", ["groups", "exits"])
def test_automatic_group_preparation(engine, assignment):
    from jact.experimental import Shared, pointwise, pointwise_solver

    @pointwise
    def hazards(t, d, *, risk, weights):
        z = jnp.dot(risk, weights)
        values = [0.02 * jnp.exp(z + 0.01 * t), 0.01 * jnp.exp(z - 0.1 * d)]
        if assignment == "groups":
            values.insert(0, 0.03 + t)
        return jnp.stack(values)

    edges = [("a", "b"), ("a", "c")]
    if assignment == "groups":
        # The unreachable source occupies slot zero in the full model.
        edges.insert(0, ("x", "c"))
        model = jact.StateSpace(states=("a", "b", "c", "x"), transitions=edges).build(
            groups={hazards: edges}
        )
    else:
        model = jact.StateSpace(states=("a", "b", "c"), transitions=edges).build(
            exits={"a": hazards}
        )
    x = jnp.arange(10, dtype=jnp.float32).reshape(5, 2) / 10
    w = jnp.array([0.1, 0.2], x.dtype)
    args: dict[str, Any] = dict(
        initial="a", horizon=2, steps_per_unit=4, initial_duration=x[:, 0], risk=x
    )
    solver = pointwise_solver(model, engine=engine, prepare=True)
    records = solver.explain(**args, weights=Shared(w)).preparation
    assert any(
        set(r["consumers"]) == {"intensity 0 1", "intensity 0 2"} for r in records
    )
    exe = jax.jit(lambda w: solver.solve(**args, weights=Shared(w))).lower(w).compile()
    for weights in (w, -w):
        expected = model.solve(**args, weights=Shared(weights))
        for a, b in zip(
            jax.tree.leaves(exe(weights)), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)

"""Private scalar program, sampling and placement regressions."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from benchmarks.benchmark_disability import (
    COMPRESSED,
    FULL,
    errors,
    inputs,
    rates,
    schedule,
    value,
)
from jact._pointwise import Domain, Expressions, PreparedRate, compile_rates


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

"""Compiler validation by computational structure (M1 §6.7), on small programs.

Each case is a structure, not a model family: additive and multiplicative
forms, nonlinear compositions, all eight dependency classes, sharing across
outputs, nested programs and inseparable joint functions. Most tests trace and
analyze only, so they run in the fast loop.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jact._analysis import AXIS_NAMES, Analysis, Constant
from jact._pointwise import Expressions
from jact._rewrite import REASSOCIATE, STRICT
from jact._sampling import Context

X = jnp.ones((3, 2), jnp.float32)
TABLES = (jnp.array([0.5, 1.5], jnp.float32), jnp.array([2.0], jnp.float32))


def analysis(callbacks, group=True, contexts=None) -> Analysis:
    return Expressions.trace(callbacks, X, TABLES, group).analysis(contexts)


def output(a: Analysis, name: str):
    return a[a.outputs[name]]


def test_all_eight_dependency_classes():
    def classes(t, d, row, params):
        g = params[0][0] * params[1][0]  # parameters only: global
        return (
            jnp.sin(g),
            jnp.sin(t),
            jnp.sin(d),
            jnp.sin(row[0]),
            jnp.sin(t * d),
            jnp.sin(t * row[1]),
            jnp.sin(d * row[0]),
            jnp.sin(t * d * row[1]),
        )

    names = ("g", "t", "d", "p", "td", "tp", "dp", "tdp")
    a = analysis({names: classes})
    expected = {
        "g": set(),
        "t": {"time"},
        "d": {"duration"},
        "p": {"policy"},
        "td": {"time", "duration"},
        "tp": {"time", "policy"},
        "dp": {"duration", "policy"},
        "tdp": {"time", "duration", "policy"},
    }
    assert {n: set(output(a, n).dependencies) for n in names} == expected
    assert output(a, "g").parameters == (0, 1)
    assert output(a, "t").parameters == ()
    assert set(AXIS_NAMES) == {"time", "duration", "policy"}


def test_additive_terms_group_by_class_without_a_link():
    def additive(t, d, row, params):
        return (
            jnp.interp(d, params[0], params[0])
            + 0.3 * row[0]
            + jnp.interp(d + 1.0, params[0], params[0])
            + 0.1 * row[1]
        )

    grouped = analysis({"rate": additive})
    plain = analysis({"rate": additive}, group=False)
    # Grouping leaves one sum per dependency class among the candidates.
    sums = [
        a
        for a in grouped.candidates()
        if a.primitive == "add" and a.var in grouped.program.eqns[a.index].outvars
    ]
    assert {frozenset(a.dependencies) for a in sums} >= {
        frozenset({"duration"}),
        frozenset({"policy"}),
    }
    assert len(plain.candidates()) >= len(grouped.candidates()) - 2


def test_multiplicative_factors_are_separate_candidates():
    def product(t, d, row, params):
        return jnp.exp(row[0] * params[1][0]) * jnp.interp(d, params[0], params[0])

    a = analysis({"rate": product})
    classes = {frozenset(c.dependencies) for c in a.candidates()}
    assert frozenset({"policy"}) in classes and frozenset({"duration"}) in classes
    interp = [c for c in a.candidates() if c.lookup]
    assert interp and all(c.dependencies == {"duration"} for c in interp)


def test_shared_subexpression_names_every_consumer():
    def shared(t, d, row, params):
        score = jnp.tanh(row[0] * params[1][0] + row[1])
        return jnp.exp(score + 0.1 * t), 2.0 * score * d

    a = analysis({("hazard", "payment"): shared})
    (score,) = [c for c in a.candidates() if c.primitive == "tanh"]
    assert score.consumers == {"hazard", "payment"}
    assert score.dependencies == {"policy"} and score.parameters == (1,)
    assert output(a, "hazard").candidate is False  # outputs are never cut


def test_inseparable_joint_function_has_one_class():
    def joint(t, d, row, params):
        return jnp.exp(row[0] * t * d)

    a = analysis({"rate": joint})
    (link,) = [c for c in a.annotations if c.primitive == "exp"]
    (argument,) = link.operands
    # Partial products have smaller classes; the argument of the link needs all.
    assert a[argument].dependencies == {"time", "duration", "policy"}
    # Nothing in the full class can be prepared, so the loop keeps it all.
    assert Expressions.trace({"rate": joint}, X, TABLES).placements()["rate"] == {}


def test_nested_calls_keep_their_boundary_and_precise_dependencies():
    @jax.jit
    def inner(row, params):
        return jnp.sum(row * params[0])

    def nested(t, d, row, params):
        return jnp.exp(inner(row, params) + 0.1 * d)

    a = analysis({"rate": nested})
    (call,) = [c for c in a.annotations if c.primitive in ("jit", "pjit")]
    assert call.heavy and call.dependencies == {"policy"}
    # The body reads only the first parameter leaf; it stays one equation.
    assert call.parameters == (0,) and call.operations == 1


def test_multi_output_calls_and_conditionals_split_dependencies():
    @jax.jit
    def pair(row, d):
        return row[0] * 2.0, d + 1.0

    def model(t, d, row, params):
        policy, duration = pair(row, d)
        branch = jax.lax.cond(t > 1.0, lambda z: z * params[1][0], lambda z: z, d)
        return policy, duration, branch

    a = analysis({("p", "d", "b"): model})
    assert output(a, "p").dependencies == {"policy"}
    assert output(a, "d").dependencies == {"duration"}
    # The predicate reads time; either branch reads duration and a parameter.
    assert output(a, "b").dependencies == {"time", "duration"}
    assert output(a, "b").parameters == (1,)


def test_static_loop_reads_captured_inputs():
    def looped(t, d, row, params):
        return jax.lax.fori_loop(0, 3, lambda i, x: x * row[0], d)

    a = analysis({"rate": looped})
    assert output(a, "rate").dependencies == {"duration", "policy"}


@pytest.mark.parametrize("length", [0, 1, 2, 101, 1000000])
def test_scan_tracks_replaced_carry_and_all_stacked_reads(length):
    def model(t, d, row, params):
        def step(state, item):
            a, b = state["pair"]
            return {"pair": (b, a), "last": item}, (a, item * params[1][0])

        state, (history, scaled) = jax.lax.scan(
            step,
            {"pair": (t, d), "last": t},
            jnp.broadcast_to(row[0], (length,)),
            reverse=True,
        )
        return *state["pair"], state["last"], history.sum(), scaled.sum()

    a = analysis({("a", "b", "last", "history", "scaled"): model}, group=False)
    assert output(a, "a").dependencies == ({"duration"} if length % 2 else {"time"})
    assert output(a, "b").dependencies == ({"time"} if length % 2 else {"duration"})
    assert output(a, "last").dependencies == ({"policy"} if length else {"time"})
    assert output(a, "history").dependencies == set(("time", "duration")[:length])
    assert output(a, "scaled").dependencies == ({"policy"} if length else set())
    assert output(a, "scaled").parameters == ((1,) if length else ())


def test_static_loop_splits_carry_but_dynamic_loop_is_opaque():
    def model(t, d, row, params):
        def step(i, pair):
            return pair[0] + row[0], pair[1] + t

        initial = (row[1], d)
        fixed = jax.lax.fori_loop(0, 3, step, initial)
        dynamic = jax.lax.fori_loop(0, t.astype(jnp.int32), step, initial)
        return (*fixed, *dynamic)

    a = analysis({("p", "td", "x", "y"): model})
    assert output(a, "p").dependencies == {"policy"}
    assert output(a, "td").dependencies == {"time", "duration"}
    for key in ("x", "y"):
        assert output(a, key).dependencies == set(AXIS_NAMES)


@pytest.mark.parametrize("payment", [False, True])
def test_contexts_follow_consumer_domains(payment):
    grid = Context("grid", "mid")
    contexts = {"rate": frozenset({grid, Context("point", "mid", None, 1)})}
    if payment:
        contexts["rate"] |= {Context("arrival", "mid", state=1)}

    def rate(t, d, row, params):
        return jnp.exp(jnp.interp(d, params[0], params[0]) + row[0])

    a = analysis({"rate": rate}, contexts=contexts)
    assert all(c.contexts == contexts["rate"] for c in a.annotations if c.consumers)


def test_depth_and_operations_measure_the_cone():
    def chain(t, d, row, params):
        x = row[0]
        for _ in range(4):
            x = jnp.sin(x)
        return x + d

    a = analysis({"rate": chain})
    sines = [c for c in a.annotations if c.primitive == "sin"]
    first = sines[0]
    assert [c.depth - first.depth for c in sines] == [0, 1, 2, 3]
    assert [c.operations - first.operations for c in sines] == [0, 1, 2, 3]
    assert first.depth == first.operations > 1  # indexing the row comes first


# --- Floating-point policy and rewrites (M1 §6.3) ---------------------------


def _mixed(t, d, row, params):
    # Factors and terms alternate between the policy and duration classes.
    factor = (row[0] + 1.0) * jnp.exp(-d) * (row[1] + 2.0) * (d + 3.0)
    return factor + jnp.sin(row[0]) + jnp.cos(d) + jnp.sin(row[1]) + jnp.cos(2 * d)


def test_strict_policy_keeps_written_order():
    strict = Expressions.trace({"rate": _mixed}, X, TABLES, numerics=STRICT)
    plain = Expressions.trace({"rate": _mixed}, X, TABLES, group=False)
    assert strict.grouped == {} and plain.grouped == {}
    assert [eq.primitive for eq in strict.program.eqns] == [
        eq.primitive for eq in plain.program.eqns
    ]


def test_reassociation_groups_sums_and_products_by_class():
    ir = Expressions.trace({"rate": _mixed}, X, TABLES, numerics=REASSOCIATE)
    a = ir.analysis()
    partial = {
        (ir.program.eqns[a[v].index].primitive.name, frozenset(a[v].dependencies))
        for v in ir.grouped
    }
    # One partial product and one partial sum per class.
    assert {
        ("mul", frozenset({"policy"})),
        ("mul", frozenset({"duration"})),
        ("add", frozenset({"policy"})),
        ("add", frozenset({"duration"})),
    } <= partial
    run = ir.project(ir.outputs["rate"])
    for t, d, i in [(0.0, 0.25, 0), (1.5, 2.0, 2)]:
        t, d = jnp.float32(t), jnp.float32(d)
        np.testing.assert_allclose(
            run(t, d, X[i], *TABLES), _mixed(t, d, X[i], TABLES), rtol=1e-6
        )


def test_constant_folding_is_exact_including_nan_and_infinity():
    def constants(t, d, row, params):
        return (
            row[0] * jnp.exp(jnp.float32(0.3)),
            row[0] + jnp.log(jnp.float32(0.0)),
            d * (jnp.float32(0.0) / jnp.float32(0.0)),
        )

    ir = Expressions.trace({("a", "b", "c"): constants}, X, TABLES)
    names = [eq.primitive.name for eq in ir.program.eqns]
    assert "exp" not in names and "log" not in names and "div" not in names
    t, d = jnp.float32(0.0), jnp.float32(0.5)
    for label, expected in zip("abc", constants(t, d, X[0], TABLES)):
        observed = ir.project(ir.outputs[label])(t, d, X[0], *TABLES)
        np.testing.assert_array_equal(observed, expected)  # NaN equals NaN here


def test_interning_needs_equal_operands_and_typed_constants():
    def repeated(t, d, row, params):
        x = row[0]
        return (
            jnp.sin(x) + jnp.sin(x),
            (x + jnp.float32(1.0)) * (x + jnp.float32(1.0)),
            x + jnp.float32(1.0000001),
        )

    ir = Expressions.trace({("a", "b", "c"): repeated}, X, TABLES, numerics=STRICT)
    names = [eq.primitive.name for eq in ir.program.eqns]
    # Equal operands and constants merge; a different constant does not.
    assert names.count("sin") == 1 and names.count("add") == 3


def test_gradients_flow_through_extracted_programs():
    def rate(t, d, row, params):
        return jnp.exp(row[0] * params[1][0]) * jnp.interp(d, params[0], params[0])

    ir = Expressions.trace({"rate": rate}, X, TABLES)
    cut = next(c.var for c in ir.analysis().candidates() if c.lookup)
    prepared = ir.project(cut)
    residual = ir.project(ir.outputs["rate"], (cut,))

    def split(params):
        value = prepared(jnp.float32(0.0), jnp.float32(0.75), X[0], *params)
        return residual(jnp.float32(0.0), jnp.float32(0.75), X[0], *params, value)

    expected = jax.grad(lambda p: rate(jnp.float32(0.0), jnp.float32(0.75), X[0], p))(
        TABLES
    )
    observed = jax.grad(split)(TABLES)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(observed)):
        np.testing.assert_allclose(b, a, rtol=1e-6)


# --- Exact evaluation domains (M1 §6.5) -------------------------------------


def test_comparisons_make_values_regional_in_an_axis():
    def split(t, d, row, params):
        take = jnp.isnan(d) | (d < 0.5)
        tree = jnp.where(take, params[0][0], params[0][1])
        step = jnp.where(d >= params[1][0], 1.0, 0.0)  # a runtime threshold
        return tree + step, jnp.exp(-d) * tree, jnp.where(t < 3.0, row[0], 0.0)

    a = analysis({("regional", "smooth", "time"): split}, group=False)
    regional = output(a, "regional").regional
    assert set(regional) == {"duration"}
    thresholds = regional["duration"]
    assert Constant(0.5, "float32") in thresholds
    assert len(thresholds) == 2  # 0.5 and the parameter leaf
    # A smooth function of duration has no regions.
    assert "duration" not in output(a, "smooth").regional
    assert set(output(a, "time").regional) == {"time"}


def test_nested_comparisons_require_original_coordinates():
    split = jax.jit(lambda u: u < 1)
    nested = jax.jit(lambda d: (split(d), split(2 * d)))
    a = analysis({("direct", "scaled"): lambda t, d, x, params: nested(d)})
    assert {c.value for c in output(a, "direct").regional["duration"]} == {1}
    assert "duration" not in output(a, "scaled").regional


@pytest.mark.slow
def test_local_vector_cuts_across_all_classes_and_sampling_contexts():
    @jax.jit
    def inner(t, d, x, w):
        return sum(
            jnp.sin(z).sum()
            for z in (w, w + t, w + d, x, x + t, x + d, w + t * d, x + t * d)
        )

    def rate(t, d, x, params):
        return inner(t, d, x, params[0]) + inner(2 * t, d, x, params[0])

    ir = Expressions.trace({"rate": rate}, X, TABLES, group=False)
    # Open one of two calls to the same body, leaving the other intact.
    ir = ir.open_call(0)
    candidates = [a for a in ir.analysis().candidates() if a.primitive == "sin"]
    assert len({c.dependencies for c in candidates}) == 8
    assert all(c.shape == (2,) for c in candidates)
    x = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
    t = jnp.float32(0.75)
    for d in (
        jnp.array([[0.25, 0.75]], x.dtype),
        jnp.array([[0.5], [1.0], [1.5]], x.dtype),
        jnp.array([[0.25]], x.dtype),
        jnp.array([[0.0]], x.dtype),
    ):
        expected = jax.vmap(
            lambda row, ds: jax.vmap(lambda u: rate(t, u, row, TABLES))(ds)
        )(x, jnp.broadcast_to(d, (len(x), d.shape[1])))
        for cut in [None, *(a.var for a in candidates)]:
            actual = ir.at_step("rate", cut=cut)(t, d, x, TABLES)
            np.testing.assert_allclose(actual, expected, rtol=2e-6)
        joint = next(a for a in candidates if len(a.dependencies) == 3)
        tiled = ir.at_step("rate", cut=joint.var, block=2)(t, d, x, TABLES)
        np.testing.assert_allclose(tiled, expected, rtol=2e-6)


def test_local_costs_distinguish_exact_points_and_grid_reuse():
    from jact._physical import local_placements

    def rate(t, d, row, p):
        return jnp.sin(p[0] + d).sum() * row[0]

    a = analysis({"rate": rate})
    v = next(c.var for c in a.candidates() if c.primitive == "sin")

    def options(shared):
        plans = local_placements(a, "rate", 7, 3, shared_grid=shared, blocks=(0, 2))
        assert plans[0].cut is None
        return [r for r in plans if r.cut == v]

    grid, tiled = options(True)
    assert grid.peak_bytes == tiled.peak_bytes == 3 * 2 * 4
    assert grid.evaluations == 3 and grid.uses == 21
    exact, tiled = options(False)
    assert exact.write_bytes == tiled.write_bytes == exact.read_bytes == 21 * 2 * 4
    assert tiled.peak_bytes == 2 * 3 * 2 * 4


def test_solve_costs_share_policy_across_clocks_and_consumers():
    from jact._physical import policy_cut, solve_costs

    def rates(t, d, x, w):
        z = jnp.tanh(x * w[0])
        return (z + jnp.sin(t + d)).sum(), (z * d).sum()

    a = analysis({("rate", "payment"): rates})
    calls = [
        ("rate", Context("grid", "mid"), 4),
        ("rate", Context("point", "mid", state=0), 1),
        ("payment", Context("grid", "left"), 2),
    ]
    costs = solve_costs(a, 7, 360, calls, engine="jax", block=3)
    cut = policy_cut(a, costs)
    assert a[cut].primitive == "tanh"
    prepared = next(c for c in costs if c.cut == cut)
    assert prepared.evaluations == 7 and prepared.uses == 7 * 360 * 7
    assert prepared.peak_bytes == prepared.write_bytes == 7 * 8
    assert prepared.read_bytes == prepared.uses * 8
    local = next(c for c in costs if a[c.cut].primitive == "sin")
    assert local.evaluations == 360 * (4 + 7)
    assert local.peak_bytes == 4 * 4
    gpu = solve_costs(a, 7, 360, calls, engine="pallas")
    inline = next(c for c in gpu if c.cut == local.cut)
    assert inline.evaluations == inline.uses == 360 * 7 * 5
    assert inline.peak_bytes == inline.write_bytes == inline.read_bytes == 0
    assert prepared in gpu


def test_strict_layout_rewrites_preserve_axes_and_stack_dependencies():
    def outputs(t, d, x, w):
        y = jnp.broadcast_to(jnp.broadcast_to(x, (1, 2)), (4, 2))
        values = jnp.stack([jnp.sin(t), jnp.sum(y), d])
        return values[1], values[0], values[2]

    ir = Expressions.trace({("p", "t", "d"): outputs}, X, TABLES, group=False)
    a = ir.analysis()
    assert output(a, "p").dependencies == {"policy"}
    assert output(a, "t").dependencies == {"time"}
    assert ir.outputs["d"] == ir.program.invars[1]
    assert [eq.primitive.name for eq in ir.program.eqns].count("broadcast_in_dim") == 1
    for label, expected in zip(
        ("p", "t", "d"), outputs(0.0, -0.0, X[0], TABLES), strict=True
    ):
        actual = ir.project(ir.outputs[label])(0.0, -0.0, X[0], *TABLES)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_equal(np.signbit(actual), np.signbit(expected))


def test_reductions_cancel_only_redundant_broadcast_axes():
    from jax.core import eval_jaxpr

    from jact._rewrite import simplify_layout

    def reductions(x):
        repeated = jnp.broadcast_to(x, (2, 2))
        return (
            jnp.max(repeated, axis=0),
            jnp.min(repeated, axis=1),
            jnp.sum(repeated, axis=0),
            jnp.sum(x[None, :], axis=0),
            jnp.all(jnp.broadcast_to(x > 0, (3, 2)), axis=0),
            jnp.any(jnp.broadcast_to(x > 0, (0, 2)), axis=0),
        )

    x = jnp.array([-2, 3], dtype=jnp.int32)
    program = simplify_layout(jax.make_jaxpr(reductions)(x).jaxpr)
    remaining = [
        eq.primitive.name
        for eq in program.eqns
        if eq.primitive.name.startswith("reduce_")
    ]
    assert remaining == ["reduce_min", "reduce_sum", "reduce_or"]
    actual = eval_jaxpr(program, (), x)
    np.testing.assert_array_equal(actual, reductions(x))


@pytest.mark.parametrize("subtract", [False, True])
def test_bounded_product_rewrites_and_gradients(subtract):
    dtype = jnp.result_type(float)
    rows = jnp.ones((2, 1), dtype)

    def products(t, d, row, params):
        x, y = jnp.tanh(t), jnp.tanh(d)
        common = jnp.minimum(jnp.maximum(row[0], 1.0), 3.0)
        first = common * (x + 2.0)
        factored = (
            first - (y - 2.0) * common if subtract else first + (y + 2.0) * common
        )
        return factored, jnp.exp(x) * jnp.exp(y)

    def trace(policy):
        return Expressions.trace({("a", "b"): products}, rows, (), numerics=policy)

    strict, fast = trace(STRICT), trace(REASSOCIATE)
    for ir, mul, exp in ((strict, 3, 2), (fast, 1, 1)):
        ops = [e.primitive.name for e in ir.program.eqns]
        assert ops.count("mul") == mul and ops.count("exp") == exp
        assert set(ir.grouped) <= {a.var for a in ir.analysis().annotations}

    args = (dtype.type(0.4), dtype.type(-0.2), rows[0] * 1.5)
    tol = 1e-12 if dtype == jnp.float64 else 2e-6
    for name in ("a", "b"):

        def evaluate(ir):
            fn = ir.project(ir.outputs[name])
            return jax.jit(jax.value_and_grad(fn, (0, 1, 2)))(*args)

        for x, y in zip(
            jax.tree.leaves(evaluate(fast)),
            jax.tree.leaves(evaluate(strict)),
            strict=True,
        ):
            np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def test_unknown_extreme_and_cancelling_products_are_kept():
    def unsafe(t, d, row, params):
        x = jnp.tanh(t) + 2.0
        y = jnp.tanh(d) + 2.0
        return (
            jnp.exp(t) * jnp.exp(d),
            jnp.exp(x + 1000.0) * jnp.exp(y - 1000.0),
            x * y - x * 2.0,
            y * 1e30 + 1e30 * x,
            y * 1e-30 + 1e-30 * x,
            t * x + t * y,
        )

    ir = Expressions.trace({tuple("abcdef"): unsafe}, X, (), numerics=REASSOCIATE)
    ops = [e.primitive.name for e in ir.program.eqns]
    assert ops.count("exp") == 4 and ops.count("mul") == 10
    run = ir.project(ir.outputs["a"])
    for t, d in ((1000, -1000), (-1000, 0), (np.inf, -np.inf), (np.nan, 1)):
        t, d = jnp.float32(t), jnp.float32(d)
        np.testing.assert_array_equal(run(t, d, X[0]), jnp.exp(t) * jnp.exp(d))


def test_rewrites_respect_live_outputs_and_remove_dead_uses():
    def outputs(t, d, row, params):
        a, b = jnp.exp(jnp.tanh(t)), jnp.exp(jnp.tanh(d))
        _ = jnp.sin(b)
        return a, a * b, jnp.squeeze(jnp.broadcast_to(row, (1, 2)), 0)[0]

    ir = Expressions.trace({("a", "ab", "row"): outputs}, X, (), numerics=REASSOCIATE)
    ops = [e.primitive.name for e in ir.program.eqns]
    assert ops.count("exp") == 2 and ops.count("mul") == 1
    assert "sin" not in ops and "broadcast_in_dim" not in ops


def test_exponential_bounds_follow_precision_and_propagate_nan():
    dtype = jnp.result_type(float)
    limit = 340.0 if dtype == jnp.float64 else 40.0
    rows = jnp.ones((2, 1), dtype)

    def products(t, d, row, params):
        x, y = jnp.tanh(t), jnp.tanh(d)
        return (
            jnp.exp(x + (limit - 1)) * jnp.exp(y + (limit - 1)),
            jnp.exp(x - (limit - 1)) * jnp.exp(y - (limit - 1)),
            jnp.exp(x + limit) * jnp.exp(y - limit),
        )

    ir = Expressions.trace({("high", "low", "outside"): products}, rows, ())
    ops = [e.primitive.name for e in ir.program.eqns]
    assert ops.count("exp") == 4 and ops.count("mul") == 1
    for name, value in (("high", np.inf), ("low", -np.inf)):
        run = ir.project(ir.outputs[name])
        t = dtype.type(value)
        result = run(t, t, rows[0])
        assert np.isfinite(result) and result >= np.finfo(dtype).tiny
        assert np.isnan(run(dtype.type(np.nan), t, rows[0]))

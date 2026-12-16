"""Compiler validation by computational structure (M1 §6.7), on small programs.

Each case is a structure, not a model family: additive and multiplicative
forms, nonlinear compositions, all eight dependency classes, sharing across
outputs, nested programs and inseparable joint functions. Tests trace and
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


def test_loops_stay_opaque():
    def looped(t, d, row, params):
        return jax.lax.fori_loop(0, 3, lambda i, x: x * row[0], d)

    a = analysis({"rate": looped})
    assert output(a, "rate").dependencies == {"duration", "policy"}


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
    for label, expected in zip("abc", constants(0.0, 0.5, X[0], TABLES)):
        observed = ir.project(ir.outputs[label])(0.0, 0.5, X[0], *TABLES)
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
        value = prepared(0.0, 0.75, X[0], *params)
        return residual(0.0, 0.75, X[0], *params, value)

    expected = jax.grad(lambda p: rate(0.0, 0.75, X[0], p))(TABLES)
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

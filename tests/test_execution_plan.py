"""Contract checks shared between the reference and pointwise paths."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact import probability as pr
from jact._cashflow_ir import (
    ComponentSource,
    ComponentSumSource,
    KindSource,
    StateSource,
    TotalSource,
)
from jact._planning import PointSource, prepare_solve
from jact.solver import scan_variant


def _tiles(fn, size):
    ages = jnp.arange(5) + 35
    durations = jnp.arange(7)[None, :] / 4
    expected = fn(ages, durations)
    order = np.array([3, 0, 4, 2, 1])
    rows = []
    for i in range(0, len(order), size):
        policy = ages[order[i : i + size]]
        rows.append(
            jnp.concatenate(
                [
                    fn(policy, durations[:, k : k + size])
                    for k in range(0, durations.size, size)
                ],
                axis=1,
            )
        )
    actual = jnp.concatenate(rows)[np.argsort(order)]
    assert actual.shape == expected.shape
    return np.allclose(expected, actual)


@pytest.mark.parametrize("size", [1, 2, 3])
def test_locality_is_a_promise_not_an_output_shape(size):
    assert _tiles(lambda age, d: age[:, None] * jnp.exp(-d), size)
    assert not _tiles(lambda age, d: age[:, None] + jnp.full_like(d, d.mean()), size)
    assert not _tiles(lambda age, d: age[:, None] / age.mean() + d, size)


@pytest.mark.parametrize("pair,grow", [(True, False), (False, True), (True, True)])
def test_scan_variants_keep_logical_grid(pair, grow):
    def fn(t, d, **kw):
        return 0.1 * (1 + d.mean() + d + (d >= 0.5))

    model = jact.Model(
        states=("a", "b"),
        transitions={
            ("a", "b"): fn,
            ("b", "a"): fn,
        },
    )
    kwargs: dict[str, Any] = dict(
        initial="b",
        horizon=5,
        steps_per_unit=8,
        record_every=4,
        cashflows=model.state_space.cashflows({"pay": cf.StateRate({"a": fn})}),
        cashflow_views={"total": cf.Total(terminal=True), "raw": cf.Raw()},
    )
    expected = model.solve(**kwargs)
    plan, inputs, placement = prepare_solve(model, **kwargs)
    actual = scan_variant(plan, inputs, placement, pair=pair, grow=grow)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=3e-5)


def test_progressive_scans_reject_duration_outputs():
    model = jact.Model(
        states=("a", "b"),
        transitions={
            ("a", "b"): lambda t, d, **kw: 0.1,
        },
    )
    plan, inputs, placement = prepare_solve(
        model, "a", 1, 4, probability=jact.probability.Full()
    )
    with pytest.raises(ValueError, match="marginal"):
        scan_variant(plan, inputs, placement, pair=False, grow=True)


def _example():
    def hazard(t, d, **kw):
        return kw["engine"][:, None] * kw["backend"] + 0.1 * d

    return jact.Model(states=("live", "out"), transitions={("live", "out"): hazard})


@pytest.mark.parametrize("cutoff,width", [(None, 12), (0.25, 4), (2.0, 12)])
def test_probability_requirements(cutoff, width):
    model = _example()
    initial = model.state_space.initial_distribution(
        {"out": {"mass": 0.0, "duration": 1.0}, "live": {"mass": 1.0, "duration": 0.0}}
    )

    def requests(output):
        plan, _, _ = prepare_solve(
            model,
            initial,
            1,
            12,
            probability=output,
            record_every=3,
            probability_duration_limit=cutoff,
            engine=jnp.ones(3),
            backend=0.1,
        )
        return plan.probability_requirements()

    # Equal shapes can represent different quantities. Likewise, the density
    # key has different meanings in Full and MarginalComponents.
    vector = ("time", "policy", "state")
    grid = ("density", (*vector, "duration"), (5, 3, 2, width))
    continuous = ("continuous_mass", vector, (5, 3, 2))
    points = {
        (s,): (PointSource(i), ("time", "policy"), (5, 3))
        for i, s in enumerate(("live", "out"))
    }
    nested = {("point_mass", *k): v for k, v in points.items()}
    tail = {
        ("mass",): ("tail_mass", vector, (5, 3, 2)),
        ("duration",): ("tail_duration", vector, (5, 3, 2)),
    }
    full = {("density",): grid, **nested}
    if cutoff is not None:
        full.update({("tail", *k): v for k, v in tail.items()})

    for output, expected in (
        (pr.StateProbability(), {(): ("occupancy", vector, (5, 3, 2))}),
        (pr.DensityProbability(), {(): continuous}),
        (pr.Density(), {(): grid}),
        (pr.PointMass(), points),
        (pr.MarginalComponents(), {("density",): continuous, **nested}),
        (pr.Tail(), tail),
        (pr.Full(), full),
        (None, {}),
    ):
        items = requests(output)
        assert items is not None and len(items) == len(expected)
        assert all(r.leaf.emission == "snapshot" and r.record_every == 3 for r in items)
        assert {
            r.leaf.path: (r.source, r.axes, r.leaf.shape(4, 3)) for r in items
        } == expected

    assert requests(lambda state: state[0].density) is None


def test_cashflow_requirements():
    model = _example()
    unit = cf.StateRate({"live": lambda t, d, **kw: 1.0})
    payments = model.state_space.cashflows({"income": unit, "expense": unit})

    def weight(t, **kw):
        return 1 + t

    def requests(**kwargs):
        plan, _, _ = prepare_solve(
            model,
            "live",
            1,
            12,
            record_every=3,
            engine=jnp.ones(3),
            backend=0.1,
            **kwargs,
        )
        return plan.cashflow_requirements()

    assert requests() is None
    assert requests(cashflows=payments, cashflow_views={}) == ()
    default = requests(cashflows=payments)
    assert default == requests(cashflows=payments, cashflow_views={"raw": cf.Raw()})
    views = {
        "raw": cf.Raw(),
        "single": cf.Raw("expense", weight=0.0),
        "net": cf.Group(["expense", "income"], weight=-1.0),
        "state": cf.ByState(),
        "kind": cf.ByKind(),
        "pv": cf.Total(weight=weight, terminal=True),
    }
    items = requests(cashflows=payments, cashflow_views=views)
    assert items is not None
    expected = {
        ("raw", "income"): ComponentSource(0),
        ("raw", "expense"): ComponentSource(1),
        ("single",): ComponentSource(1),
        ("net",): ComponentSumSource((1, 0)),
        ("state", "live"): StateSource(0),
        ("state", "out"): StateSource(1),
        ("kind", "state_rate"): KindSource(0),
        ("kind", "transition_lump"): KindSource(1),
        ("kind", "scheduled_event"): KindSource(2),
        ("kind", "duration_event"): KindSource(3),
        ("pv",): TotalSource(),
    }
    assert [r.leaf.path for r in items] == list(expected)
    for r in items:
        source = expected[r.leaf.path]
        assert type(r.source) is type(source) and r.source == source
        assert r.weight == views[r.leaf.path[0]].weight
        if r.leaf.path == ("pv",):
            assert r.axes == ("policy",) and r.record_every is None
            assert r.leaf.emission == "terminal" and r.leaf.shape(4, 3) == (3,)
        else:
            assert r.axes == ("time", "policy") and r.record_every == 3
            assert r.leaf.emission == "interval" and r.leaf.shape(4, 3) == (4, 3)


def test_dispatch_with_covariate_names_and_unsupported_reducers():
    model = _example()
    options: dict[str, Any] = dict(
        initial="live", horizon=1, steps_per_unit=3, engine=jnp.ones(3), backend=0.1
    )
    auto = jact.experimental.pointwise_solver(model)
    explicit = jact.experimental.pointwise_solver(model, engine="pallas")
    with pytest.raises(ValueError, match="engine"):
        jact.experimental.pointwise_solver(model, engine=cast(Any, "missing"))
    kwargs = dict(options, probability=lambda state: state[0].density)
    assert auto.explain(**kwargs).engine == "jax"
    with pytest.raises(ValueError, match="Custom probability"):
        explicit.solve(**kwargs)
    _check_result(auto.solve(**kwargs), model.solve(**kwargs))
    with pytest.raises(ValueError, match="record_every"):
        auto.solve(**options, record_every=2)
    if jax.default_backend() == "cpu":
        message = "NVIDIA"
        decision = auto.explain(**options)
        assert decision.engine == "jax" and message in decision.reason
        _check_result(auto.solve(**options), model.solve(**options))
        with pytest.raises(ValueError, match=message):
            explicit.solve(**options)


def _check_result(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("engine", ["jax", "auto"])
def test_dispatch_under_transformations(engine):
    model = _example()
    solver = jact.experimental.pointwise_solver(model, engine=engine)
    ages = jnp.arange(2, dtype=jnp.float32) + 1.0

    def loss(solve, rate):
        p = solve("live", 1, 4, engine=ages, backend=rate).probability
        return p[-1, :, 0].sum()

    def transforms(solve):
        f = jax.jit(lambda x: loss(solve, x))
        x = jnp.float32(0.1)
        return (jax.jvp(f, (x,), (x,)), jax.jit(jax.vmap(jax.grad(f)))(ages))

    _check_result(transforms(solver.solve), transforms(model.solve))


def test_reuse_plan_with_new_arrays():
    traces = []

    @jax.jit
    def project(ages, scale, mass, duration):
        traces.append(1)
        model = _example()
        initial = model.state_space.initial_distribution(
            {
                "live": {"mass": mass, "duration": duration},
                "out": {"mass": 1 - mass, "duration": 0.0},
            }
        )
        return model.solve(initial, 2, 4, engine=ages, backend=scale).probability

    x = jnp.arange(3, dtype=jnp.float32)
    a = project(x, 0.2, x / 2, x)
    b = project(x + 1, 0.3, x / 3, x + 1)
    assert len(traces) == 1
    assert not np.allclose(a, b)


def test_cpu_import_without_gpu_modules():
    import os
    import subprocess
    import sys

    code = """
import sys
sys.modules["jax.experimental.pallas"] = None
import jact
model = jact.Model(
    states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: 0.1}
)
reference = model.solve("a", 1, 2)
for engine in ("jax", "auto"):
    result = jact.experimental.pointwise_solver(model, engine=engine).solve("a", 1, 2)
    assert (reference.probability == result.probability).all()
gpu_modules = {"jact._pallas", "jact._gpu_compat", "jact._gpu_callbacks"}
assert gpu_modules.isdisjoint(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "JAX_PLATFORMS": "cpu",
        },
    )


@pytest.mark.parametrize("engine", ["jax", "auto", "pallas"])
def test_invalid_recording_rejected_before_dispatch(engine):
    solver = jact.experimental.pointwise_solver(_example(), engine=engine)

    def project(ages):
        return solver.solve("live", 1, 3, record_every=2, engine=ages, backend=0.1)

    for fn in (project, jax.jit(project)):
        with pytest.raises(ValueError, match="record_every"):
            fn(jnp.ones(3))


def test_storage_and_recording_are_shared_across_placements():
    def hazard(t, d, **kw):
        return d * 0.1

    model = jact.Model(
        states=("start", "unused", "live", "out"),
        transitions={("start", "live"): hazard, ("live", "out"): hazard},
    )
    args: dict[str, Any] = dict(
        initial="start",
        horizon=2,
        steps_per_unit=36,
        record_every=12,
        initial_duration=jnp.array([0.0, 0.25]),
        cashflows=model.state_space.cashflows(
            {
                "lump": cf.TransitionLump({("live", "out"): hazard}),
                "wait": cf.DurationEvent(
                    at_durations={"live": 1.0}, payments={"live": hazard}
                ),
            }
        ),
        cashflow_views={"raw": cf.Raw(), "total": cf.Total(terminal=True)},
    )
    plan, _, default = prepare_solve(model, **args)
    placed, _, single = prepare_solve(model, devices=1, **args)
    assert plan == placed and hash(plan) == hash(placed)
    assert default.devices == () and single.devices == (jax.local_devices()[0],)
    assert plan.rows[0].point_index == 0
    assert plan.rows[1].incoming == ((0, 0),)
    assert plan.rows[1].targets == (2,)
    assert plan.rows[1].payment_tasks == (0,)
    assert plan.rows[1].duration_targets == (1,)
    assert plan.rows[2].payment_tasks == ()
    for engine in ("jax", "auto"):
        solver = jact.experimental.pointwise_solver(model, engine=engine)
        for output in (
            None,
            jact.probability.StateProbability(),
            jact.probability.Full(),
        ):
            kwargs = dict(args, probability=output, probability_duration_limit=0.25)
            decision = solver.explain(**kwargs)
            assert decision.engine == "jax"
            assert decision.devices == single.devices
            assert decision.storage == (
                ("grid+tail",) * 3
                if isinstance(output, jact.probability.Full)
                else ("empty", "grid+tail", "marginal")
            )
            result = solver.solve(**kwargs)
            assert decision.output_bytes == sum(
                x.nbytes for x in jax.tree.leaves(result)
            )
        decision = solver.explain(**args, probability=lambda state: state[0].density)
        assert decision.output_bytes is None and decision.storage == ("grid",) * 3


@pytest.mark.parametrize("record", [0, -1, True, 2.0])
def test_record_every_is_a_positive_integer(record):
    with pytest.raises(ValueError, match="record_every"):
        jact.experimental.pointwise_solver(_example()).explain(
            "live", 1, 4, record_every=record
        )


def test_trace_boundaries_with_captured_parameters():
    traces = []

    def project(x, scale, initial, record):
        traces.append((x.shape, x.dtype, initial.declared_initial_states, record))

        def hazard(t, d, **kw):
            return scale * kw["x"][:, None] * (1.0 + d)

        model = jact.Model(states=("a", "b"), transitions={("a", "b"): hazard})
        return model.solve(initial, 1, 4, x=x, record_every=record).probability

    f = jax.jit(project, static_argnums=(3,))
    initial = jact.InitialDistribution.at("a")
    x = jnp.ones(2, dtype=jnp.float32)
    a = f(x, 0.1, initial, 1)
    b = f(x, 0.2, initial, 1)
    assert len(traces) == 1
    assert not np.allclose(a, b)
    f(x.astype(jnp.int32), 0.2, initial, 1)
    f(jnp.ones(3, dtype=x.dtype), 0.2, initial, 1)
    f(x, 0.2, initial, 2)
    f(x, 0.2, jact.InitialDistribution.at("b"), 1)
    assert len(traces) == 5
    with jax.checking_leaks():
        jax.jit(project, static_argnums=(3,))(x, 0.4, initial, 4).block_until_ready()


def test_grouped_points_share_only_their_own_cutoff_context():
    observed = []

    def group(t, d, **kw):
        observed.append(d.shape)
        return jnp.stack([d, 2 * d, 3 * d])

    model = jact.Model(
        states=("a", "b", "c"),
        groups={group: [("a", "c"), ("b", "c"), ("a", "b")]},
    )
    starts = jnp.array([0.0, 0.125, 0.75])
    initial = model.state_space.initial_distribution(
        {
            "a": {"mass": 0.4, "duration": starts},
            "b": {"mass": 0.6, "duration": starts[::-1]},
        }
    )
    result = model.solve(
        initial,
        1,
        8,
        intensity_duration_limit=0.25,
        probability=jact.probability.PointMass(),
    )
    # One compact grid and one vector for each declared source. Both exits
    # from a share the same group even when the cutoff branch is traced.
    assert observed == [(1, 3), (3, 1), (3, 1)]
    for name, mass, duration, scale in (
        ("a", 0.4, starts, 4),
        ("b", 0.6, starts[::-1], 2),
    ):
        rate = scale * jnp.minimum(duration + 1 / 16, 0.25)
        np.testing.assert_allclose(
            result.probability[name][1], mass * jnp.exp(-rate / 8), rtol=1e-6
        )


@pytest.mark.parametrize("scope", ["model", "cashflow", "solve"])
@pytest.mark.parametrize("engine", ["jax", "auto", "pallas"])
def test_scoped_field_and_input_paths(scope, engine):
    # The same public validation should fail before dispatch or while tracing.
    fields = {"risk": lambda d: {"invalid": "bad"}}
    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): lambda t, d, **kw: 0.1},
        derived=fields if scope == "model" else None,
    )
    declaration = model.state_space.cashflows(
        {"income": cf.StateRate({"a": lambda t, d, **kw: 1.0})},
        derived=fields if scope == "cashflow" else None,
    )
    solver = jact.experimental.pointwise_solver(model, engine=engine)
    kwargs: dict[str, Any] = dict(
        cashflows=declaration, derived=fields if scope == "solve" else None
    )
    with pytest.raises(TypeError, match=r"contract\['factor'\]"):
        solver.solve("a", 1, 4, contract={"factor": "bad"}, **kwargs)
    with pytest.raises(ValueError, match=r"contract\['z'\].*size 3, expected 2"):
        solver.solve("a", 1, 4, contract={"a": jnp.ones(2), "z": jnp.ones(3)}, **kwargs)
    if engine != "pallas" or jax.default_backend() == "gpu":

        def project(rate):
            return solver.solve("a", 1, 4, rate=rate, **kwargs)

        for solve in (project, jax.jit(project)):
            with pytest.raises(TypeError, match=r"Derived field 'risk'\['invalid'\]"):
                solve(jnp.array(0.1))

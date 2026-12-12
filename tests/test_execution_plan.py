"""Contract checks shared between the reference and pointwise paths."""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact.solver import _prepare_solve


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
    plan, inputs = _prepare_solve(model, **kwargs)
    actual = plan.scan_variant(inputs, pair=pair, grow=grow)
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
    plan, inputs = _prepare_solve(model, "a", 1, 4, probability=jact.probability.Full())
    with pytest.raises(ValueError, match="marginal"):
        plan.scan_variant(inputs, pair=False, grow=True)


def _example():
    def hazard(t, d, **kw):
        return kw["engine"][:, None] * kw["backend"] + 0.1 * d

    return jact.Model(states=("live", "out"), transitions={("live", "out"): hazard})


def test_dispatch_with_covariate_names_and_unsupported_reducers():
    model = _example()
    options: dict[str, Any] = dict(
        initial="live", horizon=1, steps_per_unit=3, engine=jnp.ones(3), backend=0.1
    )
    auto = jact.experimental.pointwise_solver(model)
    explicit = jact.experimental.pointwise_solver(model, engine="pallas")
    with pytest.raises(ValueError, match="engine"):
        jact.experimental.pointwise_solver(model, engine=cast(Any, "missing"))
    for extra, message in [
        ({"probability": lambda state: state[0].density}, "StateProbability"),
        ({"payment_duration_limit": 1.0}, "duration limits"),
        (
            {
                "cashflows": model.state_space.cashflows(
                    {"benefit": cf.StateRate({"live": lambda t, d, **kw: 1.0})}
                )
            },
            "terminal Total",
        ),
    ]:
        kwargs: dict[str, Any] = {**options, **extra}
        assert auto.explain(**kwargs).engine == "jax"
        with pytest.raises(ValueError, match=message):
            explicit.solve(**kwargs)
        _check_result(auto.solve(**kwargs), model.solve(**kwargs))
    with pytest.raises(ValueError, match="record_every"):
        auto.solve(**options, record_every=2)
    if jax.config.x64_enabled or jax.default_backend() == "cpu":
        message = "JAX_ENABLE_X64=0" if jax.config.x64_enabled else "NVIDIA"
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

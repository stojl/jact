"""Run separately with JAX_ENABLE_X64=1 and pytest --require-cuda."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact.experimental import pointwise_solver

pytestmark = pytest.mark.skipif(
    jax.default_backend() != "gpu" or not jax.config.read("jax_enable_x64"),
    reason="requires CUDA and x64",
)


@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "output,limit",
    [
        (jact.probability.StateProbability(), None),
        (jact.probability.MarginalComponents(), 0.25),
        (jact.probability.Full(), 0.4),
        (jact.probability.Full(), None),
        (jact.probability.Density(), 0.0),
        (jact.probability.Tail(), 0.35),
        (jact.probability.PointMass(), 2.0),
        (jact.probability.DensityProbability(), 0.2),
        (None, None),
    ],
)
def test_native_double_precision(output, limit):
    def rate(t, d, **kw):
        return kw["base"][:, None] * jnp.exp(-d) + t * 0.02

    def cost(t, d, **kw):
        return 1.1 + t + d

    model = jact.Model(
        states=("a", "b", "c"),
        transitions={("a", "b"): rate, ("b", "a"): rate, ("a", "c"): rate},
        derived={"base": lambda x: x["rate"] + 0.01 * x["index"]},
    )
    declaration = model.state_space.cashflows(
        {
            "rate": cf.StateRate({"a": cost}),
            "lump": cf.TransitionLump({("a", "b"): cost}),
            "event": cf.ScheduledEvent(when=lambda **kw: 0.5, payments={"b": cost}),
            "wait": cf.DurationEvent(at_durations={"b": 0.125}, payments={"b": cost}),
        }
    )
    args: dict[str, Any] = dict(
        initial="a",
        initial_duration=jnp.array([0.0, 0.12, 0.75]),
        horizon=1,
        steps_per_unit=72,
        record_every=6,
        probability=output,
        probability_duration_limit=limit,
        intensity_duration_limit=0.2,
        payment_duration_limit=0.3,
        cashflows=declaration,
        cashflow_views={
            "raw": cf.Raw(),
            "total": cf.Total(
                weight=lambda t, **kw: kw["x"]["weight"] * jnp.exp(-t), terminal=True
            ),
        },
        x={
            "rate": jnp.array([0.0, 0.1, 0.3], jnp.float32),
            "index": jnp.arange(3, dtype=jnp.int64),
            "weight": jnp.array([1.0, 0.0, -0.5], jnp.float32),
        },
    )
    solver = pointwise_solver(model, engine="pallas")
    decision = solver.explain(**args)
    assert decision.engine == "pallas"
    assert pointwise_solver(model).explain(**args).engine == "jax"
    expected = model.solve(**args)
    actual = solver.solve(**args)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    assert decision.output_bytes == sum(a.nbytes for a in jax.tree.leaves(actual))
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == jnp.float64
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)
    if isinstance(output, jact.probability.StateProbability):
        np.testing.assert_allclose(actual.probability.sum(-1), 1.0, atol=1e-13, rtol=0)


@pytest.mark.native_pallas
def test_double_dot_and_tiny_hazards():
    weights = jnp.array([1e-10, 1e-12], jnp.float64)

    def rate(t, d, **kw):
        return jnp.matmul(
            jnp.stack((jnp.ones_like(d), d), -1), weights, precision="highest"
        )

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    solver = pointwise_solver(model, engine="pallas")
    lowered = jax.jit(lambda d: solver.solve("a", 1, 65, initial_duration=d)).lower(
        jnp.float64(0.0)
    )
    assert "stablehlo.custom_call @__gpu$xla.gpu.triton" in lowered.as_text()
    actual = lowered.compile()(jnp.float64(0.0)).probability
    assert actual.dtype == jnp.float64
    np.testing.assert_allclose(actual[-1, 0, 1], -np.expm1(-1.005e-10), rtol=1e-11)


def test_incompatible_grid_or_callback_dtype_is_diagnosed():
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: kw["x"] + d}
    )
    solver = pointwise_solver(model, engine="pallas")
    for run in (solver.explain, solver.solve):
        with pytest.raises(ValueError, match="solver and grid dtypes"):
            run("a", 1, 4, x=jnp.float32(0.1))
        with pytest.raises(ValueError, match="Intensity .*dtype float16"):
            run("a", 1, 4, initial_duration=jnp.float64(0), x=jnp.float16(0.1))


@pytest.mark.native_pallas
def test_weak_scalar_promotes_like_reference_before_double_math():
    # Promoting the weak scalar to a strong float64 before the addition
    # would shift the rounded float32 feature across this boundary.
    def rate(t, d, **kw):
        flag = kw["score"][:, None] + kw["increment"] > 1
        return jnp.where(flag, 0.3, 0.01) * jnp.exp(-kw["category"][:, None])

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    kwargs: dict[str, Any] = dict(
        initial="a",
        horizon=1,
        steps_per_unit=8,
        initial_duration=jnp.float64(0),
        increment=1e-8,
        score=jnp.ones(3, dtype=jnp.float32),
        category=jnp.arange(3, dtype=jnp.int64),
    )
    solver = pointwise_solver(model, engine="pallas")
    actual = solver.solve(**kwargs).probability
    expected = model.solve(**kwargs).probability
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)

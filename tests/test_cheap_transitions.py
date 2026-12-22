"""Float32 transition arithmetic of the Pallas kernel."""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import _gpu_callbacks as callbacks
from jact import _pallas
from jact import cashflows as cf
from jact.experimental import pointwise_solver
from jact.queries import Occupancy, Payments


def _reference(x):
    x = np.asarray(x, np.float64)
    safe = np.where(x > 0, x, 1.0)
    return np.where(x > 0, -np.expm1(-x) / safe, 1.0)


def test_polynomials_reach_float32_rounding():
    x = jnp.linspace(0.0, _pallas.SMALL_HAZARD, 200_001, dtype=jnp.float32)
    factor, middle = _pallas._transfer_factors([x], midpoint={0})[0]
    _, alive = _pallas._transfer_factors([x], survival=True)[0]
    exact = np.asarray(x, np.float64)
    np.testing.assert_allclose(factor, _reference(x), rtol=2.5e-7)
    np.testing.assert_allclose(middle, np.exp(-0.5 * exact), rtol=2.5e-7)
    np.testing.assert_allclose(alive, np.exp(-exact), rtol=4e-7)
    assert float(factor[0]) == 1.0


@pytest.mark.parametrize("large", [1.001, 5.0, 40.0, 1e6])
def test_any_large_hazard_uses_the_exact_expression(large):
    small = jnp.array([0.0, 1e-9, 0.2], jnp.float32)
    mixed = jnp.array([0.1, large, 0.0], jnp.float32)
    pairs = _pallas._transfer_factors([small, mixed])
    for x, (factor,) in zip((small, mixed), pairs, strict=True):
        np.testing.assert_allclose(factor, _reference(x), rtol=3e-7)
        alive = _pallas._survive(jnp.ones(3, jnp.float32), x, factor)
        np.testing.assert_allclose(
            alive, np.exp(-np.asarray(x, np.float64)), atol=2.5e-7
        )
        assert (np.asarray(alive) >= 0).all()


def _item(value):
    assert value is not None
    return value.item()


def test_partial_callback_evaluation():
    def program(x, y):
        shared = jnp.exp(-x)
        return (
            2.0 - x * y,
            x * y - 50.0,
            jax.jit(lambda z: z * 3.0 + shared)(y),
            shared,
        )

    closed = jax.make_jaxpr(program)(jnp.float32(0.3), jnp.float32(1.7))
    args = [callbacks._scalar(jnp.float32(v)) for v in (0.3, 1.7)]
    expected = program(jnp.float32(0.3), jnp.float32(1.7))
    captured = tuple(map(callbacks.load, callbacks.constants(closed)))
    full = callbacks._evaluate(closed.jaxpr, args, iter(captured))
    np.testing.assert_allclose([_item(v) for v in full], expected, rtol=2e-7)
    for k in range(4):
        part = callbacks._evaluate(closed.jaxpr, args, iter(captured), (k,))
        assert [i for i, v in enumerate(part) if v is not None] == [k]
        np.testing.assert_allclose(_item(part[k]), expected[k], rtol=2e-7)


STEPS_PER_YEAR = 12


def _recovery(t, d, **kw):
    # Policies cross SMALL_HAZARD at different durations, and return below it.
    return 0.3 + kw["peak"][:, None] * jnp.exp(-6.0 * d)


@pytest.mark.native_pallas
@pytest.mark.skipif(
    jax.default_backend() != "gpu"
    or "cuda" not in jax.local_devices()[0].client.platform_version.lower(),
    reason="requires CUDA",
)
@pytest.mark.parametrize("in_memory", [False, True], ids=["registers", "memory"])
@pytest.mark.parametrize(
    "peak",
    [(0.0, 0.5, 2.0, 5.0), (0.0, 5.0, 40.0, 120.0)],
    ids=["below", "crossing"],
)
def test_solve_across_the_threshold_matches_reference(peak, in_memory):
    peak = np.array(peak, jax.dtypes.canonicalize_dtype(np.float64))
    durations = (np.arange(72) + 0.5) / STEPS_PER_YEAR
    hazards = np.asarray(_recovery(0.0, durations, peak=peak)) / STEPS_PER_YEAR
    assert hazards.min() < _pallas.SMALL_HAZARD
    assert (hazards.max() > 5 * _pallas.SMALL_HAZARD) == (peak.max() > 100)

    model = jact.Model(
        states=("healthy", "disabled", "dead"),
        transitions={
            ("healthy", "disabled"): lambda t, d, **kw: 0.4 + 0.1 * jnp.exp(-d),
            ("disabled", "healthy"): _recovery,
            ("disabled", "dead"): lambda t, d, **kw: 0.05 + 0.02 * d,
        },
    )
    flows = model.state_space.cashflows(
        {
            "benefit": cf.StateRate(
                {"disabled": lambda t, d, **kw: 1.0 + 0.2 * jnp.exp(-d)}
            ),
            "death": cf.TransitionLump(
                {("disabled", "dead"): lambda t, d, **kw: 2.0 + d}
            ),
        }
    )
    initial = model.state_space.initial_distribution(
        {
            "healthy": {"mass": 0.4, "duration": 0.0},
            "disabled": {"mass": 0.6, "duration": 0.1},
        }
    )

    def solve(engine):
        result = pointwise_solver(model, engine=engine).query(
            initial=initial,
            horizon=6,
            steps_per_unit=STEPS_PER_YEAR,
            record_every=STEPS_PER_YEAR,
            cashflows=flows,
            occupancy=Occupancy(),
            payments={"pv": Payments(terminal=True, group_by="component")},
            peak=peak,
        )
        return jax.device_get((result.occupancy, result.payments))

    expected = solve("jax")
    with patch.object(
        _pallas, "solve", partial(_pallas.solve, chunk_hazards=in_memory)
    ):
        actual = solve("pallas")
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-6, atol=5e-7)

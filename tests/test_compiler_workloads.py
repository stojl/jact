"""Compare extracted scalar programs against source predictions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.benchmark_disability import FULL, schedule
from jact._pointwise import Domain, compile_rates
from tests.compiler_workloads import FIT, NAMES, program


@pytest.mark.slow
def test_eighty_fitted_trees_against_native_probes():
    assert len(FIT["trees"]) == 80
    predict, leaves = program("trees80")
    rows, reference = zip(*FIT["probes"], strict=True)
    data = jnp.asarray(np.asarray(rows, dtype=np.float32))
    result = jax.jit(
        jax.vmap(lambda r: predict(0.0, r[1], r[jnp.array([0, 2])], leaves))
    )(data)
    np.testing.assert_allclose(result, reference, rtol=2e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_extracted_values_and_gradients(name):
    score, w = program(name)
    w = w.astype(jnp.asarray(0.0).dtype)
    x = jnp.arange(12, dtype=w.dtype).reshape(4, 3) / 5
    times, sampling = schedule(x.dtype, FULL)
    prior = x[:, 1]
    domain = Domain(sampling.intensity, 0, prior)
    t = times[3]
    d = prior + t

    def evaluate(x, w, prepared):
        if prepared:
            rate = compile_rates({"score": score}, {"score": domain}, x, w, times, 12)[
                "score"
            ]
            return rate.evaluate(domain.grid.point(0), t, d[:, None], x)[:, 0]
        return jax.vmap(lambda u, row: score(t, u, row, w))(d, x)

    def loss(x, w, prepared):
        values = evaluate(x, w, prepared)
        return jnp.sum(values), values

    run = jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True), static_argnums=2)
    for params in (w, w + 0.001):
        expected = run(x, params, False)
        actual = run(x, params, True)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.slow
def test_tiled_joint_vector_in_limited_solve():
    """The same cut sees grids, initial points, arrivals and transfers."""
    import jact
    from jact._pointwise import Expressions
    from jact.experimental import Shared, pointwise, pointwise_solver

    def scalar(t, d, x, w):
        return 0.1 * jnp.exp(jnp.sin(x + t * d + w).sum())

    x = jnp.arange(15.0).reshape(5, 3) / 10
    w = jnp.ones(3, dtype=x.dtype)
    ir = Expressions.trace({"rate": scalar}, x, w)
    cut = next(a for a in ir.analysis().candidates() if a.primitive == "sin")
    assert len(cut.dependencies) == 3 and cut.shape == (3,)

    def value(rate, weights):
        model = jact.Model(
            states=("a", "b"), transitions={("a", "b"): rate, ("b", "a"): rate}
        )
        space = model.state_space
        flows = space.cashflows(
            {
                "rate": jact.cashflows.StateRate({"a": rate}),
                "transfer": jact.cashflows.TransitionLump({("a", "b"): rate}),
            }
        )
        initial = space.initial_distribution(
            {
                "a": dict(mass=0.4, duration=x[:, 0]),
                "b": dict(mass=0.6, duration=x[:, 1]),
            }
        )
        return pointwise_solver(model, engine="jax").solve(
            initial=initial,
            horizon=2,
            steps_per_unit=4,
            record_every=2,
            features=x,
            tables=Shared(weights),
            cashflows=flows,
            intensity_duration_limit=0.75,
            payment_duration_limit=0.5,
            probability_duration_limit=1.0,
        )

    source = pointwise(lambda t, d, *, features, tables: scalar(t, d, features, tables))
    reference = jax.jit(lambda weights: value(source, weights))
    for block in (0, 2):
        run = ir.at_step("rate", cut=cut.var, block=block)

        def local(t, d, *, features, tables):
            return run(t, d, features, tables)

        exe = jax.jit(lambda weights: value(local, weights)).lower(w).compile()
        for weights in (w, w * 0.25):
            expected = reference(weights)
            actual = exe(weights)
            for a, b in zip(
                jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
            ):
                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["network", "glm", "nested", "joint"])
def test_full_solve_placements_and_gradients(name):
    from tests.compiler_workloads import valuation

    score, w = program(name)
    x = jnp.arange(15, dtype=w.dtype).reshape(5, 3) / 10

    def compile_loss(option):
        solve, details = valuation(score, "jax", option, x, w, years=1)
        if name == "network" and option in {"split", "tile"}:
            assert details["evaluations"] == len(x)
            assert details["primitive"] == "dot_general"

        def loss(x, prior, w):
            result = solve(x, prior, w)
            return sum(jnp.sum(v) for v in jax.tree.leaves(result)), result

        return (
            jax.jit(jax.value_and_grad(loss, (0, 1, 2), has_aux=True))
            .lower(x, x[:, 2], w)
            .compile()
        )

    ref = compile_loss("ordinary")
    for option in ("jax", "pallas", "split", "tile"):
        exe = compile_loss(option)
        for weights in (w, w + 0.001):
            args = x, x[:, 2], weights
            for a, b in zip(
                jax.tree.leaves(exe(*args)), jax.tree.leaves(ref(*args)), strict=True
            ):
                np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-6)

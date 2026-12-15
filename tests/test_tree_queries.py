"""Compare the fixture and the valuation against independent references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.tree_workload import FIXTURE, predict, valuation


def test_native_prediction_probes():
    rows, reference = zip(*FIXTURE["probes"], strict=True)
    data = jnp.asarray(np.asarray(rows, dtype=np.float32))
    predictions = jax.jit(jax.vmap(lambda r: predict(0.0, r[1], r[jnp.array([0, 2])])))(
        data
    )
    np.testing.assert_allclose(predictions, reference, rtol=2e-6, atol=1e-7)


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
def test_shared_tree_valuation(engine):
    features = jnp.array([[0.5, 0.1], [1.01, 1.0], [jnp.nan, 0.5], [2.0, 2.0]])
    prior = jnp.array([0.0, 0.75, 1.25, 2.0])
    diagnostics = []

    def solve(x, scale, prepared):
        return valuation(
            x,
            prior,
            scale,
            count=8,
            combined=True,
            engine=engine,
            prepared=prepared,
            diagnostics=diagnostics,
        )

    reference = jax.jit(lambda x, scale: solve(x, scale, False))
    compiled = (
        jax.jit(lambda x, scale: solve(x, scale, True)).lower(features, 0.2).compile()
    )
    for x, scale in [(features, 0.2), (features.at[0, 0].set(1.5), 0.3)]:
        expected = reference(x, scale)
        actual = compiled(x, scale)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-6)
    assert any(
        item["domain"] == "policy" and len(item["consumers"]) == 2
        for item in diagnostics
    )
    assert any(
        item["domain"] == "loop" and "lt" in item["operations"] for item in diagnostics
    )

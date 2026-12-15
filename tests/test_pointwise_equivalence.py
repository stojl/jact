"""Phase 2 validation: pointwise and array-aware forms of every workload agree.

Each workload is written twice, once for whole arrays and once for one
policy and cell. Leaves and JAX gradients must agree on CPU and GPU in
float32 and float64 (run with JAX_ENABLE_X64=1 for float64). Prepared and
Pallas execution consume the same pointwise functions.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.benchmark_disability import COMPRESSED, FULL, inputs, value

# The scale benchmark imports its helpers from the benchmarks directory.
sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from benchmarks.benchmark_query_scale import project  # noqa: E402
from tests import product_workload as product  # noqa: E402
from tests.tree_workload import valuation  # noqa: E402

X64 = bool(jax.config.read("jax_enable_x64"))
DTYPE = jnp.float64 if X64 else jnp.float32
TOLERANCE = dict(rtol=1e-9, atol=1e-9) if X64 else dict(rtol=5e-5, atol=5e-6)
GPU = pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires CUDA")


def close(a: Any, b: Any, **tolerance: float) -> None:
    tolerance = {**TOLERANCE, **tolerance}
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        scale = max(float(jnp.max(jnp.abs(y))), 1.0)
        np.testing.assert_allclose(
            x, y, rtol=tolerance["rtol"], atol=tolerance["atol"] * scale
        )


def data(n: int):
    x, prior, tables = inputs(n)
    return (
        x.astype(DTYPE),
        prior.astype(DTYPE),
        tuple(t.astype(DTYPE) for t in tables),
    )


DISABILITY = [
    pytest.param(False, FULL, id="disability"),
    pytest.param(True, FULL, id="shared"),
    pytest.param(True, COMPRESSED, id="limited"),
]


@pytest.mark.parametrize("shared,limits", DISABILITY)
@pytest.mark.parametrize("queries", [False, True])
def test_disability_jax(shared, limits, queries):
    args = data(9)

    def run(mode):
        return jax.jit(
            partial(value, mode, "jax", shared=shared, limits=limits, queries=queries)
        )(*args)

    close(run("public"), run("ordinary"))


@pytest.mark.parametrize("shared,limits", DISABILITY)
def test_disability_gradients(shared, limits):
    args = data(5)

    def total(mode, x, prior, tables):
        result = value(mode, "jax", x, prior, tables, shared=shared, limits=limits)
        flows = cast(Any, result.cashflows)
        return flows["pv"].sum() * 1e-4 + jnp.sum(cast(Any, result.probability))

    # One jitted reverse pass per form covers every argument.
    argnums = (0, 1, 2)
    gp = jax.jit(jax.grad(partial(total, "public"), argnums))(*args)
    go = jax.jit(jax.grad(partial(total, "ordinary"), argnums))(*args)
    close(gp, go, rtol=1e-6 if X64 else 2e-3, atol=1e-8 if X64 else 2e-4)


@pytest.mark.parametrize("shared,limits", DISABILITY)
def test_disability_prepared_jax(shared, limits):
    args = data(9)

    def run(mode):
        return jax.jit(partial(value, mode, "jax", shared=shared, limits=limits))(*args)

    close(run("public-automatic"), run("automatic"))
    close(run("public-automatic"), run("ordinary"))


@GPU
@pytest.mark.native_pallas
@pytest.mark.parametrize("shared,limits", DISABILITY)
@pytest.mark.parametrize("queries", [False, True])
def test_disability_prepared_pallas(shared, limits, queries):
    args = data(33)

    def run(mode, engine):
        return jax.jit(
            partial(value, mode, engine, shared=shared, limits=limits, queries=queries)
        )(*args)

    close(run("public-automatic", "pallas"), run("automatic", "pallas"))
    close(run("public-automatic", "pallas"), run("ordinary", "jax"))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_nine_state(shared, combined):
    x = jnp.stack(
        [
            jnp.linspace(-2.0, 2.0, 7, dtype=DTYPE),
            jnp.linspace(30.0, 70.0, 7, dtype=DTYPE),
        ],
        axis=1,
    )

    def run(form, engine="jax"):
        return project(x, engine=engine, shared=shared, combined=combined, form=form)

    close(run("pointwise"), run("array"))
    if shared and jax.default_backend() == "gpu":
        close(run("pointwise", "pallas"), run("array", "jax"))


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_trees(prepared, combined):
    x, prior, _ = data(6)
    scale = jnp.asarray(0.5, DTYPE)

    def run(form, engine="jax"):
        return valuation(
            x,
            prior,
            scale,
            count=8,
            combined=combined,
            engine=engine,
            prepared=prepared,
            form=form,
        )

    close(run("pointwise"), run("array"))
    if prepared and jax.default_backend() == "gpu":
        if X64:
            # Also fails at 0af6ff5 for the array-aware form: Triton lowering
            # mixes float32 and float64 blocks in the prepared eight-tree and
            # combined valuations. Recorded in the roadmap.
            pytest.xfail("Pre-existing float64 prepared-tree Pallas lowering bug.")
        close(run("pointwise", "pallas"), run("array", "jax"))


def test_tree_gradients():
    x, prior, _ = data(4)

    def total(form, x, scale):
        result = valuation(
            x,
            prior,
            scale,
            count=8,
            combined=True,
            engine="jax",
            prepared=False,
            form=form,
        )
        flows = cast(Any, result.cashflows)
        return flows["total"].sum() * 1e-3 + jnp.sum(cast(Any, result.probability))

    scale = jnp.asarray(0.5, DTYPE)
    close(
        jax.jit(jax.grad(partial(total, "pointwise"), (0, 1)))(x, scale),
        jax.jit(jax.grad(partial(total, "array"), (0, 1)))(x, scale),
        rtol=1e-6 if X64 else 2e-3,
        atol=1e-8 if X64 else 2e-4,
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"intensity_duration_limit": 2.0, "probability_duration_limit": 3.0}],
    ids=["full", "limited"],
)
def test_income_protection(options):
    members = product.portfolio(11, DTYPE)
    close(
        product.solve("pointwise", members, **options),
        product.solve("array", members, **options),
    )


def test_income_protection_gradients():
    members = product.portfolio(5, DTYPE)

    def total(form, salary, age):
        result = product.solve(form, {**members, "salary": salary, "age": age})
        return cast(Any, result.cashflows)["pv"]["benefit"].sum() * 1e-4

    args = (members["salary"], members["age"])
    close(
        jax.jit(jax.grad(partial(total, "pointwise"), (0, 1)))(*args),
        jax.jit(jax.grad(partial(total, "array"), (0, 1)))(*args),
        rtol=1e-6 if X64 else 2e-3,
        atol=1e-8 if X64 else 2e-4,
    )


def test_income_protection_table_update_reuses_the_executable():
    members = product.portfolio(5, DTYPE)
    compiled = jax.jit(lambda rates: product.solve("pointwise", members, rates))
    base = product.tables(DTYPE)
    first = compiled(base)
    bumped = {**base, "recovery": base["recovery"] * 0.8}
    second = compiled(bumped)
    assert cast(Any, compiled)._cache_size() == 1
    assert (
        float(
            jnp.abs(
                cast(Any, second.cashflows)["pv"]["benefit"]
                - cast(Any, first.cashflows)["pv"]["benefit"]
            ).max()
        )
        > 0
    )

"""Regression checks for the independent M2 benchmark candidates."""

import jax.numpy as jnp
import pytest

from benchmarks.benchmark_kernel_limits import distinct_routes, tree_cases
from benchmarks.compare_solvers import compare
from tests.tree_ensemble import ensemble


def test_rejection_does_not_skip_later_candidates():
    def rejected(x):
        raise ValueError("tracing budget")

    def ordinary(x):
        return x + 1

    def stale(x):
        return jnp.ones_like(x)

    failures = {}
    result = compare(
        dict(jax=ordinary, rejected=rejected, stale=stale, prepared=ordinary),
        (jnp.zeros(2),),
        2,
        repeats=2,
        failures=failures,
        updated_args=(jnp.ones(2),),
    )
    assert set(failures) == {"rejected", "stale"}
    assert "tracing budget" in failures["rejected"]
    assert isinstance(result["variants"], dict)
    assert set(result["variants"]) == {"jax", "prepared"}
    prepared = result["variants"]["prepared"]
    assert len(prepared["samples_ms"]) == 2
    assert prepared["update"]["change"] == 1
    with pytest.raises(ValueError, match="tracing budget"):
        compare(dict(jax=rejected, candidate=ordinary), (jnp.ones(2),), 2, failures={})


@pytest.mark.parametrize("distinct", [True, False])
@pytest.mark.parametrize("reassociate", [True, False])
def test_repeated_routing_requires_permission(distinct, reassociate):
    functions, _, _, _ = tree_cases(
        16, 3, "float32", distinct=distinct, reassociate=reassociate
    )
    for engine in ("jax", "pallas"):
        assert (f"{engine}-folded" in functions) == (reassociate and not distinct)


def test_distinct_ensemble():
    trees, _ = ensemble(160)
    routes = distinct_routes(trees)
    assert len({(tree[0], tree[1]) for tree in routes}) == 160

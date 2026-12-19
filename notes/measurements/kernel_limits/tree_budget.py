"""Test independent routes past the M2 repeated-ensemble tracing limit."""

import hashlib
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import check, compare, environment

from tests.tree_ensemble import FIXTURE, ensemble, leaf_values, portfolio, valuation

COUNT = 160
BASE = len(FIXTURE["trees"])


def folded(x, prior, leaves, *, engine):
    # Only for the repeated topology in this fixture. Every copy routes to
    # the same leaf for a given input, even after its leaf weights change.
    weights = leaves.reshape(COUNT // BASE, -1).sum(axis=0)
    return valuation(
        x, prior, weights, count=BASE, grouped=False, engine=engine, prepared=False
    )


def measure(n):
    trees, _ = ensemble(COUNT)
    assert trees == FIXTURE["trees"] * (COUNT // BASE)
    x, prior = portfolio(n)
    leaves = leaf_values(COUNT)
    args = (x, prior, leaves)
    ordinary = partial(valuation, count=COUNT, grouped=False)
    functions = {"jax": partial(ordinary, engine="jax", prepared=False)}
    rejected = {}
    diagnostics = []
    for name, prepared in (("pallas", False), ("prepared-pallas", True)):
        fn = partial(ordinary, engine="pallas", prepared=prepared)
        try:
            jax.eval_shape(partial(fn, diagnostics=diagnostics), *args)
        except ValueError as exc:
            if "tracing budget" not in str(exc):
                raise
            rejected[name] = str(exc)
        else:
            functions[name] = fn
    for engine in ("jax", "pallas"):
        functions[f"folded-{engine}"] = partial(folded, engine=engine)

    result = compare(functions, args, n, 10, mass=1.0)
    # Break the equality of corresponding leaves across repetitions.
    refit = leaves + jax.random.normal(jax.random.key(42), leaves.shape) * 0.003
    updates = {}
    for name, fn in functions.items():
        if "pallas" in name:
            assert result["variants"][name]["triton_calls"] > 0
        compiled = jax.jit(fn).lower(*args).compile()
        before = compiled(*args)
        after = compiled(x, prior, refit)
        if name == "jax":
            reference = after
        change = float(jnp.max(jnp.abs(after.probability - before.probability)))
        assert change > 0
        updates[name] = dict(change=change, errors=check(reference, after, mass=1.0))
    return dict(
        trees=COUNT,
        base=BASE,
        rejected=rejected,
        prepared_bytes=sum(r["bytes"] for r in diagnostics),
        updates=updates,
        forward=result,
    )


if __name__ == "__main__":
    info = environment()
    for path in (
        Path(__file__),
        Path("tests/tree_ensemble.py"),
        Path("tests/tree_workload.py"),
        Path("tests/data/trees.json"),
    ):
        info["source_sha256"][str(path.resolve().relative_to(Path.cwd()))] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for batch in (8192, 1025):
        print(json.dumps(measure(batch)), flush=True)

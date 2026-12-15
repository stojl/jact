"""Tree ensembles: size, leaf updates and grouping by dependency.

For each ensemble size, compare ordinary pointwise JAX with automatic
preparation on JAX and forced Pallas: one prepared value per tree ("tree",
the sum kept in written order) and one per dependency class ("class", the
compiler's grouping). "placed" uses the JAX placement rule, which keeps
trees in the loop. Then replace every leaf value at fixed topology and
check the result changes on the same executable.
"""

import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from compare_solvers import compare, environment  # noqa: E402

from tests.tree_ensemble import leaf_values, portfolio, valuation  # noqa: E402


def run(n, count, gpu):
    diagnostics: dict[str, list] = {"tree": [], "class": [], "placed": []}
    common = dict(grouped=False, prepared=True)
    variants: dict[str, dict] = {
        "ordinary-jax": dict(grouped=False, prepared=False, engine="jax"),
        "tree-jax": dict(
            common, engine="jax", group=False, diagnostics=diagnostics["tree"]
        ),
        "class-jax": dict(common, engine="jax", diagnostics=diagnostics["class"]),
        "placed-jax": dict(
            common, engine="jax", placement="jax", diagnostics=diagnostics["placed"]
        ),
    }
    if gpu:
        variants["tree-pallas"] = dict(common, engine="pallas", group=False)
        variants["class-pallas"] = dict(common, engine="pallas")
    functions = {
        name: partial(valuation, count=count, **options)
        for name, options in variants.items()
    }
    x, prior = portfolio(n)
    leaves = leaf_values(count)
    result = compare(functions, (x, prior, leaves), n, 10, mass=1.0)
    for name, stats in result["variants"].items():
        samples = stats["samples_ms"]
        stats.update(min_ms=float(np.min(samples)), max_ms=float(np.max(samples)))
    prepared = {k: sum(row["bytes"] for row in rows) for k, rows in diagnostics.items()}

    # Refit leaves at fixed topology on one executable per variant.
    updates = {}
    refit = leaves * 0.8 + 0.01
    reference = jax.jit(functions["ordinary-jax"])(x, prior, refit)
    for name, fn in functions.items():
        compiled = jax.jit(fn).lower(x, prior, leaves).compile()
        before = compiled(x, prior, leaves)
        after = compiled(x, prior, refit)
        change = float(np.max(np.abs(after.probability - before.probability)))
        error = float(np.max(np.abs(after.probability - reference.probability)))
        assert change > 0 and error < 1e-4, (name, change, error)
        updates[name] = dict(max_change=change, max_error=error)
    return dict(
        count=count,
        preparation_bytes=prepared,
        decisions={k: [r for r in v if r["bytes"]] for k, v in diagnostics.items()},
        leaf_updates=updates,
        **result,
    )


if __name__ == "__main__":
    info = environment()
    for path in (Path(__file__), ROOT / "tests/tree_ensemble.py"):
        info["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    print(json.dumps(info), flush=True)
    gpu = jax.default_backend() == "gpu"
    for n in (1025, 8192):
        for count in (8, 32):
            print(json.dumps(run(n, count, gpu), default=str), flush=True)

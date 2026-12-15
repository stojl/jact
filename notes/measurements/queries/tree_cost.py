"""Measure the cost of the same tree program as the prediction probes.

"jax" prepares with the Pallas placement rule; "placed" uses the JAX rule,
which keeps time- and duration-dependent trees in the loop.
"""

import hashlib
import json
from functools import partial
from pathlib import Path

import jax.numpy as jnp
from compare_solvers import compare, environment

from tests.tree_workload import valuation


def run(n, count, combined):
    diagnostics = []
    features = jnp.stack([jnp.linspace(0.0, 3.0, n), jnp.linspace(0.0, 1.0, n)], axis=1)
    prior = jnp.linspace(0.0, 2.0, n)
    functions = {
        label: partial(
            valuation,
            count=count,
            combined=combined,
            prepared=label != "ordinary",
            engine="pallas" if label == "pallas" else "jax",
            diagnostics=diagnostics if label == "jax" else None,
            placement="jax" if label == "placed" else None,
        )
        for label in ("ordinary", "jax", "placed", "pallas")
    }
    result = compare(functions, (features, prior, jnp.float32(0.2)), n, 10, mass=1.0)
    return dict(count=count, combined=combined, diagnostics=diagnostics, **result)


if __name__ == "__main__":
    info = environment()
    for path in (
        Path(__file__),
        Path("tests/tree_workload.py"),
        Path("tests/data/trees.json"),
    ):
        name = str(path.resolve().relative_to(Path.cwd()))
        info["source_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    for n in (1025, 8192):
        for count in (2, 8):
            for combined in (False, True):
                print(json.dumps(run(n, count, combined)), flush=True)

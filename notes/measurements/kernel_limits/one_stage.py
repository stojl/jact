"""One kernel for all stages when the cohorts are in memory.

Times compilation and warm solves of forced Pallas with its default plan
against ordinary JAX. ``pallas`` runs every step in one kernel when all
stages keep the cohorts in memory (``_pallas.ONE_KERNEL``);
``pallas-staged`` compiles one kernel per stage, as before. Both run in
the same process with interleaved samples.

The cases are the rings of ``hazard_chunks.py`` (per-policy initial
points, annual occupancy and one discounted terminal total per component)
whose default plan keeps the cohorts in memory, and the many-component
cases of the compilation target in the roadmap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import hazard_chunks
import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from exposure_projection import model

from jact import _pallas

CASES = [
    # (policies, states, components, steps)
    (8192, 4, 72, 360),
    (8192, 8, 16, 360),
    (8192, 8, 16, 720),
    (8192, 8, 72, 360),
    (8192, 12, 16, 360),
    (8192, 16, 1, 360),
    (8192, 16, 16, 360),
    (8192, 8, 64, 360),
    (8192, 8, 96, 360),
    (8192, 16, 64, 360),
    (8192, 16, 128, 360),
]


def staged(fn):
    def run(*args):
        with patch.object(_pallas, "ONE_KERNEL", False):
            return fn(*args)

    return run


def case(states, components, n, steps):
    hazard_chunks.STEPS = steps
    base, flows = model(states, components)
    pallas = hazard_chunks.runner(base, flows, "pallas", n=n)
    functions = {
        "jax": hazard_chunks.runner(base, flows, "jax", n=n),
        "pallas-staged": staged(pallas),
        "pallas": pallas,
    }
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
    updated = (age + 1.5, prior[::-1])
    return compare(functions, (age, prior), n, 10, atol=1e-4, updated_args=updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*", help="Case indices to run.")
    options = parser.parse_args()
    assert not jax.config.jax_enable_x64, "The cases are float32."
    info = environment()
    here = Path(__file__)
    for name in ("one_stage.py", "hazard_chunks.py", "exposure_projection.py"):
        path = here.with_name(name)
        info[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for index, (n, states, components, steps) in enumerate(CASES):
        if options.only is not None and index not in options.only:
            continue
        record = dict(
            index=index,
            batch=n,
            states=states,
            components=components,
            steps=steps,
            forward=case(states, components, n, steps),
        )
        print(json.dumps(record), flush=True)

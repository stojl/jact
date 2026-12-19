"""Which stages should keep their cohorts in memory.

The default of ``_pallas.solve`` keeps a stage's cohorts in memory when the
model has enough grid hazards or payment tasks and the stage holds at least
``_pallas.CHUNKED_ELEMENTS`` cohort elements per thread (stage width over
``32 x warps``). ``e2`` chunks every stage of the default schedule, ``e16``
only the 512-lane stage. ``registers`` never chunks. The workload is that
of ``hazard_chunks.py``; a ``limit`` keeps one ring stage of its width.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from exposure_projection import model
from hazard_chunks import runner

from jact import _pallas

ELEMENTS = (2, 4, 8, 16)
# (states, components, limit in years)
CASES = [
    (2, 16, None),
    (4, 16, None),
    (4, 72, None),
    (8, 1, None),
    (8, 16, None),
    (16, 16, None),
    (8, 16, 10.0),
    (8, 16, 20.0),
    (16, 16, 5.0),
    (16, 16, 20.0),
]


def threshold(fn, elements):
    def run(*args):
        with patch.object(_pallas, "CHUNKED_ELEMENTS", elements):
            return fn(*args)

    return run


def case(states, components, limit, n=8192):
    base, flows = model(states, components)
    options = dict(n=n, limit=limit)
    default = runner(base, flows, "pallas", **options)
    functions = {
        "jax": runner(base, flows, "jax", **options),
        "registers": runner(base, flows, "pallas", chunk_hazards=False, **options),
        **{f"e{e}": threshold(default, e) for e in ELEMENTS},
    }
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
    return compare(functions, (age, prior), n, 10, atol=1e-4)


if __name__ == "__main__":
    info = environment()
    here = Path(__file__)
    for path in (here, here.with_name("hazard_chunks.py")):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for index, (states, components, limit) in enumerate(CASES):
        result = case(states, components, limit)
        record = dict(
            index=index,
            states=states,
            components=components,
            limit=limit,
            forward=result,
        )
        print(json.dumps(record), flush=True)

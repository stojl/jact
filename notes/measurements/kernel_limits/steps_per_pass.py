"""Several steps per pass over the cohorts in memory.

The adapter patches the private ``steps_per_pass`` hook of ``_pallas.solve``
on top of forced chunked hazards (``chunk_hazards=True``). ``pallas-chunked``
advances every cohort in memory one step per pass. ``pallas-k{k}`` loads
each chunk of cohorts once, advances it ``k`` steps and stores it once,
then advances the cohorts born during those steps in a short vector of
lanes. ``pallas-k1`` runs that path one step per pass: it moves as many
cohort bytes as ``pallas-chunked`` and pays the overhead of the path, so
its difference from ``pallas-k8`` is what the cohort traffic costs.

The cases are the rings of ``hazard_chunks.py``: per-policy initial
points, annual occupancy and one discounted terminal total per component.
``limit`` sets a probability duration limit in years, which keeps a ring
of cohorts and a tail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from exposure_projection import model
from hazard_chunks import runner

CASES = [
    # (policies, states, components, limit, steps per pass)
    (8192, 8, 1, None, (1, 2, 4, 8)),
    (8192, 8, 16, None, (1, 2, 4, 8)),
    (8192, 8, 16, 5.0, (1, 2, 4, 8)),
    (8192, 16, 16, None, (1, 4)),
]


def case(states, components, n, limit, ks):
    base, flows = model(states, components)
    options = dict(n=n, limit=limit, chunk_hazards=True)
    functions = {
        "jax": runner(base, flows, "jax", n=n, limit=limit),
        "pallas-chunked": runner(base, flows, "pallas", **options),
    }
    for k in ks:
        functions[f"pallas-k{k}"] = runner(
            base, flows, "pallas", steps_per_pass=k, **options
        )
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
    for name in ("steps_per_pass.py", "hazard_chunks.py", "exposure_projection.py"):
        path = here.with_name(name)
        info[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for index, (n, states, components, limit, ks) in enumerate(CASES):
        if options.only is not None and index not in options.only:
            continue
        record = dict(
            index=index,
            batch=n,
            states=states,
            components=components,
            limit=limit,
            forward=case(states, components, n, limit, ks),
        )
        print(json.dumps(record), flush=True)

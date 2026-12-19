"""Chunked hazard evaluation with the cohorts in memory.

The adapter patches the private ``chunk_hazards`` hook of ``_pallas.solve``.
``pallas-registers`` keeps every cohort in registers and evaluates the
hazards across the whole stage width; from 16 grid payment tasks it stages
payment weights and evaluates their rates by chunks (the kernel before
this change). ``pallas-chunked`` keeps the cohorts in a scratch row per
state and evaluates every grid output (hazards, payment rates and event
masses) by chunks of ``32 x warps`` lanes. The default chooses chunking
from ``_pallas.CHUNKED_HAZARDS`` grid hazards or ``_pallas.CHUNKED_TASKS``
grid payment tasks; the record names its choice.

Each case runs the ring of ``exposure_projection.model`` (two hazards per
ring state) with per-policy initial points, annual occupancy and one
discounted terminal total per component. ``projected`` cases also permit
exposure projection on both Pallas solvers. ``limit`` sets a probability
duration limit in years, which keeps a ring of cohorts and a tail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import compare, environment
from exposure_projection import model

from jact import _pallas
from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

STEPS = 360


def runner(base, flows, engine, *, n, limit=None, **hook):
    solver = pointwise_solver(base, engine=engine)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    starts = np.arange(n, dtype=np.int32) % 2
    payment = Payments(weight=discount, terminal=True, group_by="component")
    if len(flows.names) == 1:
        payment = Payments(weight=discount, terminal=True)
    options = {} if limit is None else {"probability_duration_limit": limit}

    def run(age, prior):
        initial = base.state_space.initial_per_individual(
            state_indices=starts, duration=prior, initial_states=("s0", "s1")
        )
        result = solver.query(
            initial=initial,
            horizon=STEPS // 12,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            occupancy=Occupancy(),
            payments={"pv": payment},
            age=age,
            **options,
        )
        return {"occupancy": result.occupancy, **result.payments}

    if engine == "jax":
        return run

    def hooked(age, prior):
        with patch.object(_pallas, "solve", partial(original, **hook)):
            return run(age, prior)

    return hooked


original = _pallas.solve


def case(states, components, n, *, projected=False, limit=None):
    base, flows = model(states, components)
    options = dict(n=n, limit=limit, reassociate=projected)
    functions = {
        "jax": runner(base, flows, "jax", n=n, limit=limit),
        "pallas-registers": runner(
            base, flows, "pallas", chunk_hazards=False, **options
        ),
        "pallas-chunked": runner(base, flows, "pallas", chunk_hazards=True, **options),
    }
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    age = jnp.linspace(30.0, 60.0, n, dtype=dtype)
    prior = jnp.linspace(0.0, 3.0, n, dtype=dtype)
    updated = (age + 1.5, prior[::-1])
    return compare(functions, (age, prior), n, 10, atol=1e-4, updated_args=updated)


CASES = {
    # (policies, states, components, projected, limit)
    "float32": [
        (8192, 2, 1, False, None),
        (8192, 2, 16, False, None),
        (8192, 2, 72, False, None),
        (8192, 4, 1, False, None),
        (8192, 4, 16, False, None),
        (8192, 4, 72, False, None),
        (8192, 6, 16, False, None),
        (8192, 8, 1, False, None),
        (8192, 8, 16, False, None),
        (8192, 8, 72, False, None),
        (8192, 12, 16, False, None),
        (8192, 16, 1, False, None),
        (8192, 16, 16, False, None),
        (8192, 8, 16, False, 5.0),
        (8192, 8, 16, True, None),
        (8192, 8, 72, True, None),
        (1025, 8, 16, False, None),
        (1025, 16, 16, False, None),
    ],
    "float64": [
        (1025, 2, 72, False, None),
        (1025, 8, 16, False, None),
        (1025, 16, 16, False, None),
    ],
}


def default_choice(states, components, projected):
    """Mirror ``_pallas.solve``: every ring state keeps a duration grid."""
    hazards = 2 * states if states > 1 else 1
    tasks = 0 if projected else components
    return hazards >= _pallas.CHUNKED_HAZARDS or tasks >= _pallas.CHUNKED_TASKS


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*", help="Case indices to run.")
    options = parser.parse_args()
    info = environment()
    here = Path(__file__)
    for path in (here, here.with_name("exposure_projection.py")):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    precision = "float64" if jax.config.jax_enable_x64 else "float32"
    for index, (n, states, components, projected, limit) in enumerate(CASES[precision]):
        if options.only is not None and index not in options.only:
            continue
        result = case(states, components, n, projected=projected, limit=limit)
        record = dict(
            index=index,
            precision=precision,
            batch=n,
            states=states,
            components=components,
            projected=projected,
            limit=limit,
            default_chunked=default_choice(states, components, projected),
            forward=result,
        )
        print(json.dumps(record), flush=True)

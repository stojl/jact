"""The cost of exposure projection after chunked hazards.

The adapter patches the private ``reassociate`` and ``chunk_hazards`` hooks
of ``_pallas.solve`` and its ``PROJECTED_TASKS`` threshold. Each case runs
the ring of ``exposure_projection.model`` with per-policy initial points,
annual occupancy and one discounted terminal total per component.

``rates`` components are state rates as in ``exposure_projection``. With
``lumps`` they are transition lumps instead: component ``k`` pays on the
edge from ring state ``k // 2 % states`` to the next ring state for even
``k`` and to death for odd ``k``. Odd components also read the age; no
rate reads the clock, so every component is eligible.

Variants:

- ``pallas``: the default plan without reassociation.
- ``pallas-projected``: reassociation with the default threshold.
- ``pallas-projected-all``: reassociation with every eligible row
  projected (``PROJECTED_TASKS = 1``).

The ``threshold`` group forces chunked hazards on the eight- and
sixteen-state rings, where every row serves ``components / states`` rates.
The ``register`` group keeps the default choice, under which projection
leaves too few grid tasks to chunk the hazards. ``lumps`` covers
transition lumps on both paths. Run the same cases on an older revision
by pointing ``PYTHONPATH`` at its ``src``; variants it lacks are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from benchmark_kernel_limits import ring
from compare_solvers import compare, environment
from exposure_projection import model as rate_model

from jact import _pallas
from jact import cashflows as cf
from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

STEPS = 360
original = _pallas.solve


def lump_model(states, components):
    base, _, _, _ = ring(states, 0)
    names = base.state_space.states

    def rate(k):
        policy = k % 2

        def fn(t, d, *, age):
            value = (1.0 + 0.1 * k) * (1.0 + 0.2 * jnp.exp(-(1 + 0.05 * k) * d))
            if policy:
                value = value * (1.0 + 0.002 * (age - 45.0))
            return value

        return pointwise(fn)

    def edge(k):
        i = k // 2 % states
        if k % 2 == 0 and states > 1:
            return names[i], names[(i + 1) % states]
        return names[i], "dead"

    flows = base.state_space.cashflows(
        {f"l{k}": cf.TransitionLump({edge(k): rate(k)}) for k in range(components)}
    )
    return base, flows


def runner(base, flows, engine, *, n, threshold=None, **hook):
    solver = pointwise_solver(base, engine=engine)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    starts = np.arange(n, dtype=np.int32) % 2
    payment = Payments(weight=discount, terminal=True, group_by="component")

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
        )
        return {"occupancy": result.occupancy, **result.payments}

    if engine == "jax":
        return run

    def hooked(age, prior):
        rule = (
            patch.object(_pallas, "PROJECTED_TASKS", threshold, create=True)
            if threshold is not None
            else nullcontext()
        )
        with patch.object(_pallas, "solve", partial(original, **hook)), rule:
            return run(age, prior)

    return hooked


def case(states, components, n, *, lumps=False, chunk=None, found=None):
    base, flows = (lump_model if lumps else rate_model)(states, components)
    options = dict(n=n, chunk_hazards=chunk)
    functions = {
        "jax": runner(base, flows, "jax", n=n),
        "pallas": runner(base, flows, "pallas", **options),
        "pallas-projected": runner(
            base, flows, "pallas", reassociate=True, diagnostics=found, **options
        ),
    }
    if hasattr(_pallas, "PROJECTED_TASKS"):
        functions["pallas-projected-all"] = runner(
            base, flows, "pallas", reassociate=True, threshold=1, **options
        )
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    age = jnp.linspace(30.0, 60.0, n, dtype=dtype)
    prior = jnp.linspace(0.0, 3.0, n, dtype=dtype)
    updated = (age + 1.5, prior[::-1])
    return compare(functions, (age, prior), n, 10, atol=1e-4, updated_args=updated)


CASES = {
    # (policies, states, components, lumps, chunk_hazards)
    "threshold": [
        (8192, 8, 16, False, True),
        (8192, 8, 32, False, True),
        (8192, 8, 48, False, True),
        (8192, 8, 64, False, True),
        (8192, 8, 96, False, True),
        (8192, 16, 32, False, True),
        (8192, 16, 64, False, True),
        (8192, 16, 128, False, True),
    ],
    "register": [
        (8192, 2, 1, False, None),
        (8192, 2, 16, False, None),
        (8192, 2, 72, False, None),
        (8192, 4, 72, False, None),
        (1025, 2, 72, False, None),
    ],
    "lumps": [
        (8192, 2, 16, True, None),
        (8192, 2, 72, True, None),
        (8192, 4, 72, True, None),
        (8192, 8, 32, True, True),
        (8192, 8, 128, True, True),
    ],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=sorted(CASES), required=True)
    parser.add_argument("--only", type=int, nargs="*", help="Case indices to run.")
    options = parser.parse_args()
    info = environment()
    here = Path(__file__)
    for path in (here, here.with_name("exposure_projection.py")):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["pallas_source"] = hashlib.sha256(
        Path(_pallas.__file__).read_bytes()
    ).hexdigest()
    info["projected_tasks"] = getattr(_pallas, "PROJECTED_TASKS", None)
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    precision = "float64" if jax.config.jax_enable_x64 else "float32"
    for index, (n, states, components, lumps, chunk) in enumerate(CASES[options.group]):
        if options.only is not None and index not in options.only:
            continue
        found = []
        result = case(states, components, n, lumps=lumps, chunk=chunk, found=found)
        record = dict(
            group=options.group,
            index=index,
            precision=precision,
            batch=n,
            states=states,
            components=components,
            lumps=lumps,
            chunk_hazards=chunk,
            forward=result,
        )
        if found:
            chosen = found[-1]
            rows = getattr(chosen, "rows", None) or getattr(chosen, "states", ())
            record["projection"] = dict(
                tasks=len(chosen.tasks),
                rows=len(rows),
                rejected=sorted(set(chosen.rejected.values())),
            )
        print(json.dumps(record), flush=True)

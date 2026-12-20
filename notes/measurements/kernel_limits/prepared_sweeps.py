"""Preparation in chunked sweeps.

Chunked solves are bound by evaluating every hazard and payment rate once
per lane and step (``steps-per-pass.md``, ``occupancy.md``). Preparation
(``pointwise_solver(prepare=True)``) traces the callbacks into one graph
and replaces values that repeat across steps, such as duration-only and
policy-only subexpressions, with prepared operands. ``pallas`` and
``pallas-prepared`` use the default plan (cohorts in memory, one kernel);
JAX is the oracle. All three run in one process with interleaved samples.

The cases are the rings of ``hazard_chunks.py``: per-policy initial
points, annual occupancy and one discounted terminal total per component.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import compare, environment
from exposure_projection import model

from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

STEPS = 360
CASES = [
    # (policies, states, components)
    (8192, 8, 16),
    (8192, 8, 64),
    (8192, 16, 16),
]


def runner(base, flows, engine, *, n, prepare=False):
    solver = pointwise_solver(base, engine=engine, prepare=prepare)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    starts = np.arange(n, dtype=np.int32) % 2
    payment = Payments(weight=discount, terminal=True, group_by="component")
    if len(flows.names) == 1:
        payment = Payments(weight=discount, terminal=True)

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

    return run


def placement(states, components, n):
    """What preparation chose for each callback in the query, by reason."""
    from jact import _queries
    from jact.experimental import _lower_requests

    base, flows = model(states, components)
    solver = pointwise_solver(base, engine="pallas", prepare=True)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    payments = {"pv": Payments(weight=discount, terminal=True, group_by="component")}
    records = []

    def trace(age, prior):
        initial = base.state_space.initial_per_individual(
            state_indices=np.arange(n, dtype=np.int32) % 2,
            duration=prior,
            initial_states=("s0", "s1"),
        )
        options = dict(
            initial=initial,
            horizon=STEPS // 12,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            age=age,
        )
        private = _lower_requests(options, Occupancy(), payments, None)
        plan, inputs, _ = _queries.prepare_queries(
            base,
            occupancy=private[0],
            payments=private[1],
            measures=private[2],
            checkpoint_every=None,
            **options,
        )
        solver._automatic(plan, inputs, records)
        return age

    values = jnp.linspace(0.0, 1.0, n, dtype=jnp.float32)
    jax.eval_shape(trace, values, values)
    reasons = Counter(f"{r['domain']}: {r['reason']}" for r in records)
    return dict(
        records=len(records),
        bytes=sum(int(r["bytes"]) for r in records),
        reasons=dict(reasons),
    )


def case(states, components, n):
    base, flows = model(states, components)
    functions = {
        "jax": runner(base, flows, "jax", n=n),
        "pallas": runner(base, flows, "pallas", n=n),
        "pallas-prepared": runner(base, flows, "pallas", n=n, prepare=True),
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
    for name in ("prepared_sweeps.py", "exposure_projection.py"):
        path = here.with_name(name)
        info[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for index, (n, states, components) in enumerate(CASES):
        if options.only is not None and index not in options.only:
            continue
        record = dict(
            index=index,
            batch=n,
            states=states,
            components=components,
            preparation=placement(states, components, n),
            forward=case(states, components, n),
        )
        print(json.dumps(record), flush=True)

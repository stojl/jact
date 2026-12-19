"""Exposure projection through the solver's own transitions and sampling.

The adapter patches the private ``reassociate`` hook of ``_pallas.solve``.
Eligibility comes from the traced cell program (``jact._projection``): a
state-rate task is projected when neither its rate nor its component
weights read the clock, all views are terminal and they share one weight.
Everything else stays in the step loop of the ordinary Pallas kernel.

Each case compares ordinary JAX, the existing Pallas solver with its default
schedule and the projected Pallas solver on one query: annual occupancy and
one discounted terminal total per component. From 16 grid payment tasks the
existing solver evaluates their rates a few lanes at a time inside each
step (``_pallas.CHUNKED_TASKS``). ``pallas-unchunked`` forces the former
full-width evaluation where its compilation stays affordable.

Rates of odd components also read the policy's age. ``clock`` components
additionally read the clock, so they must stay in the loop. With
``per-policy`` initial conditions, policies alternate between starting in
``s0`` and ``s1`` with initial durations spread over 0-3 years. The
hand-written two-state prototype (``payment_projection.py``) runs alongside
where its assumptions hold.
The ``schedules`` group repeats the multi-state cases with fixed warps per
stage width (64, 128, 256, 512) on both Pallas solvers.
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
from benchmark_kernel_limits import ring
from compare_solvers import compare, environment

from jact import _pallas, _physical
from jact import cashflows as cf
from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

STEPS = 360


def model(states, components, clock=0):
    """The M2 ring with ``components`` rates; the last ``clock`` read time."""
    base, _, _, _ = ring(states, 0)
    names = base.state_space.states

    def rate(k):
        policy = k % 2
        reads_clock = k >= components - clock

        def fn(t, d, *, age):
            value = (1.0 + 0.1 * k) * (1.0 + 0.2 * jnp.exp(-(1 + 0.05 * k) * d))
            if policy:
                value = value * (1.0 + 0.002 * (age - 45.0))
            if reads_clock:
                value = value * jnp.exp(-0.01 * t)
            return value

        return pointwise(fn)

    flows = base.state_space.cashflows(
        {f"c{k}": cf.StateRate({names[k % states]: rate(k)}) for k in range(components)}
    )
    return base, flows


def runner(
    base, flows, engine, *, per_policy, n, reassociate=False, found=None, chunk=None
):
    solver = pointwise_solver(base, engine=engine)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    starts = np.arange(n, dtype=np.int32) % 2
    payment = Payments(weight=discount, terminal=True, group_by="component")
    if len(flows.names) == 1:
        payment = Payments(weight=discount, terminal=True)

    def run(age, prior):
        initial = (
            base.state_space.initial_per_individual(
                state_indices=starts, duration=prior, initial_states=("s0", "s1")
            )
            if per_policy
            else "s0"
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

    if not reassociate and chunk is None:
        return run

    def hooked(age, prior):
        hook = partial(
            _pallas.solve,
            reassociate=reassociate,
            diagnostics=found,
            chunk_payments=chunk,
        )
        with patch.object(_pallas, "solve", hook):
            return run(age, prior)

    return hooked


def scheduled(fn, schedule):
    warps = dict(zip((64, 128, 256, 512), map(int, schedule), strict=True))

    def solve(*args):
        with patch.object(_physical, "_warps", warps.__getitem__):
            return fn(*args)

    return solve


def case(
    states,
    components,
    n,
    *,
    clock=0,
    per_policy=True,
    prototype=False,
    schedules=(),
    unchunked=False,
):
    base, flows = model(states, components, clock)
    if prototype:
        # The prototype's own rates, without the policy factor.
        assert (states, components, clock, per_policy) == (2, 72, 0, False)
        base, flows = ring(2, 72)[:2]
    found = []
    options = dict(per_policy=per_policy, n=n)
    functions = {
        "jax": runner(base, flows, "jax", **options),
        "pallas": runner(base, flows, "pallas", **options),
        "pallas-projected": runner(
            base, flows, "pallas", reassociate=True, found=found, **options
        ),
    }
    if unchunked:
        functions["pallas-unchunked"] = runner(
            base, flows, "pallas", chunk=False, **options
        )
    for schedule in schedules:
        for name in ("pallas", "pallas-projected"):
            functions[f"{name}-{schedule}"] = scheduled(functions[name], schedule)
    if prototype:
        from payment_projection import projected as prototype

        # The ordinary solver was measured with this fixture before.
        del functions["pallas"]
        functions["pallas-prototype"] = lambda age, prior: prototype(age)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    age = jnp.linspace(30.0, 60.0, n, dtype=dtype)
    prior = jnp.linspace(0.0, 3.0, n, dtype=dtype)
    args = (age, prior)
    updated = (age + 1.5, prior[::-1])
    result = compare(functions, args, n, 10, atol=1e-4, updated_args=updated)
    if found:
        chosen = found[-1]
        result["projection"] = dict(
            tasks=len(chosen.tasks),
            states=len({s for s, _ in chosen.rows}),
            rejected=sorted(set(chosen.rejected.values())),
            rejected_count=len(chosen.rejected),
        )
    return result


CASES = {
    # (policies, states, components, clock, per_policy)
    "float32": [
        (8192, 2, 1, 0, True),
        (8192, 2, 16, 0, True),
        (8192, 2, 36, 0, True),
        (8192, 2, 72, 0, True),
        (8192, 2, 72, 0, False),
        (8192, 4, 72, 0, True),
        (8192, 8, 72, 0, True),
        (8192, 6, 16, 0, True),
        (8192, 8, 16, 0, True),
        (8192, 2, 72, 36, True),
        (8192, 2, 72, 72, True),
        (1025, 2, 1, 0, True),
        (1025, 2, 72, 0, True),
        (1025, 8, 16, 0, True),
    ],
    "float64": [
        (1025, 2, 72, 0, True),
        (1025, 8, 16, 0, True),
    ],
    "schedules": [
        (8192, 4, 72, 0, True),
        (8192, 8, 72, 0, True),
        (8192, 6, 16, 0, True),
        (8192, 8, 16, 0, True),
    ],
}
SCHEDULES = ("1124", "1122")
# Full-width payment evaluation compiles for minutes beyond these cases.
UNCHUNKED = {
    (8192, 2, 16, 0, True),
    (8192, 2, 36, 0, True),
    (8192, 2, 72, 0, True),
    (8192, 6, 16, 0, True),
    (8192, 8, 16, 0, True),
    (1025, 8, 16, 0, True),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*", help="Case indices to run.")
    parser.add_argument("--prototype", action="store_true")
    parser.add_argument("--group", choices=sorted(CASES))
    options = parser.parse_args()
    info = environment()
    here = Path(__file__)
    for path in (here, here.with_name("payment_projection.py")):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    precision = "float64" if jax.config.jax_enable_x64 else "float32"
    group = options.group or precision
    schedules = SCHEDULES if group == "schedules" else ()
    if options.prototype:
        result = case(2, 72, 8192, per_policy=False, prototype=True)
        print(json.dumps(dict(case="prototype", forward=result)), flush=True)
    for index, (n, states, components, clock, per_policy) in enumerate(CASES[group]):
        if options.only is not None and index not in options.only:
            continue
        result = case(
            states,
            components,
            n,
            clock=clock,
            per_policy=per_policy,
            schedules=schedules,
            unchunked=group == "float32"
            and (n, states, components, clock, per_policy) in UNCHUNKED,
        )
        record = dict(
            index=index,
            group=group,
            precision=precision,
            batch=n,
            states=states,
            components=components,
            clock=clock,
            per_policy=per_policy,
            forward=result,
        )
        print(json.dumps(record), flush=True)

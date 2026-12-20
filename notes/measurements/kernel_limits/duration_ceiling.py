"""Ceiling on what tabulating duration-only factors could save.

The rings of ``hazard_chunks.py`` evaluate ``exp`` of a multiple of the
duration in every hazard and payment rate, once per lane and step. The
``linear`` variant replaces each of those with ``1 + 0.01 x``, which keeps
every function duration-dependent (the plan and storage are unchanged)
but costs one fused multiply-add. Its time bounds what preparing those
factors as tables by cell could gain. ``linear`` computes a different
model, so only time is compared. Both run in one process with alternating
samples, on the default Pallas plan.
"""

from __future__ import annotations

import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from prepared_sweeps import runner

import jact
from jact import cashflows as cf
from jact.experimental import pointwise, pointwise_solver

CASES = [(8, 1), (8, 16), (8, 64), (16, 16)]


def ring(states, components, linear):
    """``exposure_projection.model`` with ``exp`` of durations replaceable."""
    e = (lambda x: 1.0 + 0.01 * x) if linear else jnp.exp
    names = tuple(f"s{i}" for i in range(states)) + ("dead",)
    transitions = {}
    for i in range(states):
        transitions[(names[i], names[(i + 1) % states])] = pointwise(
            lambda t, d, *, age, i=i: (0.08 + 0.01 * i) * (1 + e(-d))
        )
        transitions[(names[i], "dead")] = pointwise(
            lambda t, d, *, age, i=i: (
                0.004
                * jnp.exp(0.06 * (age + t - 50))
                * (1 + 0.5 * e(-2 * d))
                * (1 + 0.1 * i)
            )
        )
    model = jact.Model(states=names, transitions=transitions)

    def rate(k):
        def fn(t, d, *, age):
            value = (1.0 + 0.1 * k) * (1.0 + 0.2 * e(-(1 + 0.05 * k) * d))
            return value * (1.0 + 0.002 * (age - 45.0)) if k % 2 else value

        return pointwise(fn)

    flows = model.state_space.cashflows(
        {f"c{k}": cf.StateRate({names[k % states]: rate(k)}) for k in range(components)}
    )
    return model, flows


if __name__ == "__main__":
    assert not jax.config.jax_enable_x64, "The cases are float32."
    n = 8192
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
    for states, components in CASES:
        runs, storage = {}, {}
        for linear in (False, True):
            model, flows = ring(states, components, linear)
            storage[linear] = (
                pointwise_solver(model, engine="pallas")
                .explain(
                    initial="s0",
                    horizon=30,
                    steps_per_unit=12,
                    record_every=12,
                    cashflows=flows,
                    age=age,
                )
                .storage
            )
            run = jax.jit(runner(model, flows, "pallas", n=n))
            runs[linear] = run.lower(age, prior).compile()
            jax.block_until_ready(runs[linear](age, prior))
        assert storage[False] == storage[True], storage
        samples = {False: [], True: []}
        for r in range(12):
            for linear in (False, True) if r % 2 else (True, False):
                start = time.perf_counter()
                jax.block_until_ready(runs[linear](age, prior))
                samples[linear].append(1000 * (time.perf_counter() - start))
        exact, cheap = (float(np.median(samples[k][2:])) for k in (False, True))
        record = dict(
            states=states,
            components=components,
            storage=storage[False],
            exp_ms=samples[False][2:],
            linear_ms=samples[True][2:],
            saving=1 - cheap / exact,
        )
        print(json.dumps(record), flush=True)
        sys.stdout.flush()

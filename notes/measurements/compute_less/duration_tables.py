"""Duration tables: the existing preparation with a placement rule that also
cuts every nontrivial duration-only value (heavy or not).

Run: PYTHONPATH=src:benchmarks:tests:. python duration_tables.py {ip|8x16}
"""

import json
import sys
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import product_workload as ip
from compare_solvers import compare

import jact
from jact import _pointwise
from jact import cashflows as cf
from jact._physical import place as original
from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments


def place_tables(analysis, engine=None, *, vectors=True):
    base = original(analysis, engine, vectors=vectors)
    kinds = {}
    for cuts in base.values():
        kinds.update(cuts)
    for a in analysis.candidates():
        if (
            a.dependencies == frozenset({"duration"})
            and not a.shape
            and a.operations >= 2
        ):
            kinds.setdefault(a.var, "duration")
    return {
        name: {v: k for v, k in kinds.items() if v in analysis.needed(out, kinds)}
        for name, out in analysis.outputs.items()
    }


def ring(states, components):
    names = tuple(f"s{i}" for i in range(states)) + ("dead",)

    def nxt(i):
        return pointwise(lambda t, d, *, age: (0.08 + 0.01 * i) * (1 + jnp.exp(-d)))

    def die(i):
        return pointwise(
            lambda t, d, *, age: (
                0.004
                * jnp.exp(0.06 * (age + t - 50))
                * (1 + 0.5 * jnp.exp(-2 * d))
                * (1 + 0.1 * i)
            )
        )

    tr = {}
    for i in range(states):
        tr[(names[i], names[(i + 1) % states])] = nxt(i)
        tr[(names[i], "dead")] = die(i)
    model = jact.Model(states=names, transitions=tr)

    def rate(k):
        def fn(t, d, *, age):
            v = (1.0 + 0.1 * k) * (1.0 + 0.2 * jnp.exp(-(1 + 0.05 * k) * d))
            return v * (1.0 + 0.002 * (age - 45.0)) if k % 2 else v

        return pointwise(fn)

    flows = model.state_space.cashflows(
        {f"c{k}": cf.StateRate({names[k % states]: rate(k)}) for k in range(components)}
    )
    return model, flows


def ring_fn(model, flows, n, engine, prepare, records):
    solver = pointwise_solver(model, engine=engine, prepare=prepare)
    disc = pointwise(lambda t: jnp.exp(-0.03 * t))
    starts = np.arange(n, dtype=np.int32) % 2

    def run(age, prior):
        init = model.state_space.initial_per_individual(
            state_indices=starts, duration=prior, initial_states=("s0", "s1")
        )
        r = solver.query(
            initial=init,
            horizon=30,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            occupancy=Occupancy(),
            payments={"pv": Payments(weight=disc, terminal=True, group_by="component")},
            age=age,
        )
        return {"occupancy": r.occupancy, **r.payments}

    return run


def variants(make, engines=("jax", "pallas")):
    fns = {"jax-ordinary": make("jax", False)}
    for engine in engines:
        if engine != "jax":
            fns[f"{engine}-ordinary"] = make(engine, False)
        fns[f"{engine}-prepared"] = make(engine, True)
        inner = make(engine, True)

        def tables(*a, inner=inner):
            with patch.object(_pointwise, "place", place_tables):
                return inner(*a)

        fns[f"{engine}-tables"] = tables
    return fns


FAILED = {}


def summarize(label, result):
    out = {k: {"failed": v[:120]} for k, v in FAILED.items()}
    for k, v in result["variants"].items():
        out[k] = dict(
            ms=round(v["median_ms"], 2),
            compile_s=round((v["compile_ms"] or 0) / 1e3, 1),
            scratch_mb=round((v["temporary_bytes"] or 0) / 1e6, 1),
            err=max(v["max_abs_errors"]),
        )
    print(json.dumps({"case": label, **out}), flush=True)


n = 8192
which = sys.argv[1]
if which == "ip":
    inputs = ip.portfolio(n)
    keys = ("age", "salary", "claim_share")

    def make(engine, prepare):
        def run(age, salary, share):
            data = dict(inputs, age=age, salary=salary, claim_share=share)
            r = ip.solve("pointwise", data, horizon=30, engine=engine, prepare=prepare)
            return r.probability, r.cashflows["pv"]

        return run

    args = tuple(inputs[k] for k in keys)
    upd = (args[0] + 1.0, args[1] * 1.1, args[2][::-1])
    summarize(
        "income protection",
        compare(
            variants(make), args, n, 10, atol=1e-2, updated_args=upd, failures=FAILED
        ),
    )
else:
    st, co = map(int, which.split("x"))
    model, flows = ring(st, co)
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)

    def make(engine, prepare):
        return ring_fn(model, flows, n, engine, prepare, None)

    summarize(
        f"ring {which}",
        compare(
            variants(make),
            (age, prior),
            n,
            10,
            atol=1e-4,
            updated_args=(age + 1.5, prior[::-1]),
        ),
    )

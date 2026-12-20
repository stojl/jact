"""Shares of payments and occupancy output in the income protection query,
and exposure projection on Pallas.

Run: PYTHONPATH=src:benchmarks:tests:. python output_shares.py
"""

import json
import time
from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import product_workload as ip

from jact import _pallas
from jact.experimental import Shared, pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

n = 8192
inputs = ip.portfolio(n)
model, flows = ip.pointwise_model()
disc = pointwise(lambda t: jnp.exp(-0.025 * t))
original = _pallas.solve


def make(engine, occupancy, payments, project=False):
    solver = pointwise_solver(model, engine=engine, prepare=True)

    def run(age, salary):
        data = {
            k: v
            for k, v in inputs.items()
            if k not in ("claim_duration", "claim_share")
        }
        data.update(age=age, salary=salary, rates=Shared(ip.tables()))
        init = model.state_space.initial_distribution(
            {
                "active": {"mass": 1 - inputs["claim_share"], "duration": 0.0},
                "disabled": {
                    "mass": inputs["claim_share"],
                    "duration": inputs["claim_duration"],
                },
            },
            normalise=False,
        )
        kw = {}
        if occupancy:
            kw["occupancy"] = Occupancy()
        if payments:
            kw["payments"] = {
                "pv": Payments(weight=disc, terminal=True, group_by="component")
            }
        ctx = (
            patch.object(_pallas, "solve", partial(original, reassociate=True))
            if project
            else patch.object(_pallas, "solve", original)
        )
        with ctx:
            r = solver.query(
                initial=init,
                horizon=30,
                steps_per_unit=12,
                record_every=12,
                cashflows=flows,
                **kw,
                **data,
            )
        return r.occupancy, r.payments

    return run


args = (inputs["age"], inputs["salary"])
for engine in ("pallas", "jax"):
    cases = {
        "occupancy+payments": (True, True),
        "occupancy": (True, False),
        "payments": (False, True),
    }
    if engine == "pallas":
        cases["occupancy+payments, projected"] = (True, True, True)
    for name, spec in cases.items():
        f = jax.jit(make(engine, *spec)).lower(*args).compile()
        jax.block_until_ready(f(*args))
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            jax.block_until_ready(f(*args))
            ts.append(1000 * (time.perf_counter() - t0))
        print(
            json.dumps(
                dict(
                    engine=engine,
                    case=name,
                    ms=round(float(np.median(ts[2:])), 2),
                    scratch_mb=round(f.memory_analysis().temp_size_in_bytes / 1e6, 1),
                )
            ),
            flush=True,
        )

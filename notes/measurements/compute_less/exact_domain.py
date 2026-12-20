"""Exact duration domain: the existing ring + tail at 10 years on the income
protection model, and on a variant whose disabled mortality loading reads
min(d, 10), so every disabled function is constant beyond 10 years.

Run: PYTHONPATH=src:benchmarks:tests:. python exact_domain.py {pallas|jax}
"""

import json
import sys
import time
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import product_workload as ip

from jact.experimental import pointwise

capped = pointwise(
    lambda t, d, *, attained, female: (
        ip._gompertz(attained, female)
        * (1.0 + 4.0 * jnp.exp(-1.5 * jnp.minimum(d, 10.0)))
    )
)
n = 8192
inputs = ip.portfolio(n)
engine = sys.argv[1]


def make(variant, limit):
    def run(age, salary):
        data = dict(inputs, age=age, salary=salary)
        ctx = (
            patch.object(ip, "_disabled_death", capped)
            if variant == "capped"
            else patch.object(ip, "_disabled_death", ip._disabled_death)
        )
        opts = {} if limit is None else dict(probability_duration_limit=limit)
        with ctx:
            r = ip.solve(
                "pointwise", data, horizon=30, engine=engine, prepare=True, **opts
            )
        return jnp.stack(list(r.cashflows["annual"].values())), jnp.stack(
            list(r.cashflows["pv"].values())
        )

    return run


args = (inputs["age"], inputs["salary"])
runs, outs = {}, {}
for variant in ("original", "capped"):
    for limit in (None, 10.0):
        key = (variant, limit)
        t0 = time.perf_counter()
        runs[key] = jax.jit(make(variant, limit)).lower(*args).compile()
        comp = time.perf_counter() - t0
        outs[key] = jax.device_get(runs[key](*args))
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            jax.block_until_ready(runs[key](*args))
            ts.append(1000 * (time.perf_counter() - t0))
        mem = runs[key].memory_analysis()
        ref = outs[(variant, None)]
        occ = float(
            np.max(np.abs(np.asarray(outs[key][0]) - np.asarray(ref[0])))
            / np.max(np.abs(np.asarray(ref[0])))
        )
        pv = float(
            np.max(np.abs(np.asarray(outs[key][1]) - np.asarray(ref[1])))
            / np.max(np.abs(np.asarray(ref[1])))
        )
        print(
            json.dumps(
                dict(
                    engine=engine,
                    variant=variant,
                    limit=limit,
                    ms=round(float(np.median(ts[2:])), 2),
                    compile_s=round(comp, 1),
                    scratch_mb=round(mem.temp_size_in_bytes / 1e6, 1),
                    annual_max_rel_vs_full=occ,
                    pv_rel_vs_full=pv,
                )
            ),
            flush=True,
        )

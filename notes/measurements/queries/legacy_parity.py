"""Q6 exit gate: equivalent query and legacy requests on each engine.

Each request pair asks for the same numbers. The legacy side uses
``probability`` and ``cashflow_views``; the query side uses occupancy,
payments and measures. Exposure is a declared unit state rate on the legacy
side and a separate measure on the query side. Both sides return the same
dictionary of arrays, so the legacy solve on each engine is the oracle.
The predeclared tolerance is a 5% median difference.
"""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from occupancy_schedules import MODEL, OPTIONS

from jact import cashflows as cf
from jact.experimental import Exposure, Occupancy, Payments, pointwise_solver


def discount(t, **kw):
    return jnp.exp(-0.03 * t)


def unit(t, d, **kw):
    return 1.0


BENEFITS = {
    "benefit": cf.StateRate({"disabled": lambda t, d, **kw: 1.0}),
    "premium": cf.StateRate({"healthy": lambda t, d, **kw: -0.1}),
    "death": cf.TransitionLump(
        {
            ("healthy", "dead"): lambda t, d, **kw: 5.0,
            ("disabled", "dead"): lambda t, d, **kw: 5.0,
        }
    ),
}
FLOWS = MODEL.state_space.cashflows(BENEFITS)
WITH_TIME = MODEL.state_space.cashflows(
    {**BENEFITS, "time": cf.StateRate({"disabled": unit})}
)
NAMES = tuple(BENEFITS)

# name: (legacy probability, legacy views, query arguments)
REQUESTS = {
    "occupancy": dict(legacy=dict(), query=dict(occupancy=Occupancy())),
    "raw": dict(
        legacy=dict(
            probability=None, cashflows=FLOWS, cashflow_views={"raw": cf.Raw()}
        ),
        query=dict(cashflows=FLOWS, payments={"raw": Payments(group_by="component")}),
    ),
    "pv": dict(
        legacy=dict(
            probability=None,
            cashflows=FLOWS,
            cashflow_views={"pv": cf.Total(terminal=True, weight=discount)},
        ),
        query=dict(
            cashflows=FLOWS, payments={"pv": Payments(terminal=True, weight=discount)}
        ),
    ),
    "combined": dict(
        legacy=dict(
            cashflows=WITH_TIME,
            cashflow_views={
                "raw": cf.Group(NAMES),
                "pv": cf.Group(NAMES, terminal=True, weight=discount),
                "time": cf.Raw("time"),
            },
        ),
        query=dict(
            cashflows=FLOWS,
            occupancy=Occupancy(),
            payments={
                "raw": Payments(),
                "pv": Payments(terminal=True, weight=discount),
            },
            measures={"time": Exposure("disabled")},
        ),
    ),
}


def legacy(engine, request, scale):
    result = pointwise_solver(MODEL, engine=engine).solve(
        **OPTIONS, **request["legacy"], scale=scale
    )
    out = {}
    if result.probability is not None:
        out["occupancy"] = result.probability
    for name, value in (result.cashflows or {}).items():
        out[name] = value
    return out


def query(engine, request, scale):
    result = pointwise_solver(MODEL, engine=engine).query(
        **OPTIONS, **request["query"], scale=scale
    )
    out = {}
    if result.occupancy is not None:
        out["occupancy"] = result.occupancy
    out.update(result.payments or {})
    out.update(result.measures or {})
    return out


def run(label, request, engine, n):
    scale = jnp.linspace(0.5, 1.5, n, dtype=jnp.float32)
    functions = {
        "legacy": lambda s: legacy(engine, request, s),
        "query": lambda s: query(engine, request, s),
    }
    return dict(
        request=label,
        engine=engine,
        forward=compare(functions, (scale,), n, 10, atol=1e-4),
    )


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    sizes = [int(x) for x in sys.argv[1:]] or [1025, 8192]
    engines = ["jax"] + (["pallas"] if jax.default_backend() == "gpu" else [])
    for n in sizes:
        for engine in engines:
            for label, request in REQUESTS.items():
                print(json.dumps(run(label, request, engine, n)), flush=True)

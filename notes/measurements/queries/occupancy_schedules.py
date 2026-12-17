"""Compare several occupancy schedules in one solve with separate legacy solves.

Each scenario returns identical trees from every variant. The legacy variant
runs one ordinary JAX solve per requested schedule. Gradients differentiate
a weighted total of disabled occupancy and exposure with respect to each
policy's onset scale. Flag shared medians over 10% slower than the
unshared control and report actual scratch separately from logical bytes.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment

import jact
from jact import cashflows as cf
from jact._queries import Exposure, Occupancy, prepare_queries
from jact.experimental import pointwise_solver

MODEL = jact.Model(
    states=("healthy", "disabled", "dead"),
    transitions={
        ("healthy", "disabled"): lambda t, d, **kw: (
            kw["scale"][:, None] * (0.01 + 0.002 * t)
        ),
        ("disabled", "healthy"): lambda t, d, **kw: 0.6 * jnp.exp(-0.8 * d),
        ("disabled", "dead"): lambda t, d, **kw: 0.03 + 0.001 * t,
        ("healthy", "dead"): lambda t, d, **kw: 0.005 + 0.0005 * t,
    },
)
OPTIONS: dict[str, Any] = dict(initial="healthy", horizon=30, steps_per_unit=12)
SCENARIOS = {
    # Monthly exposure inside annual and five-year snapshots. Base is 12.
    "nested": dict(snapshots={"annual": 12, "quinquennial": 60}, stream=1),
    # Coprime quarterly and eight-month snapshots. Base is one step.
    "coprime": dict(snapshots={"quarterly": 3, "eight": 8}, stream=None),
}


def legacy(scenario, scale):
    values = {}
    for name, every in scenario["snapshots"].items():
        values[name] = MODEL.solve(
            **OPTIONS, record_every=every, scale=scale
        ).probability
    if scenario["stream"]:
        exposure = MODEL.state_space.cashflows(
            {"time": cf.StateRate({"disabled": lambda t, d, **kw: 1.0})}
        )
        result = MODEL.solve(
            **OPTIONS,
            record_every=scenario["stream"],
            probability=None,
            cashflows=exposure,
            scale=scale,
        )
        values["time"] = result.cashflows["raw"]["time"]
    return values


@dataclass(frozen=True)
class SeparateHistory:
    """One history per request. A distinct type keeps JIT static keys separate."""

    path: tuple[str, ...]
    minimum: int
    stride: int
    duration_weighted: bool

    @property
    def key(self):
        return self.path


def fused(engine, scenario, scale, *, share=True):
    measures = (
        {"time": Exposure("disabled", every=scenario["stream"])}
        if scenario["stream"]
        else None
    )
    plan, inputs, placement = prepare_queries(
        MODEL,
        **OPTIONS,
        occupancy={
            name: Occupancy(every=every)
            for name, every in scenario["snapshots"].items()
        },
        measures=measures,
        scale=scale,
    )
    if not share:
        requests = tuple(SeparateHistory(*r) for r in plan.probability.requests)
        control = plan.probability._replace(requests=requests)
        assert control != plan.probability
        plan = plan._replace(probability=control)
    result = pointwise_solver(MODEL, engine=engine)._execute(plan, inputs, placement)
    values = dict(result.probability)
    if measures:
        values["time"] = result.cashflows["time"]
    return values


def total(fn):
    def loss(scale):
        # Occupancy rows sum to one. Differentiate disabled occupancy only.
        leaves = [x[..., 1] if x.ndim == 3 else x for x in jax.tree.leaves(fn(scale))]
        return sum(jnp.sum(x) * (i + 1) for i, x in enumerate(leaves)) / scale.size

    return lambda scale: jax.grad(loss)(scale)


def run(label, scenario, n):
    scale = jnp.linspace(0.5, 1.5, n, dtype=jnp.float32)
    functions = {
        "legacy": lambda s: legacy(scenario, s),
        "unshared": lambda s: fused("jax", scenario, s, share=False),
        "jax": lambda s: fused("jax", scenario, s),
    }
    if jax.default_backend() == "gpu":
        functions["pallas"] = lambda s: fused("pallas", scenario, s)
    forward = compare(functions, (scale,), n, 10)
    gradient = compare(
        {
            "legacy": total(functions["legacy"]),
            "unshared": total(functions["unshared"]),
            "jax": total(functions["jax"]),
        },
        (scale,),
        n,
        10,
    )
    plan = prepare_queries(
        MODEL,
        **OPTIONS,
        occupancy={
            name: Occupancy(every=every)
            for name, every in scenario["snapshots"].items()
        },
        scale=scale,
    )[0]
    histories = len({r.key for r in plan.probability.requests})
    history_bytes = (
        4 * (plan.config.n_steps // plan.record_every + 1) * n * len(plan.rows)
    )
    return dict(
        scenario=label,
        base=plan.record_every,
        occupancy_bytes=4 * sum(plan.output_sizes(n) or ()),
        # The reference scan reduces at the base interval before striding.
        base_history_bytes=history_bytes * histories,
        unshared_history_bytes=history_bytes * len(plan.probability.requests),
        forward=forward,
        gradient=gradient,
    )


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    sizes = [int(x) for x in sys.argv[1:]] or [1025, 8192]
    for n in sizes:
        for label, scenario in SCENARIOS.items():
            print(json.dumps(run(label, scenario, n)), flush=True)

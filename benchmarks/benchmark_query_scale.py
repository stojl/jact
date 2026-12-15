"""Compare inline rates and shared fields on a larger recurrent portfolio."""

import argparse
import json
from functools import partial

import jax.numpy as jnp
from compare_solvers import compare, environment

import jact
from jact._queries import (
    Exposure,
    Occupancy,
    Payments,
    TransitionCount,
    prepare_queries,
)
from jact.experimental import pointwise, pointwise_solver


def project(features, *, engine, shared, combined, form="array"):
    """Nine-state care portfolio.

    ``form="pointwise"`` states the same model for one policy and cell.
    """
    levels = tuple(f"care{i}" for i in range(7))
    states = ("active", *levels, "dead")
    local = form == "pointwise"
    mark = pointwise if local else (lambda fn: fn)

    def risk(features):
        if local:
            return jnp.exp(features[0] * 0.1)
        return jnp.exp(features[:, :1] * 0.1)

    def attained(t, features):
        if local:
            return features[1] + t
        return features[:, 1:2] + t

    def score(d, risk, attained):
        return risk * jnp.exp(0.01 * attained / (1.0 + d))

    def value(t, d, kw):
        if shared:
            return kw["score"]
        x = kw["features"]
        return score(d, risk(x), attained(t, x))

    def rate(scale):
        return mark(lambda t, d, **kw: scale * value(t, d, kw))

    transitions = {("active", "dead"): rate(0.005)}
    for index, state in enumerate(levels):
        transitions["active", state] = rate(0.01 + index * 0.001)
        transitions[state, "active"] = rate(0.3 - index * 0.02)
        transitions[state, "dead"] = rate(0.01 * (index + 1))

    fields = mark(dict(risk=risk, attained=attained, score=score)) if shared else None
    model = jact.Model(states=states, transitions=transitions, derived=fields)
    cash = model.state_space.cashflows(
        {
            "care": jact.cashflows.StateRate(
                {s: rate(i + 1.0) for i, s in enumerate(levels)}
            )
        }
    )
    options = dict(
        initial="active",
        horizon=5,
        steps_per_unit=12,
        record_every=12,
        features=features,
        probability_duration_limit=1.5,
    )
    if not shared:
        if not combined:
            return model.solve(**options)
        reference = model.state_space.cashflows(
            {
                "care": cash.component("care"),
                "time": jact.cashflows.StateRate(
                    {"care0": mark(lambda t, d, **kw: 1.0)}
                ),
                "count": jact.cashflows.TransitionLump(
                    {("care0", "dead"): mark(lambda t, d, **kw: 1.0)}
                ),
            }
        )
        return model.solve(
            **options,
            cashflows=reference,
            cashflow_views={
                "care": jact.cashflows.Raw("care", terminal=True),
                "time": jact.cashflows.Raw("time"),
                "count": jact.cashflows.Raw("count"),
            },
        )

    plan = prepare_queries(
        model,
        **options,
        occupancy=Occupancy(),
        cashflows=cash if combined else None,
        payments={"care": Payments(terminal=True)} if combined else None,
        measures={
            "time": Exposure("care0"),
            "count": TransitionCount(("care0", "dead")),
        }
        if combined
        else None,
    )
    return pointwise_solver(model, engine=engine)._execute(*plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1025, 16385])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    for batch in args.batches:
        x = jnp.stack(
            [jnp.linspace(-2.0, 2.0, batch), jnp.linspace(30.0, 70.0, batch)], axis=1
        )
        for combined in (False, True):
            functions = {
                name: partial(
                    project,
                    engine="pallas" if name == "pallas" else "jax",
                    shared=name != "inline",
                    combined=combined,
                )
                for name in (
                    ("inline", "jax") if args.cpu else ("inline", "jax", "pallas")
                )
            }
            result = compare(functions, (x,), batch, args.repeats, mass=1.0)
            print(json.dumps(dict(combined=combined, **result)), flush=True)

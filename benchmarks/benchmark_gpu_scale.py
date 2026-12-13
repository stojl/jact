"""Measure controls beyond the old state, feature and projection caps."""

import argparse
import json
from dataclasses import fields

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment

import jact


def measure(scenario, repeats):
    def rate(t, d, **kw):
        return 0.125 + d * 0.25 + 0.001 * kw["features"].sum(-1, keepdims=True)

    long = scenario in ("wide", "retained")
    states = tuple(f"s{i}" for i in range(2 if long else 9))
    edges = {("s0", s): rate for s in states[1:]}
    if long:
        edges["s1", "s0"] = rate
    model = jact.Model(states=states, transitions=edges)
    n = 3 if long else 65
    features = jnp.ones((n, 1 if long else 65))
    options = dict(
        initial="s0",
        horizon=1,
        steps_per_unit=4096 if long else 65,
        record_every=1024 if long else 5,
        probability_duration_limit=0.01 if scenario == "retained" else None,
    )
    forced = jact.experimental.pointwise_solver(model, engine="pallas")
    assert (
        jact.experimental.pointwise_solver(model)
        .explain(features=features, **options)
        .engine
        == "jax"
    )
    decision = forced.explain(features=features, **options)
    layout = {
        f.name: getattr(decision, f.name)
        for f in fields(decision)
        if f.name != "devices"
    }

    def project(solve):
        def run(x):
            return solve(features=x, **options)

        return jax.vmap(run) if scenario == "mapped" else run

    if scenario == "mapped":
        features = jnp.stack([features, 2 * features])
    result = compare(
        {"jax": project(model.solve), "pallas": project(forced.solve)},
        (features,),
        features.size // features.shape[-1],
        repeats,
        1.0,
        transfers=True,
    )
    return dict(
        profile="scale",
        scenario=scenario,
        steps=options["steps_per_unit"],
        layout_per_solve=layout,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=15)
    options = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    for name in ("wide", "retained", "compact", "mapped"):
        print(json.dumps(measure(name, options.repeats)), flush=True)

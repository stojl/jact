"""Small boundary comparisons for every reducer, custom trees and gradients."""

import argparse
import json

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment

import jact
from jact import cashflows as cf
from jact import probability as prob


def inspect(state):
    return {
        "density": tuple(carry.density for carry in state),
        "active": state[0].point_mass.value > 0.25,
        "max_index": state[1].density.argmax(-1),
    }


def measure(batch, steps, output, repeats):
    def rate(t, d, **kw):
        return kw["scale"] * (0.25 + 0.1 * d + kw["x"][:, None])

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): rate, ("b", "a"): rate}
    )
    declaration = model.state_space.cashflows(
        {
            "income": cf.StateRate({"b": rate}),
            "exit": cf.TransitionLump({("a", "b"): rate}),
        }
    )
    kwargs = dict(
        horizon=1,
        steps_per_unit=steps,
        record_every=5,
        probability=prob.StateProbability() if output == "grad" else output,
        cashflows=declaration,
        cashflow_views={"total": cf.Total(), "pv": cf.Total(terminal=True)},
    )
    if isinstance(output, (prob.Tail, prob.Full)):
        kwargs["probability_duration_limit"] = 0.35

    def project(solve, params, mass):
        initial = jact.InitialDistribution(
            {"a": {"mass": mass, "duration": 0.125}}, normalise=False
        )
        result = solve(initial=initial, **kwargs, **params)
        if output == "grad":
            return result.probability[-1, :, 0].sum() + result.cashflows["pv"].sum()
        return result

    def variant(solve):
        def run(params, mass):
            return project(solve, params, mass)

        return jax.value_and_grad(run) if output == "grad" else run

    params = {"scale": jnp.float32(0.3), "x": jnp.linspace(0.1, 0.3, batch)}
    mass = jnp.linspace(0.0, 1.5, batch)
    auto = jact.experimental.pointwise_solver(model)
    forced = jact.experimental.pointwise_solver(model, engine="pallas")
    functions = {"jax": variant(model.solve), "auto": variant(auto.solve)}
    if output != "grad" and output is not inspect:
        functions["pallas"] = variant(forced.solve)
    check_mass = isinstance(
        output, (prob.StateProbability, prob.MarginalComponents, prob.Full)
    )
    result = compare(
        functions,
        (params, mass),
        batch,
        repeats,
        jax.device_get(mass) if check_mass else None,
        transfers=True,
    )
    assert result["variants"]["auto"]["triton_calls"] == 0
    return dict(
        steps=steps,
        output="grad"
        if output == "grad"
        else "custom"
        if output is inspect
        else type(output).__name__,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=65)
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--repeats", type=int, default=15)
    options = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    for output in (
        None,
        prob.StateProbability(),
        prob.DensityProbability(),
        prob.Density(),
        prob.PointMass(),
        prob.MarginalComponents(),
        prob.Tail(),
        prob.Full(),
        inspect,
        "grad",
    ):
        print(
            json.dumps(measure(options.batch, options.steps, output, options.repeats)),
            flush=True,
        )

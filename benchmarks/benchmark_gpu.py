"""Compare the staged prototype and generated solvers on the same models."""

import argparse
import json

import jax
import jax.numpy as jnp

import benchmark_persistent as prototype
import jact
from jact.solver import _prepare_solve
from compare_solvers import compare, environment


def workload(profile, scenario):
    if profile in ("chain", "compact"):

        def rate(t, d, **kw):
            base = 0.0004 * kw["age"][:, None]
            return base if profile == "compact" else base * (1 + jnp.exp(-d))

        model = jact.Model(
            states=("a", "b", "c"), transitions={("a", "b"): rate, ("b", "c"): rate}
        )
        return model, dict(initial="a", horizon=30, steps_per_unit=12), None
    case = getattr(prototype, profile)()

    def adapt(fn):
        return lambda t, d, **kw: fn(t, d, kw["age"][:, None])

    edges = prototype.EDGES
    model = jact.Model(
        states=prototype.STATES,
        transitions=dict(zip(edges, map(adapt, case.rates), strict=True)),
    )
    space = model.state_space
    initial = space.initial_distribution(
        {
            "active": {"mass": prototype.INITIAL[0], "duration": 0.0},
            "disabled": {
                "mass": prototype.INITIAL[1],
                "duration": prototype.PRIOR_DURATION,
            },
        }
    )
    kwargs = dict(
        initial=initial,
        horizon=30,
        steps_per_unit=12,
        record_every=1 if scenario == "probability" else 12,
    )
    if scenario != "probability":
        benefit = adapt(case.benefit)
        kwargs["cashflows"] = space.cashflows(
            {
                "benefit": jact.cashflows.StateRate({"disabled": benefit}),
                "death": jact.cashflows.TransitionLump(
                    {edges[1]: benefit, edges[3]: benefit}
                ),
            }
        )
        kwargs["cashflow_views"] = {
            "pv": jact.cashflows.Total(
                terminal=True, weight=lambda t, **kw: case.discount(t)
            )
        }
    if scenario == "terminal":
        kwargs["probability"] = None
    return model, kwargs, case


def variants(profile, scenario):
    model, kwargs, case = workload(profile, scenario)
    functions = {"jax": lambda age: model.solve(age=age, **kwargs)}
    for name, pair, grow in [
        ("paired", True, False),
        ("growing", False, True),
        ("both", True, True),
    ]:

        def variant(age, pair=pair, grow=grow):
            plan, inputs = _prepare_solve(model, age=age, **kwargs)
            return plan.scan_variant(inputs, pair=pair, grow=grow)

        functions[name] = variant
    solver = jact.experimental.pointwise_solver(model, engine="pallas")
    functions["pallas"] = lambda age: solver.solve(age=age, **kwargs)
    if case is None:
        return functions
    solve = prototype.persistent(case, 30, 12, scenario, None, True)

    def handwritten(age):
        prob, pv = solve(age)
        return jact.ModelResult(
            prototype.STATES, prob, None if pv is None else {"pv": pv}
        )

    functions["prototype"] = handwritten
    return functions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1024, 8192])
    parser.add_argument("--profiles", nargs="+", default=["disability", "asymmetric"])
    parser.add_argument(
        "--scenarios", nargs="+", default=["probability", "combined", "terminal"]
    )
    parser.add_argument(
        "--variants", nargs="+", help="Subset of variants to compare with jax"
    )
    parser.add_argument(
        "--verify-auto",
        action="store_true",
        help="Also time eager auto and require it to select Pallas",
    )
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--transfers", action="store_true", help="Also time host I/O")
    options = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    for profile in options.profiles:
        for batch in options.batches:
            ages = jnp.linspace(35, 75, batch, dtype=jnp.float32)
            for scenario in options.scenarios:
                functions = variants(profile, scenario)
                if options.variants:
                    functions = {
                        name: functions[name] for name in ("jax", *options.variants)
                    }
                if options.verify_auto:
                    model, kwargs, _ = workload(profile, scenario)
                    auto = jact.experimental.pointwise_solver(model)
                    decision = auto.explain(age=ages, **kwargs)
                    assert decision.engine == "pallas", decision
                    functions["auto"] = lambda age: auto.solve(age=age, **kwargs)
                row = compare(
                    functions,
                    (ages,),
                    batch,
                    options.repeats,
                    1.0,
                    eager=("auto",),
                    transfers=options.transfers,
                )
                print(
                    json.dumps(dict(profile=profile, scenario=scenario, **row)),
                    flush=True,
                )


if __name__ == "__main__":
    main()

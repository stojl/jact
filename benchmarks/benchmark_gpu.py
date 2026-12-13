"""Compare the staged prototype and generated solvers on the same models."""

import argparse
import json

import benchmark_persistent as prototype
import jax.numpy as jnp
from compare_solvers import compare, environment

import jact
from jact._planning import prepare_solve
from jact.solver import scan_variant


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
    if scenario == "raw":
        del kwargs["cashflow_views"]
        return model, kwargs, None
    if scenario in ("events", "compressed"):
        cf = jact.cashflows

        def weight(t, **kw):
            return jnp.exp(-0.02 * t)

        kwargs.update(
            cashflows=space.cashflows(
                {
                    "benefit": cf.StateRate({"disabled": benefit}),
                    "death": cf.TransitionLump({edges[1]: benefit, edges[3]: benefit}),
                    "bonus": cf.ScheduledEvent(
                        when=lambda **kw: 80.0 - kw["age"],
                        payments={"active": benefit, "disabled": benefit},
                    ),
                    "wait": cf.DurationEvent(
                        at_durations={"disabled": 1.0},
                        payments={"disabled": benefit},
                    ),
                }
            ),
            cashflow_views=dict(
                raw=cf.Raw(weight=weight),
                benefits=cf.Group(["benefit", "bonus"], weight=weight),
                states=cf.ByState(weight=weight),
                kinds=cf.ByKind(weight=weight),
                total=cf.Total(weight=weight),
                pv=cf.Total(weight=weight, terminal=True),
            ),
        )
        if scenario == "compressed":
            kwargs.update(
                probability=jact.probability.Full(),
                intensity_duration_limit=1.5,
                payment_duration_limit=2.5,
                probability_duration_limit=2.0,
            )
        return model, kwargs, None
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
        if grow and scenario in ("events", "compressed"):
            continue

        def variant(age, pair=pair, grow=grow):
            plan, inputs, placement = prepare_solve(model, age=age, **kwargs)
            return scan_variant(plan, inputs, placement, pair=pair, grow=grow)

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


def approximation_error(profile, ages):
    """Separate the effect of all three limits from cross-engine error."""
    model, base, _ = workload(profile, "events")
    _, limited, _ = workload(profile, "compressed")
    limits = {k: v for k, v in limited.items() if k.endswith("_duration_limit")}
    exact = model.solve(age=ages, **base)
    approx = model.solve(age=ages, **base, **limits)
    return {
        "limits": limits,
        "max_abs_occupancy": float(
            jnp.max(jnp.abs(exact.probability - approx.probability))
        ),
        "max_abs_pv": float(
            jnp.max(jnp.abs(exact.cashflows["pv"] - approx.cashflows["pv"]))
        ),
    }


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
                if scenario in ("raw", "events", "compressed"):
                    model, kwargs, _ = workload(profile, scenario)
                    decision = jact.experimental.pointwise_solver(model).explain(
                        age=ages, **kwargs
                    )
                    assert decision.engine == "jax", decision
                row = compare(
                    functions,
                    (ages,),
                    batch,
                    options.repeats,
                    1.0,
                    eager=("auto",),
                    transfers=options.transfers,
                )
                if scenario == "compressed":
                    row["approximation"] = approximation_error(profile, ages)
                print(
                    json.dumps(dict(profile=profile, scenario=scenario, **row)),
                    flush=True,
                )


if __name__ == "__main__":
    main()

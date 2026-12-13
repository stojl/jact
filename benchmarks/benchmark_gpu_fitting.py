"""Private hybrid experiment. Differentiate a recomputed JAX reference solve."""

import argparse
import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import check, compare, environment

import jact
from jact import cashflows as cf


def project(params, features, *, native):
    def score(t, d, *, policy, **kwargs):
        return jnp.stack(jnp.broadcast_arrays(policy[:, :1] + t, d), -1)

    fitted = jact.wrappers.bind_intensity(
        lambda p, x: jax.nn.softplus(
            jnp.matmul(x, p["w"], precision="highest") + p["bias"]
        ),
        params["network"],
        score,
    )

    def rate(t, d, **kwargs):
        return params["rate"] * fitted(t, d, **kwargs)

    def income(t, d, **kwargs):
        return params["pay"] * (1 + kwargs["tenure"])

    def discount(t, **kwargs):
        return jnp.exp(-params["discount"] * t)

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): rate, ("b", "a"): rate},
        derived={"tenure": lambda t, d: (1 + params["field"] * t) * d},
    )
    declaration = model.state_space.cashflows(
        {
            "income": cf.StateRate({"b": income}),
            "bonus": cf.ScheduledEvent(
                when=lambda **kw: params["clock"], payments={"a": income}
            ),
        }
    )
    initial = jact.InitialDistribution(
        {"a": {"mass": params["mass"], "duration": params["duration"]}},
        normalise=False,
    )
    solve = (
        jact.experimental.pointwise_solver(model, engine="pallas").solve
        if native
        else model.solve
    )
    result = solve(
        initial,
        1,
        64,
        record_every=8,
        probability_duration_limit=0.375,
        cashflows=declaration,
        cashflow_views={"pv": cf.Total(terminal=True, weight=discount)},
        policy=features,
    )
    return result.probability[-1, :, 1], result.cashflows["pv"]


reference = partial(project, native=False)


@jax.custom_jvp
def hybrid(params, features):
    return project(params, features, native=True)


@hybrid.defjvp
def hybrid_jvp(primals, tangents):
    # Recompute the reference in reverse mode. Do not retain the native
    # cohorts for the pullback. This is intentionally a hybrid derivative.
    return hybrid(*primals), jax.jvp(jax.checkpoint(reference), primals, tangents)[1]


def loss(fn, params, features):
    prob, pv = fn(params, features)
    return jnp.mean((prob - 0.4) ** 2 + (pv - 1.0) ** 2)


def iteration(fn, params, features):
    def update(params, _):
        value, gradient = jax.value_and_grad(partial(loss, fn))(params, features)
        updated = jax.tree.map(lambda p, g: p - 0.05 * g, params, gradient)
        return updated, (value, gradient)

    return jax.lax.scan(update, params, None, length=3)


def directional(fn, params, features):
    return jax.jvp(
        partial(fn, features=features),
        (params,),
        (jax.tree.map(jnp.ones_like, params),),
    )


def verify(params, features):
    """Probe the private derivative rule before comparing fitting speed."""

    def diagnostics(fn, params, x):
        def objective(bias):
            network = dict(params["network"], bias=bias)
            return loss(fn, dict(params, network=network), x)

        b = params["network"]["bias"]
        value, pullback = jax.vjp(fn, params, x)
        vjp = pullback(jax.tree.map(jnp.ones_like, value))
        first = jax.grad(objective)
        gradients = jax.vmap(first)(b + jnp.array([-0.01, 0.0, 0.01]))
        return vjp, gradients, jax.grad(first)(b)

    # The event participates exactly on a step. Only the smooth network
    # bias is perturbed for the independent central difference.
    x = features[:7]
    probes = []
    saved = {}
    for fn, name in ((reference, "jax"), (hybrid, "hybrid")):
        diagnostics_jit = jax.jit(partial(diagnostics, fn))
        probes.append(diagnostics_jit(params, x))

        def residuals(p, data):
            return jax.tree.leaves(jax.vjp(fn, p, data)[1])

        # Logical leaf sizes before optimization. Aliases count separately.
        shapes = jax.eval_shape(residuals, params, features)
        saved[name] = sum(v.size * v.dtype.itemsize for v in shapes)
    errors = check(*probes)
    bias = params["network"]["bias"]

    def evaluate(b):
        return loss(reference, dict(params, network=dict(params["network"], bias=b)), x)

    step = 0.005
    central = (evaluate(bias + step) - evaluate(bias - step)) / (2 * step)
    analytic = probes[1][1][1]
    np.testing.assert_allclose(central, analytic, atol=3e-5, rtol=2e-3)

    # Compare one-sided JAX conventions at zero and around the discrete
    # event. A derivative through the integer index itself is zero.
    runs = [jax.jit(partial(directional, f)) for f in (reference, hybrid)]
    for mass, rate, clock in ((0.0, 1.0, 0.5), (1.0, 0.0, 0.499), (1.0, 1.0, 0.501)):
        p = dict(
            params,
            mass=jnp.float32(mass),
            rate=jnp.float32(rate),
            clock=jnp.float32(clock),
        )
        errors.extend(check(*(run(p, x) for run in runs)))
    return dict(
        max_probe_error=max(errors),
        finite_difference_error=float(abs(analytic - central)),
        logical_pullback_bytes=saved,
    )


def measure(batch, repeats):
    features = jnp.linspace(-0.2, 0.5, batch)[:, None]
    params = dict(
        network={"w": jnp.array([0.3, -0.1]), "bias": jnp.float32(-0.75)},
        rate=jnp.float32(1.0),
        clock=jnp.float32(0.5),
        mass=jnp.float32(0.9),
        duration=jnp.float32(0.125),
        discount=jnp.float32(0.04),
        field=jnp.float32(0.2),
        pay=jnp.float32(1.0),
    )
    checks = verify(params, features)
    for name, run in (("jvp", directional), ("fit", iteration)):
        functions = {
            "jax": partial(run, reference),
            "hybrid": partial(run, hybrid),
        }
        result = compare(functions, (params, features), batch, repeats, transfers=True)
        assert result["variants"]["hybrid"]["triton_calls"]
        yield dict(profile="fitted", scenario=name, checks=checks, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=257)
    parser.add_argument("--repeats", type=int, default=15)
    options = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    for result in measure(options.batch, options.repeats):
        print(json.dumps(result), flush=True)

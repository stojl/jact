"""Small scalar programs shared by compiler correctness and timing checks."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from tests.tree_ensemble import _leaves, predictor

FIT = json.loads(Path(__file__).with_name("data").joinpath("trees80.json").read_text())
TREES = predictor(FIT["trees"], False)
NAMES = (
    "glm",
    "gam",
    "spline",
    "interpolation",
    "network",
    "nested",
    "joint",
    "products",
    "trees80",
)


@jax.jit
def nonlinear(x, w):
    return jnp.tanh(jnp.dot(x, w[:3], precision="highest"))


def program(name):
    """Return a log-rate and its runtime parameters."""
    weights = jnp.linspace(-0.2, 0.3, 12, dtype=jnp.float32)
    if name == "trees80":
        return TREES, jnp.array(
            [v for tree in FIT["trees"] for v in _leaves(tree)], jnp.float32
        )

    def score(t, d, x, w):
        if name == "glm":
            return jnp.dot(x, w[:3], precision="highest") + 0.01 * t - 0.02 * d
        if name == "gam":
            return jnp.sin(x[0]) + jnp.cos(t + x[1]) + jnp.tanh(d * w[0])
        if name == "spline":
            # Cubic truncated power basis with fixed interior knots.
            return x[0] * w[0] + sum(
                w[i] * jnp.maximum(d / 32 - i / 5, 0.0) ** 3 for i in range(1, 5)
            )
        if name == "interpolation":
            return jnp.interp(x[1] + t, jnp.arange(12.0) * 3, w) + 0.01 * d
        if name == "network":
            hidden = jnp.tanh(jnp.dot(x, w.reshape(3, 4), precision="highest"))
            return jnp.dot(hidden, w[:4], precision="highest") + jnp.tanh(d - t)
        if name == "nested":
            z = nonlinear(x, w)
            return jnp.sin(z + t) * jnp.tanh(z - d)
        if name == "products":
            a, b = jnp.tanh(t - x[1]), jnp.tanh(d - x[0])
            common = 2.0 + jnp.tanh(t - d)
            total = common * (2.0 + a) + (2.0 + b) * common
            link = jnp.tanh(jnp.exp(a) * jnp.exp(b))
            return 0.02 * total + 0.1 * link + jnp.sin(w[0])
        if name == "joint":
            return jnp.sin((x[0] + t) * d + w[0])
        raise ValueError(name)

    return score, weights


def valuation(score, engine, option, x, weights, *, years=30):
    """Build the same recurrent solve for controls and experimental cuts."""
    import jact
    from jact._physical import policy_cut, solve_costs
    from jact._pointwise import Expressions
    from jact._sampling import Context
    from jact.experimental import Shared, pointwise, pointwise_solver

    details = {}
    prepare = None
    ir = None
    if option in ("split", "tile"):
        ir = Expressions.trace({"score": score}, x, weights, group=False)
        analysis = ir.analysis()
        steps = years * 12
        calls = [
            ("score", Context("grid", "mid"), steps),
            ("score", Context("point", "mid", state=0), 1),
        ]
        costs = solve_costs(analysis, len(x), steps, calls, engine=engine)
        cut = policy_cut(analysis, costs)
        if cut is not None:
            cost = next(c for c in costs if c.cut == cut)
            details.update(cost._asdict(), primitive=analysis[cut].primitive)
            details["cut"] = analysis[cut].index
            prepare, score = ir.split_policy("score", cut)
            if option == "tile":
                ir = Expressions.trace(
                    {"score": score}, prepare(x, weights), weights, group=False
                )
        elif option == "split":
            raise NotImplementedError("No reusable policy intermediate.")

    if option == "tile":
        if engine != "jax":
            raise NotImplementedError("The tiled evaluator requires JAX.")
        assert ir is not None
        local = max(
            (
                a
                for a in ir.analysis().candidates()
                if a.dependencies & {"time", "duration"}
            ),
            key=lambda a: a.operations,
            default=None,
        )
        details["local_cut"] = None if local is None else local.index
        evaluate = ir.at_step(
            "score", cut=None if local is None else local.var, block=256
        )

        def rate(t, d, **inputs):
            return 0.1 * jnp.exp(evaluate(t, d, inputs["features"], inputs["tables"]))
    else:
        rate = pointwise(
            lambda t, d, *, features, tables: (
                0.1 * jnp.exp(score(t, d, features, tables))
            )
        )

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): rate, ("b", "a"): pointwise(lambda t, d: 0.2)},
    )
    space = model.state_space
    flows = space.cashflows(
        {"benefit": jact.cashflows.StateRate({"b": pointwise(lambda t, d: 1.0)})}
    )
    solver = pointwise_solver(model, engine=engine, prepare=option in ("jax", "pallas"))
    if option in ("jax", "pallas"):
        setattr(solver, "_rule", "jax" if option == "jax" else None)

    def value(x, prior, weights):
        initial = space.initial_distribution({"a": {"mass": 1.0, "duration": prior}})
        return solver.solve(
            initial=initial,
            horizon=years,
            steps_per_unit=12,
            record_every=12,
            features=x if prepare is None else prepare(x, weights),
            tables=Shared(weights),
            cashflows=flows,
            cashflow_views={
                "pv": jact.cashflows.Total(
                    terminal=True, weight=pointwise(lambda t: jnp.exp(-0.03 * t))
                )
            },
        )

    return value, details

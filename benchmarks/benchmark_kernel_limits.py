"""M2: where the persistent Pallas kernel keeps winning, one axis at a time.

Each point compares forced Pallas with ordinary JAX on the same pointwise
model, with annual occupancy and a discounted terminal benefit. Axes vary
around a recurrent disability baseline (two duration-resolved states, an
absorbing death, 360 monthly steps):

* ``states``: 1, 2, 4, 8 or 16 duration-resolved states in a ring.
* ``steps``: 120, 360, 720 or 1,440 monthly steps.
* ``width``: a joint neural onset predictor with 4, 16, 32 or 64 hidden
  units reading attained age and duration.
* ``batch``: 256, 1,025, 4,097 (uneven), 8,192 or 32,768 policies, which
  overrides ``--batch``.
* ``components``: 0, 4, 16 or 32 cashflow components, each a terminal
  stream of its own; zero requests occupancy only.

* ``warps``: 1, 2, 4 or 8 warps per program on the baseline, and on eight
  states (``warps8``), sixteen states (``warps16``) and thirty-two
  components (``warps-components32``), through the private override in
  ``_physical``.
* ``trees``: the fitted tree recovery model with 8, 32, 80 or 160 trees,
  unprepared on both engines and with preparation on both. Use
  ``--reassociate`` to permit regrouping and folding repeated routes.
* ``trees-distinct``: synthetic trees with distinct routing predicates.
* ``combo``: interacting pairs: wide grids with many states, many states
  with many components, and a wide predictor with a wide grid.

``--dtype float64`` (with ``JAX_ENABLE_X64=1``) repeats a sweep in double
precision.

Every point records warm medians, compilation, scratch and the kernel's
estimated registers and spills. A rejected or failing kernel is recorded
with its reason, not dropped. Run serially on one GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import jact
from jact import _physical
from jact import cashflows as cf
from jact.experimental import Shared, pointwise, pointwise_solver
from jact.queries import Occupancy, Payments

if __package__:
    from .compare_solvers import compare, environment
else:
    from compare_solvers import compare, environment


def ring(states: int, components: int = 1):
    """``states`` duration-resolved states in a ring and an absorbing death.

    ``components`` payment components alternate between the ring states.
    """
    names = tuple(f"s{i}" for i in range(states)) + ("dead",)
    transitions = {}
    for i in range(states):
        source = names[i]
        if states > 1:
            transitions[(source, names[(i + 1) % states])] = pointwise(
                lambda t, d, *, age, i=i: (0.08 + 0.01 * i) * (1 + jnp.exp(-d))
            )
        transitions[(source, "dead")] = pointwise(
            lambda t, d, *, age, i=i: (
                0.004
                * jnp.exp(0.06 * (age + t - 50))
                * (1 + 0.5 * jnp.exp(-2 * d))
                * (1 + 0.1 * i)
            )
        )
    model = jact.Model(states=names, transitions=transitions)
    if components == 0:
        return model, None, "s0", {}
    if components == 1:
        benefit = pointwise(lambda t, d, *, age: 1.0 + 0.2 * jnp.exp(-d))
        declared = {"benefit": cf.StateRate({name: benefit for name in names[:-1]})}
    else:
        declared = {
            f"c{k}": cf.StateRate(
                {
                    names[k % states]: pointwise(
                        lambda t, d, *, age, k=k: (
                            (1.0 + 0.1 * k) * (1.0 + 0.2 * jnp.exp(-(1 + 0.05 * k) * d))
                        )
                    )
                }
            )
            for k in range(components)
        }
    return model, model.state_space.cashflows(declared), "s0", {}


def network(width: int):
    """The disability baseline with a joint neural onset predictor."""
    key = jax.random.PRNGKey(width)
    k1, k2 = jax.random.split(key)
    params = {
        "w1": 0.3 * jax.random.normal(k1, (2, width), jnp.float32),
        "b1": jnp.linspace(-0.5, 0.5, width, dtype=jnp.float32),
        "w2": 0.3 * jax.random.normal(k2, (width,), jnp.float32) / np.sqrt(width),
    }

    @pointwise
    def onset(t, d, *, age, net):
        x = jnp.stack(((age + t - 50.0) / 20.0, d))
        hidden = jnp.tanh(jnp.matmul(x, net["w1"], precision="highest") + net["b1"])
        return 0.02 * jax.nn.softplus(
            jnp.matmul(hidden, net["w2"], precision="highest") + 1.0
        )

    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): onset,
            ("disabled", "active"): pointwise(lambda t, d, *, age: 0.6 * jnp.exp(-d)),
            ("active", "dead"): pointwise(
                lambda t, d, *, age: 0.004 * jnp.exp(0.06 * (age + t - 50))
            ),
            ("disabled", "dead"): pointwise(
                lambda t, d, *, age: 0.02 + 0.1 * jnp.exp(-d)
            ),
        },
    )
    flows = model.state_space.cashflows(
        {
            "benefit": cf.StateRate(
                {"disabled": pointwise(lambda t, d, *, age: 1.0 + 0.2 * jnp.exp(-d))}
            )
        }
    )
    return model, flows, "active", {"net": Shared(params)}


def query(model, flows, initial, shared, steps, engine):
    solver = pointwise_solver(model, engine=engine)
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))

    payments = (
        {}
        if flows is None
        else {
            "pv": Payments(weight=discount, terminal=True, group_by="component")
            if len(flows.names) > 1
            else Payments(weight=discount, terminal=True)
        }
    )

    def run(age):
        result = solver.query(
            initial=initial,
            horizon=steps // 12,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            occupancy=Occupancy(),
            payments=payments,
            age=age,
            **shared,
        )
        return {"occupancy": result.occupancy, **result.payments}

    return run, solver


def distinct_routes(trees):
    """Keep the leaf counts, vary split values, missing directions and subtrees."""

    def vary(node, i):
        if not isinstance(node, list):
            return node
        column, threshold, missing, left, right = node
        if i % 3 == 0:
            left, right = right, left
        return [
            column,
            threshold + 0.003 * i,
            missing ^ bool(i % 2),
            vary(left, i),
            vary(right, i),
        ]

    result = [vary(tree, i) for i, tree in enumerate(trees)]
    assert len({(t[0], np.float32(t[1])) for t in result}) == len(result)
    return result


def tree_cases(count, n, dtype, *, distinct, reassociate):
    from tests.tree_ensemble import FIXTURE, ensemble, leaf_values, portfolio, valuation

    x, prior = portfolio(n, dtype)
    leaves = leaf_values(count, dtype)
    routes, _ = ensemble(count)
    if distinct:
        routes = distinct_routes(routes)
    ordinary = partial(
        valuation, count=count, grouped=False, trees=routes, group=reassociate
    )
    diagnostics = {"jax-prepared": [], "pallas-prepared": []}
    functions = {}
    for engine in ("jax", "pallas"):
        functions[engine] = partial(ordinary, engine=engine, prepared=False)
        name = f"{engine}-prepared"
        functions[name] = partial(
            ordinary, engine=engine, prepared=True, diagnostics=diagnostics[name]
        )

    base = len(FIXTURE["trees"])
    # Copies come from the same fixture in the same order, including all
    # missing branches. Never infer common routing from the leaf values.
    if reassociate and count > base and routes == FIXTURE["trees"] * (count // base):

        def folded(x, prior, leaves, *, engine):
            weights = leaves.reshape(count // base, -1).sum(axis=0)
            return valuation(
                x,
                prior,
                weights,
                count=base,
                grouped=False,
                engine=engine,
                prepared=False,
            )

        for engine in ("jax", "pallas"):
            functions[f"{engine}-folded"] = partial(folded, engine=engine)
    noise = jax.random.normal(jax.random.key(42), leaves.shape, leaves.dtype)
    return (
        functions,
        (x, prior, leaves),
        (x, prior, leaves + 0.003 * noise),
        diagnostics,
    )


def trees(count, n, repeats, dtype="float32", *, distinct=False, reassociate=False):
    functions, args, refit, diagnostics = tree_cases(
        count, n, dtype, distinct=distinct, reassociate=reassociate
    )
    failures = {}
    result = compare(
        functions, args, n, repeats, mass=1.0, failures=failures, updated_args=refit
    )
    for name, records in diagnostics.items():
        if name in result["variants"]:
            result["variants"][name]["prepared_bytes"] = sum(
                r["bytes"] for r in records
            )
    return dict(
        axis="trees-distinct" if distinct else "trees",
        value=count,
        batch=n,
        steps=360,
        kernel={},
        reassociate=reassociate,
        failures=failures,
        forward=result,
    )


def point(axis, value, n, repeats, dtype, *, reassociate=False):
    if axis in ("trees", "trees-distinct"):
        return trees(
            value,
            n,
            repeats,
            dtype,
            distinct=axis == "trees-distinct",
            reassociate=reassociate,
        )
    if axis.startswith("warps"):
        base = {
            "warps": ("states", 2),
            "warps8": ("states", 8),
            "warps16": ("states", 16),
            "warps-components32": ("components", 32),
        }[axis]
        _physical.WARPS = value
        jax.clear_caches()
        try:
            record = point(*base, n, repeats, dtype)
        finally:
            _physical.WARPS = None
            jax.clear_caches()
        return {**record, "axis": axis, "value": value}
    steps = 360
    if axis == "combo":
        kind, other = value.rsplit("-", 2)[0], value.rsplit("-", 2)[1:]
        size, extra = int(other[0]), int(other[1])
        if kind == "states-steps":
            model, flows, initial, shared = ring(size)
            steps = extra
        elif kind == "states-components":
            model, flows, initial, shared = ring(size, extra)
        else:
            model, flows, initial, shared = network(size)
            steps = extra
    elif axis == "states":
        model, flows, initial, shared = ring(value)
    elif axis == "steps":
        model, flows, initial, shared = ring(2)
        steps = value
    elif axis == "batch":
        model, flows, initial, shared = ring(2)
        n = value
    elif axis == "components":
        model, flows, initial, shared = ring(2, value)
    elif axis == "width":
        model, flows, initial, shared = network(value)
        if dtype == "float64":
            shared = {
                "net": Shared(
                    jax.tree.map(lambda x: x.astype(dtype), shared["net"].value)
                )
            }
    age = jnp.linspace(30.0, 60.0, n, dtype=dtype)
    record = dict(axis=axis, value=value, batch=n, steps=steps)
    reference, _ = query(model, flows, initial, shared, steps, "jax")
    pallas, solver = query(model, flows, initial, shared, steps, "pallas")
    try:
        decision = solver.explain(
            initial=initial,
            horizon=steps // 12,
            steps_per_unit=12,
            record_every=12,
            age=age,
            **({} if flows is None else {"cashflows": flows}),
            **shared,
        )
        record["kernel"] = dict(
            engine=decision.engine,
            reason=decision.reason,
            stage_widths=decision.stage_widths,
            scalar_operations=decision.scalar_operations,
            register_words_per_thread=decision.register_words_per_thread,
            spill_bytes_per_thread=decision.spill_bytes_per_thread,
            carry_bytes_per_policy=decision.carry_bytes_per_policy,
        )
    except Exception as exc:  # Rejections are evidence.
        record["kernel"] = dict(error=f"{type(exc).__name__}: {str(exc)[:300]}")
    record["failures"] = {}
    record["forward"] = compare(
        {"jax": reference, "pallas": pallas},
        (age,),
        n,
        repeats,
        atol=1e-4,
        failures=record["failures"],
    )
    if record["failures"]:
        record["failure"] = record["failures"][
            "pallas"
        ]  # Original single-axis reports.
    return record


AXES = {
    "states": (1, 2, 4, 8, 16),
    "steps": (120, 360, 720, 1440),
    "width": (4, 16, 32, 64),
    "batch": (256, 1025, 4097, 8192, 32768),
    "components": (0, 4, 16, 32),
    "warps": (1, 2, 4, 8),
    "warps8": (1, 2, 4, 8),
    "warps16": (1, 2, 4),
    "warps-components32": (1, 2, 4),
    "trees": (8, 32, 80, 160),
    "trees-distinct": (160,),
    "combo": (
        "states-steps-4-1440",
        "states-steps-8-720",
        "states-components-4-16",
        "width-steps-32-1440",
    ),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--axis", choices=tuple(AXES), action="append")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--reassociate", action="store_true")
    parser.add_argument("--tree-count", type=int, choices=AXES["trees"])
    args = parser.parse_args()
    if args.dtype == "float64" and not jax.config.x64_enabled:
        parser.error("float64 requires JAX_ENABLE_X64=1")
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    for name in (
        "tests/tree_ensemble.py",
        "tests/tree_workload.py",
        "tests/data/trees.json",
    ):
        path = Path(__file__).resolve().parents[1] / name
        info["source_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["argv"] = sys.argv[1:]
    print(json.dumps(info), flush=True)
    for axis in args.axis or tuple(AXES):
        values = AXES[axis]
        if args.tree_count and axis.startswith("trees"):
            values = (args.tree_count,)
        for value in values:
            record = point(
                axis,
                value,
                args.batch,
                args.repeats,
                args.dtype,
                reassociate=args.reassociate,
            )
            print(json.dumps({**record, "dtype": args.dtype}), flush=True)

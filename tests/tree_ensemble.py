"""Tree ensembles with runtime leaf values and optional grouping by dependency.

Each tree reads attained policy age (policy and time), duration or a static
policy feature. Leaf values are an operand, so refitting leaves at fixed
topology reuses the compiled program. Larger ensembles repeat the fixture
topology with scaled leaves. ``grouped`` sums trees that read the same
feature columns before linking, so preparation sees one expression per
dependency class instead of one per tree.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jact
from benchmarks.benchmark_disability import FULL, schedule
from jact._pointwise import Domain, compile_rates
from jact._queries import Occupancy, prepare_queries
from jact.experimental import Shared, pointwise, pointwise_solver
from tests.tree_workload import FIXTURE


def _columns(tree: Any, found: set[int]) -> set[int]:
    if isinstance(tree, list):
        found.add(tree[0])
        _columns(tree[3], found)
        _columns(tree[4], found)
    return found


def _leaves(tree: Any) -> list[float]:
    if not isinstance(tree, list):
        return [float(tree)]
    return _leaves(tree[3]) + _leaves(tree[4])


def ensemble(count: int) -> tuple[list[Any], np.ndarray]:
    """Repeat the fixture topology, scaling leaves so the sum stays comparable."""
    base = FIXTURE["trees"]
    trees = [base[i % len(base)] for i in range(count)]
    copies = count / len(base)
    leaves = np.concatenate([np.asarray(_leaves(t)) for t in trees]) / max(copies, 1.0)
    return trees, leaves


def predictor(trees: list[Any], grouped: bool):
    offsets = np.cumsum([0] + [len(_leaves(t)) for t in trees])
    order = list(range(len(trees)))
    if grouped:
        order.sort(key=lambda i: sorted(_columns(trees[i], set())))

    def predict(t, d, row, leaves):
        features = (row[..., 0], d, row[..., 1] + t)

        def evaluate(tree, start):
            if not isinstance(tree, list):
                return leaves[start], start + 1
            column, threshold, missing_left, left, right = tree
            value = features[column]
            take_left = jnp.where(jnp.isnan(value), missing_left, value < threshold)
            a, middle = evaluate(left, start)
            b, end = evaluate(right, middle)
            return jnp.where(take_left, a, b), end

        if not grouped:
            return sum(evaluate(trees[i], offsets[i])[0] for i in order)
        classes: dict[tuple[int, ...], Any] = {}
        for i in order:
            key = tuple(sorted(_columns(trees[i], set())))
            value = evaluate(trees[i], offsets[i])[0]
            classes[key] = value if key not in classes else classes[key] + value
        return sum(classes.values())

    return predict


def valuation(
    x,
    prior,
    leaves,
    *,
    count,
    grouped,
    engine,
    prepared,
    diagnostics=None,
    placement=None,
    group=True,
    trees=None,
):
    """Occupancy for ``count`` trees.

    ``grouped`` reassociates the sum in user code. ``group`` lets the
    compiler do it, and ``placement`` selects the engine's placement rule
    (``None`` prepares as for Pallas).
    """
    if trees is None:
        trees, _ = ensemble(count)
    elif len(trees) != count:
        raise ValueError("Unexpected tree count")
    predict = predictor(trees, grouped)
    times, sampling = schedule(x.dtype, FULL)

    def recovery(t, d, row, tables):
        return 0.5 * jnp.exp(predict(t, d, row, tables))

    if prepared:
        rate = compile_rates(
            {"recovery": recovery},
            {"recovery": Domain(sampling.intensity, 1, prior)},
            x,
            leaves,
            times,
            12,
            diagnostics=diagnostics,
            engine=placement,
            group=group,
        )["recovery"]
        extra: dict[str, Any] = {}
    else:
        rate = pointwise(
            lambda t, d, *, features, leaves: recovery(t, d, features, leaves)
        )
        extra = {"leaves": Shared(leaves)}
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): pointwise(lambda t, d: 0.25),
            ("disabled", "active"): rate,
            ("disabled", "dead"): pointwise(lambda t, d: 0.03),
        },
    )
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 0.4, "duration": 0.0},
            "disabled": {"mass": 0.6, "duration": prior},
        }
    )
    plan = prepare_queries(
        model,
        initial=initial,
        steps_per_unit=12,
        horizon=30,
        occupancy=Occupancy(),
        record_every=12,
        features=x,
        **extra,
    )
    return pointwise_solver(model, engine=engine)._execute(*plan)


def portfolio(n: int, dtype=jnp.float32):
    features = jnp.stack(
        [
            jnp.linspace(0.0, 3.0, n, dtype=dtype),
            jnp.linspace(0.0, 1.0, n, dtype=dtype),
        ],
        axis=1,
    )
    return features, jnp.linspace(0.0, 2.0, n, dtype=dtype)


def leaf_values(count: int, dtype=jnp.float32) -> jax.Array:
    return jnp.asarray(ensemble(count)[1], dtype)

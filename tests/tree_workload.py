"""XGBoost numerical trees with policy, duration and joint dependencies."""

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

import jact
from benchmarks.benchmark_disability import FULL, ordinary, public, schedule
from jact._pointwise import Domain, compile_rates
from jact._queries import (
    Exposure,
    Occupancy,
    Payments,
    TransitionCount,
    prepare_queries,
)
from jact.experimental import Shared, pointwise_solver

FIXTURE = json.loads((Path(__file__).parent / "data/trees.json").read_text())


def predict(t, d, row, count=8):
    features = (row[..., 0], d, row[..., 1] + t)

    def evaluate(tree) -> float | jax.Array:
        if not isinstance(tree, list):
            return float(tree)
        column, threshold, missing_left, left, right = tree
        value = features[column]
        take_left = jnp.where(jnp.isnan(value), missing_left, value < threshold)
        return jnp.asarray(jnp.where(take_left, evaluate(left), evaluate(right)))

    return sum(evaluate(tree) for tree in FIXTURE["trees"][:count])


def valuation(
    x,
    prior,
    scale,
    *,
    count,
    combined,
    engine,
    prepared,
    diagnostics=None,
    form="array",
    placement=None,
):
    times, sampling = schedule(x.dtype, FULL)

    def recovery(t, d, row, scale):
        return scale * jnp.exp(predict(t, d, row, count))

    def income(t, d, row, scale):
        return 100 * jnp.exp(0.2 * predict(t, d, row, count))

    callbacks = {"recovery": recovery}
    if combined:
        callbacks["income"] = income
    if form == "pointwise":
        callbacks = {name: public(fn) for name, fn in callbacks.items()}
    rates: dict[str, Any]
    if prepared:
        domains = {
            "recovery": Domain(sampling.intensity, 1, prior),
            "income": Domain(sampling.payment, 1, prior, True),
        }
        rates = compile_rates(
            callbacks,
            domains,
            x,
            scale,
            times,
            12,
            diagnostics=diagnostics,
            engine=placement,
        )
    elif form == "pointwise":
        rates = callbacks
    else:
        rates = {name: ordinary(fn, scale) for name, fn in callbacks.items()}
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): lambda t, d, **kw: 0.25,
            ("disabled", "active"): rates["recovery"],
            ("disabled", "dead"): lambda t, d, **kw: 0.03,
        },
    )
    space = model.state_space
    initial = space.initial_distribution(
        {
            "active": {"mass": 0.4, "duration": 0.0},
            "disabled": {"mass": 0.6, "duration": prior},
        }
    )
    declaration = (
        space.cashflows(
            {"income": jact.cashflows.StateRate({"disabled": rates["income"]})}
        )
        if combined
        else None
    )
    shared: dict[str, Any] = (
        {"tables": Shared(scale)} if form == "pointwise" and not prepared else {}
    )
    plan = prepare_queries(
        model,
        initial=initial,
        steps_per_unit=12,
        horizon=30,
        occupancy=Occupancy(),
        record_every=12,
        features=x,
        **shared,
        cashflows=declaration,
        payments={"total": Payments(terminal=True)} if combined else None,
        measures={
            "time": Exposure("disabled"),
            "count": TransitionCount(("disabled", "active")),
        }
        if combined
        else None,
    )
    return pointwise_solver(model, engine=engine if prepared else "jax")._execute(*plan)

"""Emit legacy leaf descriptions for comparison across installed wheels.

Run with JAX_PLATFORMS=cpu under each wheel, redirect stdout and compare
the two files with cmp. The output order is deterministic.
"""

import itertools
import json

import jact
from jact import cashflows as cf
from jact import probability as p
from jact._planning import prepare_solve

model = jact.Model(
    states=["dead", "a", "b", "unused"],
    transitions={("a", "b"): lambda t, d: 1.0, ("b", "dead"): lambda t, d: 0.1},
)
decl = model.state_space.cashflows(
    {
        "benefit": cf.StateRate({"b": lambda t, d: 1.0}),
        "zero": cf.StateRate({"unused": lambda t, d: 2.0}),
    }
)
views = {
    f"{i}-{end}": c(*args, terminal=end, weight=-0.5)
    for i, (c, args) in enumerate(
        [
            (cf.Raw, ()),
            (cf.Raw, ("benefit",)),
            (cf.Group, (["benefit", "zero"],)),
            (cf.ByState, ()),
            (cf.ByKind, ()),
            (cf.Total, ()),
        ]
    )
    for end in [True, False]
}
for output, limit, initial, rec, opts in itertools.product(
    [
        p.StateProbability(),
        p.DensityProbability(),
        p.Density(),
        p.PointMass(),
        p.Full(),
        p.Tail(),
        p.MarginalComponents(),
        None,
        lambda s: s[0].density,
    ],
    [None, 0.0, 0.25, 2.0],
    [
        "a",
        model.state_space.initial_distribution(
            {"a": {"mass": 1.0, "duration": 0.1}, "b": {"mass": 0.0, "duration": 1.0}}
        ),
    ],
    [1, 3, 12],
    [
        {},
        dict(cashflows=decl),
        dict(cashflows=decl, cashflow_views={}),
        dict(cashflows=decl, cashflow_views=views),
    ],
):
    plan, _, _ = prepare_solve(
        model,
        initial,
        1,
        12,
        probability=output,
        record_every=rec,
        probability_duration_limit=limit,
        **opts,
    )
    print(
        json.dumps(
            [
                plan.probability_leaves(),
                plan.cashflow_leaves(),
                plan.has_cashflows,
                plan.records,
            ]
        )
    )

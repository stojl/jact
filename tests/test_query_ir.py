"""Canonical query IR: legacy lowering, one binder and sampling contexts.

These tests bind plans without solving, so they belong in the fast loop.
"""

from __future__ import annotations

from typing import Any

import pytest

import jact
from jact import cashflows as cf
from jact import probability as p
from jact._cashflow_ir import (
    ComponentSource,
    ComponentSumSource,
    KindSource,
    StateSource,
    TotalSource,
)
from jact._planning import (
    OccupancySet,
    PointSource,
    _attachments,
    bind_outputs,
    prepare_solve,
)
from jact._queries import Exposure, Occupancy, Payments, TransitionCount
from jact._queries import prepare_queries as prepare_private
from jact._query_ir import (
    Interval,
    LogicalQuery,
    OccupancyMeasure,
    PaymentMeasure,
    Request,
    Snapshot,
    Terminal,
    from_legacy,
)
from jact._sampling import Context


def const(value: float):
    def fn(t, d, **kw):
        return value

    return fn


def half(**kw):
    return 0.5


MODEL = jact.Model(
    states=("a", "b", "dead"),
    transitions={
        ("a", "b"): const(0.2),
        ("b", "a"): const(0.3),
        ("a", "dead"): const(0.01),
        ("b", "dead"): const(0.02),
    },
)
FLOWS = MODEL.state_space.cashflows(
    {
        "rate": cf.StateRate({"a": const(1.0), "b": const(2.0)}),
        "lump": cf.TransitionLump({("a", "b"): const(5.0)}),
        "event": cf.ScheduledEvent(half, {"b": const(3.0)}),
        "target": cf.DurationEvent({"b": 0.25}, {"b": const(7.0)}),
    }
)
SOLVE: dict[str, Any] = dict(horizon=1, steps_per_unit=4)
GRID = (1, 4)  # horizon, steps per unit


def _initial(duration=0.0):
    return MODEL.state_space.initial_distribution(
        {"a": dict(mass=0.5, duration=duration), "b": dict(mass=0.5, duration=0.5)}
    )


def test_legacy_outputs_lower_to_canonical_requests():
    views = cf.validate_cashflow_views(
        FLOWS,
        {
            "raw": cf.Raw(),
            "one": cf.Raw("rate", terminal=True),
            "group": cf.Group(["rate", "lump"], weight=0.5),
            "total": cf.Total(),
            "state": cf.ByState(),
            "kind": cf.ByKind(),
        },
    )
    query = from_legacy(p.StateProbability(), views)
    assert query.single and query.probability is None and query.cashflows
    assert query.occupancy == (Request("", OccupancyMeasure(), Snapshot()),)
    assert [(r.name, r.measure, r.evaluation) for r in query.flows] == [
        ("raw", PaymentMeasure(None, "component"), Interval()),
        ("one", PaymentMeasure(("rate",)), Terminal()),
        ("group", PaymentMeasure(("rate", "lump"), weight=0.5), Interval()),
        ("total", PaymentMeasure(), Interval()),
        ("state", PaymentMeasure(None, "state"), Interval()),
        ("kind", PaymentMeasure(None, "kind"), Interval()),
    ]
    # Diagnostic reducers are layouts of numerical state parts.
    full = from_legacy(p.Full(), None)
    assert not full.single and full.probability is None and not full.cashflows
    assert [(r.name, r.measure.part) for r in full.occupancy] == [  # type: ignore[union-attr]
        ("density", "cells"),
        ("point_mass", "point"),
        ("tail", "tail"),
    ]
    # Custom reducers pass through to the JAX reference.
    custom = from_legacy(lambda state: state[0].density, ())
    assert custom.occupancy == () and callable(custom.probability)
    assert custom.cashflows
    with pytest.raises(ValueError, match="snapshots"):
        Request("x", PaymentMeasure(), Snapshot())


@pytest.mark.parametrize(
    "view,query,sources",
    [
        (cf.Total(), Payments(), (TotalSource(),)),
        (cf.ByState(), Payments(group_by="state"), tuple(map(StateSource, range(3)))),
        (cf.ByKind(), Payments(group_by="kind"), tuple(map(KindSource, range(4)))),
        (
            cf.Raw(),
            Payments(group_by="component"),
            tuple(map(ComponentSource, range(4))),
        ),
        (cf.Raw("lump"), Payments(components=("lump",)), (ComponentSource(0),)),
    ],
)
def test_views_and_payment_queries_bind_identically(view, query, sources):
    legacy, _, _ = prepare_solve(
        MODEL, "a", *GRID, cashflows=FLOWS, cashflow_views={"x": view}
    )
    plan, _, _ = prepare_private(
        MODEL, initial="a", payments={"x": query}, cashflows=FLOWS, **SOLVE
    )
    assert legacy.views == plan.views and legacy.views[0].sources == sources
    assert legacy.components == plan.components
    # A selection keeps only its components.
    assert len(plan.components) == (1 if query.components else 4)


def test_measures_never_enter_payment_sums():
    plan, _, _ = prepare_private(
        MODEL,
        initial="a",
        payments={"pv": Payments(terminal=True), "kinds": Payments(group_by="kind")},
        measures={
            "claims": TransitionCount(("a", "b")),
            "again": TransitionCount(("a", "b"), terminal=True),
            "time": Exposure("b"),
        },
        cashflows=FLOWS,
        **SOLVE,
    )
    views = {view.name: view for view in plan.views}
    # Aggregate sources would sum the unit measures too, so sums are explicit.
    assert views["pv"].sources == (ComponentSumSource((0, 1, 2, 3)),)
    assert views["kinds"].sources == tuple(ComponentSumSource((k,)) for k in range(4))
    # One unit component per distinct edge or state, after the payments.
    assert views["claims"].sources == views["again"].sources == (ComponentSource(4),)
    assert views["time"].sources == (ComponentSource(5),)
    assert len(plan.components) == 6


def test_selection_grouped_by_state_splits_by_source_state():
    plan, _, _ = prepare_private(
        MODEL,
        initial="a",
        payments={
            "split": Payments(components=("rate", "lump"), group_by="state"),
            "whole": Payments(components=("rate",)),
        },
        cashflows=FLOWS,
        **SOLVE,
    )
    split, whole = plan.views
    # rate at a, rate at b, lump from a; dead has no attachment.
    assert split.leaf_names == ("a", "b", "dead")
    assert split.sources == (
        ComponentSumSource((0, 2)),
        ComponentSumSource((1,)),
        ComponentSumSource(()),
    )
    assert whole.sources == (ComponentSumSource((0, 1)),)
    tasks = [a.task_id for spec in plan.components for a in _attachments(spec)]
    assert len(tasks) == len(set(tasks)) == 3


def test_occupancy_requests_choose_reductions():
    single, _, _ = prepare_private(MODEL, initial="a", occupancy=Occupancy(), **SOLVE)
    legacy, _, _ = prepare_solve(MODEL, "a", *GRID)
    assert single.output is legacy.output is p.StateProbability
    assert single.probability is legacy.probability
    named, _, _ = prepare_private(
        MODEL,
        initial="a",
        occupancy={"all": Occupancy(every=2), "long": Occupancy(1, every=4)},
        **SOLVE,
    )
    assert named.record_every == 2
    assert isinstance(named.probability, OccupancySet)
    assert [(r.path, r.minimum, r.stride) for r in named.probability.requests] == [
        (("all",), 0, 1),
        (("long",), 1, 2),
    ]


def test_contexts_follow_clocks_points_arrivals_and_targets():
    weight = jact.experimental.pointwise(lambda t: 0.9)
    plan, _, _ = prepare_solve(
        MODEL,
        _initial(),
        *GRID,
        probability=None,
        cashflows=FLOWS,
        cashflow_views={"pv": cf.Total(weight=weight), "rate": cf.Raw("rate")},
    )
    contexts = plan.contexts()
    mid, left = Context("grid", "mid"), Context("grid", "left")
    # a and b have exits and exact points; dead has neither.
    assert contexts.intensities == (
        frozenset({mid, Context("point", "mid", None, 0)}),
        frozenset({mid, Context("point", "mid", None, 1)}),
        frozenset(),
    )
    rate_a, rate_b, lump, event, target = sorted(contexts.tasks)
    # Both a and b receive transfers within a step.
    assert contexts.tasks[rate_a] == {
        mid,
        Context("point", "mid", None, 0),
        Context("arrival", "mid", state=0),
    }
    assert contexts.tasks[lump] == {
        mid,
        Context("point", "mid", None, 0),
        Context("chained", "mid", None, 0),
    }
    assert contexts.tasks[event] == {left, Context("point", "left", None, 1)}
    assert contexts.tasks[target] == {Context("target", "left", None, 1, target)}
    assert contexts.outputs["rate"] == contexts.tasks[rate_a] | contexts.tasks[rate_b]
    assert contexts.outputs["pv"] == {
        c for found in contexts.tasks.values() for c in found
    } | {Context("time", "mid"), Context("time", "left")}


def test_limited_payments_sample_arrivals_on_the_grid():
    plan, _, _ = prepare_solve(
        MODEL,
        "a",
        *GRID,
        probability=None,
        cashflows=FLOWS,
        cashflow_views={"x": cf.Raw("rate")},
        intensity_duration_limit=0.5,
        payment_duration_limit=0.25,
    )
    contexts = plan.contexts()
    # The initial point at a is sampled under the intensity limit.
    assert contexts.intensities[0] == {
        Context("grid", "mid", 0.5),
        Context("point", "mid", 0.5, 0),
    }
    (rate_a, rate_b) = sorted(contexts.tasks)
    # With a payment limit an arrival reads the clamped grid sample.
    assert contexts.tasks[rate_b] == {Context("grid", "mid", 0.25)}


@pytest.mark.parametrize(
    "output,limit,paths",
    [
        (p.DensityProbability(), None, [("continuous_mass", ())]),
        (p.Density(), None, [("density", ())]),
        (p.PointMass(), None, [("point", ("a",)), ("point", ("b",))]),
        (p.Tail(), None, [("tail_mass", ("mass",)), ("tail_duration", ("duration",))]),
        (
            p.MarginalComponents(),
            None,
            [
                ("continuous_mass", ("density",)),
                ("point", ("point_mass", "a")),
                ("point", ("point_mass", "b")),
            ],
        ),
        # Without compression Full reports no tail.
        (
            p.Full(),
            None,
            [
                ("density", ("density",)),
                ("point", ("point_mass", "a")),
                ("point", ("point_mass", "b")),
            ],
        ),
        (
            p.Full(),
            0.5,
            [
                ("density", ("density",)),
                ("point", ("point_mass", "a")),
                ("point", ("point_mass", "b")),
                ("tail_mass", ("tail", "mass")),
                ("tail_duration", ("tail", "duration")),
            ],
        ),
    ],
)
def test_diagnostic_layouts_bind_their_parts(output, limit, paths):
    plan, _, _ = prepare_solve(
        MODEL,
        _initial(),
        *GRID,
        probability=output,
        probability_duration_limit=limit,
    )
    assert plan.output is type(output)
    requirements = plan.probability_requirements()
    assert requirements is not None
    assert [
        ("point" if isinstance(r.source, PointSource) else r.source, r.leaf.path)
        for r in requirements
    ] == paths


def test_occupancy_part_layouts():
    from jact._planning import PartLayout
    from jact._query_ir import Part

    plan, _, _ = prepare_solve(MODEL, "a", *GRID)
    query = LogicalQuery((Request("x", OccupancyMeasure(part="cells"), Snapshot()),))
    bound = bind_outputs(plan, query, None, MODEL.state_space, ("a",), 4)
    # Named parts outside the built-in layouts get one reducer each.
    assert isinstance(bound.probability, PartLayout)
    assert bound.parts == ((("x",), "cells"),)
    invalid: tuple[tuple[Part, ...], ...] = (
        ("state", "point"),
        ("cells", "continuous"),
        ("tail", "tail"),
    )
    for parts in invalid:
        query = LogicalQuery(
            tuple(
                Request(f"x{i}", OccupancyMeasure(part=part), Snapshot())
                for i, part in enumerate(parts)
            )
        )
        with pytest.raises(ValueError, match="must be distinct"):
            bind_outputs(plan, query, None, MODEL.state_space, ("a",), 4)
    query = LogicalQuery(
        (Request("", OccupancyMeasure(1, part="cells"), Snapshot()),), single=True
    )
    with pytest.raises(ValueError, match="minimum duration"):
        bind_outputs(plan, query, None, MODEL.state_space, ("a",), 4)

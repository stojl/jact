# pyright: strict
"""Canonical logical query IR.

Every output request is a named measure with one evaluation. Public and
private queries build it directly; legacy probability reducers and cashflow
views lower through ``from_legacy``. ``_planning.bind_outputs`` is the only
binder from this IR to a ``SolverPlan``, and ``SolverPlan.contexts`` records
the sampling contexts in which the bound plan evaluates each request.

Measures say what is computed, evaluations when it is observed:

* ``OccupancyMeasure`` is a stock: probability mass by reachable state,
  including exact initial points and compressed tail mass. It is observed
  by ``Snapshot``.
* ``PaymentMeasure``, ``ExposureMeasure`` and ``CountMeasure`` are flows,
  accumulated by ``Interval`` or ``Terminal``. Payments are monetary;
  exposure and counts never enter a payment sum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

from .cashflows import ByKind, ByState, CashflowView, Group, Raw, Scalar, Total
from .probability import (
    CallbackFn,
    Density,
    DensityProbability,
    Full,
    MarginalComponents,
    PointMass,
    ProbabilityOutput,
    StateProbability,
    Tail,
)
from .typing import Payment, Weight

Dimension: TypeAlias = Literal["component", "kind", "state", "target"]
Grouping: TypeAlias = Dimension | tuple[Dimension, ...] | None
KINDS = ("state_rate", "transition_lump", "scheduled_event", "duration_event")


Part: TypeAlias = Literal["state", "continuous", "cells", "point", "tail"]


@dataclass(frozen=True)
class OccupancyMeasure:
    """Mass by reachable state that has stayed at least ``minimum_steps``.

    ``part`` selects a component of the numerical state: all of it
    (``state``), the duration density with tail mass (``continuous``), the
    retained regular cells (``cells``), exact initial points by state
    (``point``) or the compressed tail's mass and duration (``tail``). Only
    ``state`` takes a minimum duration.
    """

    minimum_steps: int = 0
    part: Part = "state"
    duration_weighted: bool = False


@dataclass(frozen=True)
class PaymentMeasure:
    """Declared payments: all or selected components, optionally grouped.

    ``components=None`` selects every component in declaration order. The
    weight multiplies each contribution at its own clock.
    """

    components: tuple[str, ...] | None = None
    group_by: Grouping = None
    weight: Weight | Scalar | None = None
    states: tuple[str, ...] | None = None
    kinds: tuple[str, ...] | None = None
    targets: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ExposureMeasure:
    """Expected time in one state: a unit state rate.

    ``weight`` replaces the unit rate by a payment-shaped callable.
    """

    state: str
    duration_weighted: bool = False
    weight: Payment | None = None


@dataclass(frozen=True)
class CountMeasure:
    """Expected transitions along one edge: a unit transition lump.

    ``weight`` replaces the unit lump by a payment-shaped callable.
    """

    edge: tuple[str, str]
    duration_weighted: bool = False
    weight: Payment | None = None


FlowMeasure: TypeAlias = PaymentMeasure | ExposureMeasure | CountMeasure
Measure: TypeAlias = OccupancyMeasure | FlowMeasure


@dataclass(frozen=True)
class Snapshot:
    """Stock at time zero and every ``every`` steps (None: ``record_every``)."""

    every: int | None = None


@dataclass(frozen=True)
class Interval:
    """Flow summed over intervals of ``every`` steps (None: ``record_every``)."""

    every: int | None = None
    cumulative: bool = False


@dataclass(frozen=True)
class Terminal:
    """Flow summed over the horizon."""


Evaluation: TypeAlias = Snapshot | Interval | Terminal


@dataclass(frozen=True)
class Request:
    """One named output. Occupancy requests may use the empty name."""

    name: str
    measure: Measure
    evaluation: Evaluation

    def __post_init__(self) -> None:
        stock = isinstance(self.measure, OccupancyMeasure)
        if stock != isinstance(self.evaluation, Snapshot):
            raise ValueError(
                "Occupancy is observed by snapshots; flows by intervals or totals."
            )


@dataclass(frozen=True)
class LogicalQuery:
    """Requests for one fused solve.

    ``single`` returns one unnamed occupancy value instead of a mapping.
    ``probability`` carries a custom reducer, which has no canonical form and
    runs on the JAX reference only; it excludes occupancy.
    ``cashflows`` keeps a cashflow result, possibly empty, without flows.
    """

    occupancy: tuple[Request, ...] = ()
    flows: tuple[Request, ...] = ()
    single: bool = False
    probability: ProbabilityOutput | CallbackFn | None = None
    cashflows: bool = False
    checkpoint_every: int | None = None

    def __post_init__(self) -> None:
        if self.occupancy and self.probability is not None:
            raise ValueError("Occupancy requests replace the probability reducer.")
        names = [r.name for r in self.flows]
        if len(set(names)) != len(names):
            raise ValueError("Payment and measure output names must be distinct.")

    @property
    def measures(self) -> tuple[Request, ...]:
        return tuple(r for r in self.flows if not isinstance(r.measure, PaymentMeasure))


# Each built-in reducer as named occupancy parts; "" is the unnamed result.
LEGACY_PARTS: dict[type[object], tuple[tuple[str, Part], ...]] = {
    StateProbability: (("", "state"),),
    DensityProbability: (("", "continuous"),),
    Density: (("", "cells"),),
    PointMass: (("", "point"),),
    Tail: (("", "tail"),),
    MarginalComponents: (("density", "continuous"), ("point_mass", "point")),
    Full: (("density", "cells"), ("point_mass", "point"), ("tail", "tail")),
}


def legacy_view(view: CashflowView) -> PaymentMeasure:
    """The payment measure of a validated legacy cashflow view."""
    # validate_cashflow_views normalizes weights to callables or Python scalars.
    weight = cast(Weight | Scalar | None, view.weight)
    if isinstance(view, Raw):
        if view.name is None:
            return PaymentMeasure(None, "component", weight)
        return PaymentMeasure((view.name,), None, weight)
    if isinstance(view, Group):
        return PaymentMeasure(tuple(view.members), None, weight)
    if isinstance(view, ByState):
        return PaymentMeasure(None, "state", weight)
    if isinstance(view, ByKind):
        return PaymentMeasure(None, "kind", weight)
    assert isinstance(view, Total)
    return PaymentMeasure(None, None, weight)


def from_legacy(
    probability: ProbabilityOutput | CallbackFn | None,
    views: tuple[tuple[str, CashflowView], ...] | None,
) -> LogicalQuery:
    """Lower ``probability`` and validated ``cashflow_views`` (None: no cashflows).

    Every built-in reducer and view has a canonical form; custom reducers
    pass through.
    """
    parts = LEGACY_PARTS.get(type(probability))
    occupancy: tuple[Request, ...] = ()
    if parts is not None:
        occupancy = tuple(
            Request(name, OccupancyMeasure(part=part), Snapshot())
            for name, part in parts
        )
        probability = None
    flows = tuple(
        Request(name, legacy_view(view), Terminal() if view.terminal else Interval())
        for name, view in views or ()
    )
    single = len(occupancy) == 1 and not occupancy[0].name
    return LogicalQuery(
        occupancy, flows, single, probability, cashflows=views is not None
    )

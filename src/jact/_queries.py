"""Private query frontend over the canonical query IR.

Each request names a measure and how it is observed; ``prepare_queries``
lowers them to one ``LogicalQuery`` and binds it in a single fused solver
plan. Occupancy is a snapshot vector in reachable order. Payments select a
set of components before grouping. Interval and terminal reductions both
weight contributions at their own clocks. No query changes the transition
graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

from . import cashflows as cf
from ._planning import prepare_solve
from ._query_ir import (
    CountMeasure,
    ExposureMeasure,
    Grouping,
    Interval,
    LogicalQuery,
    OccupancyMeasure,
    Part,
    PaymentMeasure,
    Request,
    Snapshot,
    Terminal,
)
from .model import Model
from .typing import ArrayLike, Payment, Weight


@dataclass(frozen=True)
class Occupancy:
    """Group by reachable state, including initial points and compressed mass.

    ``every`` overrides ``record_every`` for this snapshot schedule.
    """

    minimum_steps: int = 0
    every: int | None = None
    duration_weighted: bool = False
    part: Part = "state"

    def request(self, name: str) -> Request:
        if self.part not in get_args(Part):
            raise ValueError(f"Occupancy part must be one of {get_args(Part)}.")
        return Request(
            name,
            OccupancyMeasure(self.minimum_steps, self.part, self.duration_weighted),
            Snapshot(self.every),
        )


def _measure_weight(weight: object) -> tuple[bool, Payment | None]:
    """Split a measure weight into the duration flag and a payment callable."""
    if weight is None or weight == "duration":
        return weight == "duration", None
    if isinstance(weight, str) or not callable(weight):
        raise ValueError(
            "Measure weight must be 'duration', a payment callable or None."
        )
    return False, cast(Payment, weight)


def _flow(terminal: bool, every: int | None, cumulative: bool) -> Interval | Terminal:
    if type(cumulative) is not bool:
        raise TypeError("cumulative must be a boolean.")
    if cumulative and terminal:
        raise ValueError("cumulative and terminal are mutually exclusive.")
    if terminal and every is not None:
        raise ValueError("every requires an interval and must divide the step count.")
    return Terminal() if terminal else Interval(every, cumulative)


@dataclass(frozen=True)
class Payments:
    components: tuple[str, ...] | None = None
    group_by: Grouping = None
    weight: Weight | ArrayLike | None = None
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    states: tuple[str, ...] | None = None
    kinds: tuple[str, ...] | None = None
    targets: tuple[str, ...] | None = None

    def request(self, name: str, declaration: cf.CashflowDeclaration) -> Request:
        axes = self.group_by if isinstance(self.group_by, tuple) else (self.group_by,)
        if self.group_by is not None and (
            not axes
            or any(a not in ("component", "kind", "state", "target") for a in axes)
            or len(set(axes)) != len(axes)
        ):
            raise ValueError(f"Unknown payment dimension {self.group_by!r}.")
        components = self.components
        if components is not None:
            if isinstance(components, str) or not components:
                raise ValueError("Select a nonempty tuple of payment components.")
            components = tuple(components)
            if len(set(components)) != len(components):
                raise ValueError("Payment component selection contains duplicates.")
            for component in components:
                if component not in declaration.names:
                    raise ValueError(
                        f"Payment query {name!r} references unknown component "
                        f"{component!r}."
                    )
        if not isinstance(name, str) or not name:
            raise ValueError("Payment query names must be non-empty strings.")
        # The view rules apply to weights: scalar arrays become Python numbers.
        view = cf._normalised_view(cf.Total(weight=self.weight, terminal=self.terminal))
        return Request(
            name,
            PaymentMeasure(
                components,
                self.group_by,
                cast(Any, view.weight),
                self.states,
                self.kinds,
                self.targets,
            ),
            _flow(self.terminal, self.every, self.cumulative),
        )


@dataclass(frozen=True)
class TransitionCount:
    """Expected number of crossings, including transfers within a step."""

    edge: tuple[str, str]
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | Payment | None = None

    def request(self, name: str) -> Request:
        return Request(
            name,
            CountMeasure(self.edge, *_measure_weight(self.weight)),
            _flow(self.terminal, self.every, self.cumulative),
        )


@dataclass(frozen=True)
class Exposure:
    """Time spent in one state under solver midpoint quadrature."""

    state: str
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | Payment | None = None

    def request(self, name: str) -> Request:
        return Request(
            name,
            ExposureMeasure(self.state, *_measure_weight(self.weight)),
            _flow(self.terminal, self.every, self.cumulative),
        )


def logical_query(
    *,
    occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
    payments: Mapping[str, Payments] | None = None,
    measures: Mapping[str, TransitionCount | Exposure] | None = None,
    cashflows: cf.CashflowDeclaration | None = None,
    checkpoint_every: int | None = None,
) -> LogicalQuery:
    """Lower private query requests to the canonical IR."""
    if measures and payments and measures.keys() & payments.keys():
        raise ValueError("Payment and measure output names must be distinct.")
    single = isinstance(occupancy, Occupancy)
    if occupancy is None:
        requests: tuple[Request, ...] = ()
    elif isinstance(occupancy, Occupancy):
        requests = (occupancy.request(""),)
    else:
        if not isinstance(occupancy, Mapping) or not all(
            isinstance(name, str) and isinstance(query, Occupancy)
            for name, query in occupancy.items()
        ):
            raise TypeError("Expected an Occupancy query or a mapping of them.")
        if not occupancy:
            raise ValueError("Select at least one named occupancy query.")
        requests = tuple(query.request(name) for name, query in occupancy.items())
    if payments and cashflows is None:
        raise ValueError("Payment queries require cashflows.")
    flows = [
        query.request(name, cashflows)
        for name, query in (payments or {}).items()
        if cashflows is not None
    ]
    flows.extend(m.request(name) for name, m in (measures or {}).items())
    return LogicalQuery(
        requests,
        tuple(flows),
        single,
        cashflows=cashflows is not None,
        checkpoint_every=checkpoint_every,
    )


def prepare_queries(
    model: Model,
    *,
    measures: Mapping[str, TransitionCount | Exposure] | None = None,
    payments: Mapping[str, Payments] | None = None,
    occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
    cashflows: cf.CashflowDeclaration | None = None,
    checkpoint_every: int | None = None,
    **options: Any,
):
    """Compile the selected measures into a single fused solver plan.

    ``checkpoint_every`` sets the reverse-mode checkpoint interval in steps
    for several occupancy schedules on the reference scan. It must be a
    multiple of their base interval. Larger groups save fewer carries but
    store per-step residuals inside each group.
    """
    query = logical_query(
        occupancy=occupancy,
        payments=payments,
        measures=measures,
        cashflows=cashflows,
        checkpoint_every=checkpoint_every,
    )
    return prepare_solve(
        model, probability=None, cashflows=cashflows, query=query, **options
    )

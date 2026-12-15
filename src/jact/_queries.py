"""Private query algebra for occupancy and contribution measures.

Occupancy is a snapshot vector in reachable order. Payments select a set
of components before grouping. Interval and terminal reductions both weight
contributions at their own clocks. No query changes the transition graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from . import cashflows as cf
from ._cashflow_ir import (
    CashflowComponentSpec,
    ComponentSource,
    ComponentSumSource,
    DurationEventSpec,
    ScheduledEventSpec,
    StateRateSpec,
    TransitionLumpSpec,
)
from ._planning import (
    DurationOccupancy,
    SolverPlan,
    _prepare_cashflow_components,
    _state_rows,
    _validate_positive_integer,
    prepare_cashflow_views,
    prepare_solve,
)
from .model import Model
from .probability import StateProbability
from .typing import ArrayLike, Weight


@dataclass(frozen=True)
class Occupancy:
    """Group by reachable state, including initial points and compressed mass."""

    minimum_steps: int = 0


@dataclass(frozen=True)
class Payments:
    components: tuple[str, ...] | None = None
    group_by: Literal["component", "kind", "state"] | None = None
    weight: Weight | ArrayLike | None = None
    terminal: bool = False
    every: int | None = None

    def validation_view(self) -> cf.CashflowView:
        if self.group_by not in (None, "component", "kind", "state"):
            raise ValueError(f"Unknown payment dimension {self.group_by!r}.")
        if self.components is None:
            return cf.Total(weight=self.weight, terminal=self.terminal)
        if isinstance(self.components, str) or not self.components:
            raise ValueError("Select a nonempty tuple of payment components.")
        if len(set(self.components)) != len(self.components):
            raise ValueError("Payment component selection contains duplicates.")
        return cf.Group(self.components, weight=self.weight, terminal=self.terminal)


_KINDS = {
    StateRateSpec: "state_rate",
    TransitionLumpSpec: "transition_lump",
    ScheduledEventSpec: "scheduled_event",
    DurationEventSpec: "duration_event",
}


def _partition(spec: CashflowComponentSpec, state: int) -> CashflowComponentSpec:
    if isinstance(spec, DurationEventSpec):
        return DurationEventSpec(
            tuple(p for p in spec.targets if p.state_index == state)
        )
    if isinstance(spec, TransitionLumpSpec):
        return TransitionLumpSpec(
            tuple(p for p in spec.payments if p.source_index == state)
        )
    return spec._replace(
        payments=tuple(p for p in spec.payments if p.state_index == state)
    )


@dataclass(frozen=True)
class TransitionCount:
    """Expected number of crossings, including transfers within a step."""

    edge: tuple[str, str]
    terminal: bool = False
    every: int | None = None


@dataclass(frozen=True)
class Exposure:
    """Time spent in one state under solver midpoint quadrature."""

    state: str
    terminal: bool = False
    every: int | None = None


def _unit(t: Any, d: Any, **kwargs: Any) -> float:
    return 1.0


def _add_measures(
    model: Model,
    plan: SolverPlan,
    points: tuple[str, ...],
    measures: Mapping[str, TransitionCount | Exposure],
) -> SolverPlan:
    # Bind in a separate namespace so payment totals and component filters
    # can never include a count or exposure. Reuse one task per measure.
    sources: dict[str | tuple[str, str], str] = {}
    components: dict[str, cf.CashflowComponent] = {}
    views: dict[str, cf.CashflowView] = {}
    for name, measure in measures.items():
        key = measure.edge if isinstance(measure, TransitionCount) else measure.state
        source = sources.setdefault(key, name)
        if isinstance(measure, TransitionCount):
            components[source] = cf.TransitionLump({measure.edge: _unit})
        else:
            components[source] = cf.StateRate({measure.state: _unit})
        views[name] = cf.Raw(source, terminal=measure.terminal)
    declaration = model.state_space.cashflows(components)
    states = plan.reduced.reachable_states
    requests = prepare_cashflow_views(declaration, views, states)
    # Pruning can leave holes in the original task numbering.
    last = max(
        (i for row in plan.rows for i in (*row.payment_tasks, *row.duration_targets)),
        default=-1,
    )
    specs = plan.components + _prepare_cashflow_components(
        declaration,
        states,
        plan.reduced.solver_matrix,
        task_start=last + 1,
    )
    indices = {
        name: i for i, name in enumerate(declaration.names, start=len(plan.components))
    }
    bound = tuple(
        view._replace(sources=(ComponentSource(indices[view.leaf_names[0]]),))
        for view in requests
    )
    return plan._replace(
        has_cashflows=True,
        components=specs,
        views=plan.views + bound,
        rows=_state_rows(plan.reduced, points, specs),
    )


def prepare_queries(
    model: Model,
    *,
    measures: Mapping[str, TransitionCount | Exposure] | None = None,
    payments: Mapping[str, Payments] | None = None,
    occupancy: Occupancy | None = None,
    cashflows: cf.CashflowDeclaration | None = None,
    **options: Any,
):
    """Compile the selected measures into a single fused solver plan."""
    if measures and payments and measures.keys() & payments.keys():
        raise ValueError("Payment and measure output names must be distinct.")
    plan, inputs, placement = _prepare_outputs(
        model, occupancy=occupancy, payments=payments, cashflows=cashflows, **options
    )
    if occupancy is not None and occupancy.minimum_steps != 0:
        minimum = occupancy.minimum_steps
        if type(minimum) is not int or minimum < 0:
            raise ValueError("minimum_steps must be a nonnegative integer.")
        if plan.config.width < plan.config.n_steps and minimum >= plan.config.width:
            raise ValueError(
                "Duration threshold lies beyond the compressed tail cutoff."
            )
        reducer = DurationOccupancy(minimum, options["steps_per_unit"])
        plan = plan._replace(probability=reducer, output=DurationOccupancy)
    if measures:
        plan = _add_measures(model, plan, inputs.initial.states, measures)
    schedules = {name: q.every for name, q in (payments or {}).items()}
    schedules.update({name: m.every for name, m in (measures or {}).items()})
    views = []
    for view in plan.views:
        every = schedules[view.name]
        if every is not None:
            every = _validate_positive_integer("every", every)
            if view.terminal or plan.config.n_steps % every:
                raise ValueError(
                    "every requires an interval and must divide the step count."
                )
            if every == plan.record_every:
                every = None
        views.append(view._replace(every=every))
    return plan._replace(views=tuple(views)), inputs, placement


def _prepare_outputs(
    model: Model,
    *,
    occupancy: Occupancy | None = None,
    payments: Mapping[str, Payments] | None = None,
    cashflows: cf.CashflowDeclaration | None = None,
    **options: Any,
):
    """Compile queries to one solver plan, preserving the ModelResult layout."""
    if occupancy is not None and not isinstance(occupancy, Occupancy):
        raise TypeError("Expected an Occupancy query.")
    queries = {} if payments is None else dict(payments)
    # Validate the original declaration, names, weights and clocks before
    # pruning. The union of these views determines the live payment tasks.
    views = {name: q.validation_view() for name, q in queries.items()}
    plan, inputs, placement = prepare_solve(
        model,
        probability=StateProbability() if occupancy is not None else None,
        cashflows=cashflows,
        cashflow_views=views if cashflows is not None or queries else None,
        **options,
    )
    if cashflows is None or not queries:
        return plan, inputs, placement

    states = plan.reduced.reachable_states
    names = cashflows.names
    # A component can span several source states. Partition its attachments
    # once, retaining the original task IDs even for overlapping selections.
    parts: list[CashflowComponentSpec] = []
    labels: list[tuple[str, str, str | None]] = []
    for name, spec in zip(names, plan.components, strict=True):
        users = [
            q for q in queries.values() if q.components is None or name in q.components
        ]
        if not users:
            continue
        kind = _KINDS[type(spec)]
        if any(q.group_by == "state" for q in users):
            for i, state in enumerate(states):
                part = _partition(spec, i)
                if (
                    part.targets
                    if isinstance(part, DurationEventSpec)
                    else part.payments
                ):
                    parts.append(part)
                    labels.append((name, kind, state))
        else:
            parts.append(spec)
            labels.append((name, kind, None))

    bound = []
    for view in plan.views:
        query = queries[view.name]
        selected = query.components or names
        dimension = query.group_by
        if dimension == "state":
            keys = states
        elif dimension == "kind":
            keys = tuple(_KINDS.values())
        elif dimension == "component":
            keys = tuple(name for name in names if name in selected)
        else:
            keys = (view.name,)
        groups: dict[str, list[int]] = {key: [] for key in keys}
        for index, (name, kind, state) in enumerate(labels):
            if name not in selected:
                continue
            key = {"state": state, "kind": kind, "component": name, None: view.name}[
                dimension
            ]
            assert key is not None
            groups[key].append(index)
        bound.append(
            view._replace(
                output="single" if dimension is None else "mapping",
                leaf_names=keys,
                sources=tuple(
                    ComponentSumSource(tuple(indices)) for indices in groups.values()
                ),
            )
        )
    components = tuple(parts)
    return (
        plan._replace(
            components=components,
            rows=_state_rows(plan.reduced, inputs.initial.states, components),
            views=tuple(bound),
        ),
        inputs,
        placement,
    )

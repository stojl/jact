"""Queries: request only the measures a calculation needs.

``Occupancy`` observes probability mass as snapshots. ``Payments``,
``Exposure`` and ``TransitionCount`` accumulate flows over intervals or the
horizon. ``query`` (also ``Model.query`` and ``jact.query``) evaluates them
in one fused solve on the JAX reference and returns a ``QueryResult``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, cast

import jax
import jax.numpy as jnp

from ._planning import PointSource, SolverPlan
from ._query_ir import Grouping
from .solver import _format_result, _run_jax
from .typing import Payment

if TYPE_CHECKING:
    from .model import Model

__all__ = [
    "Exposure",
    "Occupancy",
    "Payments",
    "QueryCoordinates",
    "QueryResult",
    "TransitionCount",
    "query",
]


@dataclass(frozen=True)
class Occupancy:
    """Probability of occupying each reachable state at each snapshot.

    Includes initial point masses and compressed tail mass. With
    ``minimum_duration`` only mass that has stayed in its state at least
    that long counts. It is in time units and must lie on the duration
    grid. ``weight="duration"`` weights mass by elapsed duration in time units.
    ``every`` overrides ``record_every`` for this snapshot schedule.
    ``part`` selects one component of the numerical state instead of whole
    occupancy: ``continuous`` mass with tail, regular ``cells``,
    exact initial ``point`` masses or the compressed ``tail``.
    """

    minimum_duration: float = 0.0
    every: int | None = None
    weight: Literal["duration"] | None = None
    part: Literal["state", "continuous", "cells", "point", "tail"] = "state"


@dataclass(frozen=True)
class Payments:
    """Expected payments from selected cashflow components.

    ``components`` selects declared components (all by default).
    ``group_by`` accepts component, kind, state, transition target or a tuple
    of these axes. Filters apply before grouping. ``weight`` multiplies contributions at
    their own clocks. ``terminal`` sums over time; ``every`` sets a separate
    streaming interval in steps.
    """

    components: tuple[str, ...] | None = None
    group_by: Grouping = None
    weight: Any = None
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    states: tuple[str, ...] | None = None
    kinds: tuple[str, ...] | None = None
    targets: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TransitionCount:
    """Expected number of transitions along one edge.

    ``weight`` is ``"duration"`` or a payment callable ``(t, d, **inputs)``
    evaluated like a declared transition lump on ``edge``.
    """

    edge: tuple[str, str]
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | Payment | None = None


@dataclass(frozen=True)
class Exposure:
    """Expected time spent in one state, optionally weighted.

    ``weight`` is ``"duration"`` or a payment callable ``(t, d, **inputs)``
    evaluated like a declared state rate in ``state``.
    """

    state: str
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | Payment | None = None


@dataclass(frozen=True)
class QueryCoordinates:
    """Static recording grid of one evaluated quantity, in solver steps."""

    emission: Literal["snapshot", "interval", "cumulative", "terminal"]
    steps_per_unit: int
    steps: int
    every: int | None
    states: tuple[str, ...] = ()
    group_by: Grouping = None
    groups: tuple[str | tuple[str, ...], ...] = ()
    # Occupancy part: whole state, continuous mass, cells, points or tail.
    part: str | None = None

    @property
    def boundaries(self) -> range:
        """Snapshot steps or interval endpoints, including the origin."""
        return range(0, self.steps + 1, self.every or self.steps)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class QueryResult:
    """Occupancy, payment and measure results of one fused solve.

    Payments and measures are separate mappings, so payment totals never
    include counts or exposure. ``occupancy`` is one array in reachable state
    order, a mapping of named arrays or ``None``.
    """

    states: tuple[str, ...]
    occupancy: Any
    payments: dict[str, Any]
    measures: dict[str, Any]

    _coordinates: tuple[tuple[str, QueryCoordinates], ...] = ()

    def coordinates(self, name: str) -> QueryCoordinates:
        """Return the recording grid and state labels of a named output."""
        matches = [grid for key, grid in self._coordinates if key == name]
        if not matches:
            raise KeyError(name)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous occupancy and flow name {name!r}.")
        return matches[0]

    def array(
        self, name: str, *, group: str | tuple[str, ...] | None = None
    ) -> jax.Array:
        """Select one array, including a single leaf of a grouped payment."""
        if self._coordinates:
            self.coordinates(name)
        if name in self.payments:
            value = self.payments[name]
        elif name in self.measures:
            value = self.measures[name]
        elif isinstance(self.occupancy, Mapping):
            value = self.occupancy[name]
        elif name == "" and self.occupancy is not None:
            value = self.occupancy
        else:
            raise KeyError(name)
        if isinstance(value, Mapping):
            if group is None:
                raise ValueError("Select a group or use an ungrouped output.")
            return value[group]
        if group is not None:
            raise ValueError("An ungrouped output has no group labels.")
        return value

    def dimensions(self, name: str) -> tuple[str, ...]:
        """Array axes for a policy result or its portfolio sums."""
        grid = self.coordinates(name)
        value = self.array(name, group=grid.groups[0] if grid.groups else None)
        time = () if grid.emission == "terminal" else ("time",)
        # Point parts are grouped by state; cells add a duration axis.
        states = ("state",) if grid.states and grid.part != "point" else ()
        cells = ("duration",) if grid.part == "cells" else ()
        inner = len(time) + len(states) + len(cells)
        policy = ("policy",) if value.ndim > inner else ()
        return time + policy + states + cells

    def rows(self, name: str):
        """Iterate host records for one output outside JIT, in coordinate order."""
        import numpy as np

        grid = self.coordinates(name)
        dims = self.dimensions(name)
        axes = (grid.group_by,) if isinstance(grid.group_by, str) else grid.group_by
        if grid.part == "tail":
            axes = ("quantity",)
        for group in grid.groups or (None,):
            labels = (group,) if isinstance(group, str) else group
            keys = dict(zip(axes or (), labels or (), strict=True))
            values = np.asarray(self.array(name, group=group))
            for index in np.ndindex(values.shape):
                row: dict[str, Any] = {**keys}
                for dim, i in zip(dims, index, strict=True):
                    if dim == "time":
                        end = i + int(grid.emission != "snapshot")
                        row["time"] = grid.boundaries[end] / grid.steps_per_unit
                        if grid.emission in ("interval", "cumulative"):
                            row["start"] = (
                                0.0
                                if grid.emission == "cumulative"
                                else grid.boundaries[i] / grid.steps_per_unit
                            )
                    elif dim == "duration":
                        # Regular cells start at their left node.
                        row[dim] = i / grid.steps_per_unit
                    else:
                        row[dim] = grid.states[i] if dim == "state" else i
                yield {**row, "value": values[index].item()}

    def _aligned(
        self, left: str, right: str, group: str | tuple[str, ...] | None
    ) -> tuple[jax.Array, jax.Array]:
        a, b = self.array(left, group=group), self.array(right, group=group)
        if a.shape != b.shape or (
            self._coordinates and self.coordinates(left) != self.coordinates(right)
        ):
            raise ValueError(
                "Operands must have the same recording schedule and coordinates."
            )
        return a, b

    def combine(
        self,
        left: str,
        operation: Literal["+", "-", "*"],
        right: str,
        *,
        group: str | tuple[str, ...] | None = None,
    ) -> jax.Array:
        """Apply elementwise arithmetic to aligned quantities without broadcasting."""
        a, b = self._aligned(left, right, group)
        if operation == "+":
            return a + b
        if operation == "-":
            return a - b
        if operation == "*":
            return a * b
        raise ValueError(
            "Choose +, - or *. For division use ratio with an explicit zero."
        )

    def ratio(
        self,
        numerator: str,
        denominator: str,
        *,
        zero: float,
        group: str | tuple[str, ...] | None = None,
        reduction: Literal["sum", "mean", "ratio_of_sums"] | None = None,
    ) -> jax.Array:
        """Divide aligned quantities. Use on portfolio sums for a ratio of sums."""
        a, b = self._aligned(numerator, denominator, group)
        axis = 0
        if reduction is not None:
            if reduction not in ("sum", "mean", "ratio_of_sums"):
                raise ValueError("Unknown ratio reduction.")
            dims = self.dimensions(numerator)
            if "policy" not in dims:
                raise ValueError("Ratio reductions require policy results.")
            axis = dims.index("policy")
            if reduction == "ratio_of_sums":
                a, b = a.sum(axis), b.sum(axis)
        if jnp.ndim(zero):
            raise ValueError("The zero-denominator replacement must be scalar.")
        missing = jnp.equal(b, 0)
        # Avoid dividing by zero even in the inactive branch of reverse mode.
        safe_a = jax.lax.select(missing, jnp.full_like(a, zero), a)
        safe_b = jax.lax.select(missing, jnp.ones_like(b), b)
        result = safe_a / safe_b
        if reduction == "sum":
            return result.sum(axis)
        if reduction == "mean":
            return result.mean(axis)
        return result

    def tree_flatten(self):
        return (self.occupancy, self.payments, self.measures), (
            self.states,
            self._coordinates,
        )

    @classmethod
    def tree_unflatten(cls, metadata, children):
        states, coordinates = metadata
        return cls(states, *children, _coordinates=coordinates)


def _occupancy_steps(query: Occupancy, steps_per_unit: int):
    from ._queries import Occupancy as Private

    if not isinstance(query, Occupancy):
        raise TypeError("Expected an Occupancy query.")
    value = query.minimum_duration
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError("minimum_duration must be a nonnegative number.")
    steps = round(value * steps_per_unit)
    if abs(steps - value * steps_per_unit) > 1e-9 * max(1.0, value * steps_per_unit):
        raise ValueError(
            f"minimum_duration {value} does not lie on the duration grid of "
            f"1/{steps_per_unit}."
        )
    if query.weight not in (None, "duration"):
        raise ValueError("Occupancy weight must be 'duration' or None.")
    if query.part == "density":
        raise ValueError(
            "Occupancy part 'density' is named 'cells'; 'continuous' is the "
            "duration density summed over cells."
        )
    return Private(
        minimum_steps=steps,
        every=query.every,
        duration_weighted=query.weight == "duration",
        part=query.part,
    )


def _stream_key(request: Any) -> tuple[Any, ...]:
    """Fields of a flow request, comparing unhashable values by identity."""
    values: list[Any] = [type(request)]
    for field in fields(request):
        value = getattr(request, field.name)
        try:
            hash(value)
        except TypeError:
            value = ("id", id(value))
        values.append(value)
    return tuple(values)


def _stream_aliases(
    payments: Mapping[str, Any] | None, measures: Mapping[str, Any] | None
) -> dict[str, str]:
    """Map each flow request equal to an earlier one to that earlier name.

    Equal requests share one bound stream and accumulator; the result
    repeats the shared arrays under every requested name.
    """
    aliases: dict[str, str] = {}
    for requests in (payments or {}, measures or {}):
        first: dict[tuple[Any, ...], str] = {}
        for name, request in requests.items():
            try:
                key = _stream_key(request)
            except TypeError:  # Not a query dataclass; validated later.
                continue
            if key in first:
                aliases[name] = first[key]
            else:
                first[key] = name
    return aliases


def _lower_requests(
    kwargs: Mapping[str, Any],
    occupancy: Occupancy | Mapping[str, Occupancy] | None,
    payments: Mapping[str, Payments] | None,
    measures: Mapping[str, TransitionCount | Exposure] | None,
) -> tuple[Any, Any, Any]:
    """Validate public requests and lower them to the private query frontend."""
    from . import _queries

    for name in ("probability", "cashflow_views"):
        if name in kwargs:
            raise TypeError(f"Queries replace {name!r}; request outputs as queries.")
    if occupancy is None and not payments and not measures:
        raise ValueError("Request at least one occupancy, payment or measure.")
    if payments and kwargs.get("cashflows") is None:
        raise ValueError("Payment queries require cashflows.")
    steps_per_unit = kwargs.get("steps_per_unit")
    if not isinstance(steps_per_unit, int):
        raise ValueError("steps_per_unit must be a positive integer.")
    private_occupancy = None
    if isinstance(occupancy, Mapping):
        private_occupancy = {
            name: _occupancy_steps(q, steps_per_unit) for name, q in occupancy.items()
        }
    elif occupancy is not None:
        private_occupancy = _occupancy_steps(occupancy, steps_per_unit)
    aliases = _stream_aliases(payments, measures)
    private_payments = None
    if payments is not None:
        private_payments = {}
        for name, q in payments.items():
            if not isinstance(q, Payments):
                raise TypeError(f"Payment query {name!r} must be a Payments.")
            if name in aliases:
                continue
            private_payments[name] = _queries.Payments(
                q.components,
                q.group_by,
                q.weight,
                q.terminal,
                q.every,
                q.cumulative,
                q.states,
                q.kinds,
                q.targets,
            )
    private_measures = None
    if measures is not None:
        private_measures = {}
        for name, m in measures.items():
            if name in aliases and isinstance(m, (TransitionCount, Exposure)):
                continue
            if isinstance(m, TransitionCount):
                source, target = m.edge
                private_measures[name] = _queries.TransitionCount(
                    (source, target), m.terminal, m.every, m.cumulative, m.weight
                )
            elif isinstance(m, Exposure):
                private_measures[name] = _queries.Exposure(
                    m.state, m.terminal, m.every, m.cumulative, m.weight
                )
            else:
                raise TypeError(
                    f"Measure {name!r} must be a TransitionCount or Exposure."
                )
    return private_occupancy, private_payments, private_measures


def _query_result(
    plan: SolverPlan, result, steps_per_unit: int, occupancy, payments, measures
) -> QueryResult:
    flows = dict(result.cashflows or {})
    coordinates: list[tuple[str, QueryCoordinates]] = []
    requirements = plan.probability_requirements() or ()
    for path, part in plan.parts:
        groups: tuple[str, ...] = ()
        if part == "point":
            groups = tuple(
                r.leaf.path[-1]
                for r in requirements
                if isinstance(r.source, PointSource) and r.leaf.path[:-1] == path
            )
        elif part == "tail":
            groups = ("mass", "duration")
        coordinates.append(
            (
                path[0] if path else "",
                QueryCoordinates(
                    "snapshot",
                    steps_per_unit,
                    plan.config.n_steps,
                    plan.record_every,
                    result.states,
                    group_by="state" if part == "point" else None,
                    groups=groups,
                    part=part,
                ),
            )
        )
    for requirement in () if plan.parts else requirements:
        name = requirement.leaf.path[0] if requirement.leaf.path else ""
        coordinates.append(
            (
                name,
                QueryCoordinates(
                    "snapshot",
                    steps_per_unit,
                    plan.config.n_steps,
                    requirement.record_every,
                    result.states,
                ),
            )
        )
    for view in plan.views:
        payment = payments.get(view.name) if payments else None
        if view.joint_keys:
            leaves = cast(dict[str, Any], flows[view.name])
            flows[view.name] = cast(
                Any,
                {
                    key: leaves[name]
                    for key, name in zip(view.joint_keys, view.leaf_names, strict=True)
                },
            )
        coordinates.append(
            (
                view.name,
                QueryCoordinates(
                    "terminal"
                    if view.terminal
                    else "cumulative"
                    if view.cumulative
                    else "interval",
                    steps_per_unit,
                    plan.config.n_steps,
                    None if view.terminal else (view.every or plan.record_every),
                    group_by=payment.group_by if payment else None,
                    groups=view.joint_keys
                    or (tuple(view.leaf_names) if view.output == "mapping" else ()),
                ),
            )
        )
    shared = dict(coordinates)
    for alias, name in _stream_aliases(payments, measures).items():
        flows[alias] = flows[name]
        coordinates.append((alias, shared[name]))
    return QueryResult(
        _coordinates=tuple(sorted(coordinates, key=lambda pair: pair[0])),
        states=result.states,
        occupancy=result.probability if occupancy is not None else None,
        payments={name: flows[name] for name in payments or {}},
        measures={name: flows[name] for name in measures or {}},
    )


def query(
    model: Model,
    *,
    occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
    payments: Mapping[str, Payments] | None = None,
    measures: Mapping[str, TransitionCount | Exposure] | None = None,
    checkpoint_every: int | None = None,
    **kwargs: Any,
) -> QueryResult:
    """Compute only the requested measures in one fused JAX solve.

    Takes the keyword solve arguments except ``probability`` and
    ``cashflow_views``, which queries replace. ``checkpoint_every`` sets the
    reverse-mode checkpoint interval in steps for several occupancy
    schedules.
    """
    from . import _queries

    private = _lower_requests(kwargs, occupancy, payments, measures)
    plan, inputs, placement = _queries.prepare_queries(
        model,
        occupancy=private[0],
        payments=private[1],
        measures=private[2],
        checkpoint_every=checkpoint_every,
        **kwargs,
    )
    result = _format_result(plan, _run_jax(plan, inputs, placement))
    return _query_result(
        plan, result, kwargs["steps_per_unit"], occupancy, payments, measures
    )

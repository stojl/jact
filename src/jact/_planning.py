# pyright: strict, reportMissingImports=false, reportUnknownMemberType=false, reportUntypedFunctionDecorator=false, reportPrivateUsage=false
"""Bind solve arguments to immutable numerical decisions and runtime operands."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import product
from numbers import Integral
from typing import Any, Literal, NamedTuple, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np

from ._cashflow_ir import (
    CashflowComponentSpec,
    CashflowComponentSpecs,
    CashflowViewSource,
    ComponentSource,
    ComponentSumSource,
    DurationEventSpec,
    DurationTargetPayment,
    IdentityCallable,
    KindSource,
    PreparedCashflowView,
    PreparedCashflowViews,
    ScheduledEventSpec,
    StatePayment,
    StateRateSpec,
    StateSource,
    TotalSource,
    TransitionLumpSpec,
    TransitionPayment,
)
from ._derived import FieldGraph
from ._field_values import as_field_value
from ._local import Pointwise, split_shared
from ._physical import Placement, _resolve_devices
from ._query_ir import (
    KINDS,
    LEGACY_PARTS,
    CountMeasure,
    ExposureMeasure,
    Interval,
    LogicalQuery,
    OccupancyMeasure,
    Part,
    PaymentMeasure,
    Request,
    Snapshot,
    Terminal,
    from_legacy,
)
from ._sampling import Context, GridSamples, SamplingPlan
from .cashflows import (
    CashflowComponent,
    CashflowDeclaration,
    CashflowView,
    DurationEvent,
    Scalar,
    Scaled,
    ScheduledEvent,
    StateRate,
    TransitionLump,
    _normalise_weight,
    validate_cashflow_views,
)
from .initial_distribution import InitialDistribution, _CanonicalDistribution
from .model import Model, ReducedModel
from .probability import (
    CallbackFn,
    Density,
    DensityProbability,
    Full,
    PointMass,
    ProbabilityOutput,
    StateCarry,
    StateProbability,
    Tail,
    _PointMass,
    resolve_callback,
)
from .state_space import StateSpace
from .typing import ArrayLike, Derived, Intensity, Payment, Weight

_DType: TypeAlias = np.dtype[np.generic]


class DurationGrid(NamedTuple):
    """Logical duration grid and independent function cutoffs."""

    n_steps: int
    width: int
    intensity_limit: float | None
    payment_limit: float | None
    probability_limit: float | None


class StateRow(NamedTuple):
    """Outgoing targets are ordered by hazard slot. Incoming pairs are source, slot."""

    targets: tuple[int, ...]
    incoming: tuple[tuple[int, int], ...]
    point_index: int | None
    payment_tasks: tuple[int, ...]
    duration_targets: tuple[int, ...]


def _state_rows(
    reduced: ReducedModel,
    points: tuple[str, ...],
    components: CashflowComponentSpecs,
) -> tuple[StateRow, ...]:
    targets = tuple(
        tuple(j for j, fn in enumerate(row) if fn is not None)
        for row in reduced.solver_matrix
    )
    incoming: list[list[tuple[int, int]]] = [[] for _ in targets]
    tasks: list[list[int]] = [[] for _ in targets]
    events: list[list[int]] = [[] for _ in targets]
    for i, outgoing in enumerate(targets):
        for slot, target in enumerate(outgoing):
            incoming[target].append((i, slot))
    for component in components:
        if isinstance(component, DurationEventSpec):
            for target_payment in component.targets:
                events[target_payment.state_index].append(target_payment.task_id)
        else:
            for payment in component.payments:
                source = (
                    payment.source_index
                    if isinstance(payment, TransitionPayment)
                    else payment.state_index
                )
                tasks[source].append(payment.task_id)
    return tuple(
        StateRow(
            targets[i],
            tuple(incoming[i]),
            points.index(name) if name in points else None,
            tuple(dict.fromkeys(tasks[i])),
            tuple(dict.fromkeys(events[i])),
        )
        for i, name in enumerate(reduced.reachable_states)
    )


class OutputLeaf(NamedTuple):
    """Output axes after batch. Snapshots prepend time zero, streams sum intervals."""

    path: tuple[str, ...]
    emission: Literal["snapshot", "interval", "terminal"]
    dimensions: tuple[int, ...] = ()

    def shape(self, records: int, batch: int) -> tuple[int, ...]:
        if self.emission == "terminal":
            return (batch,)
        return (records + int(self.emission == "snapshot"), batch, *self.dimensions)


class DurationOccupancy(NamedTuple):
    """Inclusive minimum duration on the snapshot grid, in solver steps."""

    minimum: int
    steps_per_unit: int
    duration_weighted: bool = False

    def __call__(
        self, state: tuple[StateCarry, ...], step: int | jnp.ndarray = 0
    ) -> jnp.ndarray:
        values: list[jnp.ndarray] = []
        for carry in state:
            density = carry.density[:, self.minimum :]
            if self.duration_weighted:
                ages = jnp.arange(carry.density.shape[-1], dtype=density.dtype)
                density = density * (ages[self.minimum :] / self.steps_per_unit)
            mass = jnp.sum(density, axis=-1)
            # Binding rejects thresholds inside the compressed tail.
            if carry.tail is not None:
                mass += carry.tail.mass
            point = carry.point_mass
            if point is not None:
                remaining = jnp.asarray(self.minimum - step, dtype=point.d_0.dtype)
                threshold = remaining / self.steps_per_unit
                value = point.value
                if self.duration_weighted:
                    elapsed = jnp.asarray(step, dtype=value.dtype) / self.steps_per_unit
                    value = value * (point.d_0 + elapsed)
                mass += jnp.where(point.d_0 >= threshold, value, 0)
            values.append(mass)
        return jnp.stack(values, axis=-1)


class OccupancySnapshot(NamedTuple):
    """One occupancy request recorded every ``stride`` base snapshots.

    An empty path stores the single unnamed vector. An unweighted zero minimum uses the
    ordinary state probability reduction and keeps marginal storage.
    """

    path: tuple[str, ...]
    minimum: int
    stride: int
    duration_weighted: bool = False

    @property
    def key(self) -> tuple[int, bool]:
        return self.minimum, self.duration_weighted


class OccupancySet(NamedTuple):
    """Occupancy requests sharing a base snapshot interval and one solve.

    The reference scan stores one history per minimum and weight on the base
    grid and selects each request's boundaries afterwards. Reverse mode
    saves no output buffer in the scan carry. Pallas writes each request
    on its own schedule.
    """

    requests: tuple[OccupancySnapshot, ...]
    steps_per_unit: int
    # Base blocks per reverse-mode checkpoint in the reference scan.
    group: int = 1

    def reducer(self, request: OccupancySnapshot) -> DurationOccupancy | None:
        """The duration restriction, or None for ordinary state probability."""
        if request.minimum or request.duration_weighted:
            return DurationOccupancy(
                request.minimum, self.steps_per_unit, request.duration_weighted
            )
        return None

    def __call__(
        self, state: tuple[StateCarry, ...], step: int | jnp.ndarray = 0
    ) -> dict[tuple[int, bool], jnp.ndarray]:
        unrestricted = resolve_callback(StateProbability(), ())
        values: dict[tuple[int, bool], jnp.ndarray] = {}
        for request in self.requests:
            if request.key in values:
                continue
            reducer = self.reducer(request)
            values[request.key] = (
                unrestricted(state) if reducer is None else reducer(state, step)
            )
        return values

    def select(self, history: dict[tuple[int, bool], jnp.ndarray]) -> Any:
        """Keep each request's boundaries, including time zero."""
        values = {r.path: history[r.key][:: r.stride] for r in self.requests}
        if values.keys() == {()}:
            return values[()]
        return {path[0]: value for path, value in values.items()}


# The built-in reducer that computes each occupancy part on its own.
PART_OUTPUTS: dict[str, type[ProbabilityOutput]] = {
    "continuous": DensityProbability,
    "cells": Density,
    "point": PointMass,
    "tail": Tail,
}


class PartLayout(NamedTuple):
    """Named occupancy parts outside the built-in layouts, one reducer each."""

    parts: tuple[tuple[str, CallbackFn], ...]

    def __call__(self, state: tuple[StateCarry, ...]) -> dict[str, Any]:
        return {name: reducer(state) for name, reducer in self.parts}


class PointSource(NamedTuple):
    """One exact point in reduced state order, including declared zero masses."""

    state_index: int


# Continuous mass includes the tail. Density contains only regular cells.
ProbabilitySource: TypeAlias = (
    Literal["occupancy", "continuous_mass", "density", "tail_mass", "tail_duration"]
    | PointSource
    | DurationOccupancy
)


class OutputRequirement(NamedTuple):
    """One requested reduction, with a path relative to its result subtree.

    Cashflow sources already encode component selection and grouping.
    A view weight applies at contribution time, even for terminal output.
    """

    source: ProbabilitySource | CashflowViewSource
    leaf: OutputLeaf
    record_every: int | None
    weight: Weight | Scalar | None = None

    @property
    def axes(self) -> tuple[str, ...]:
        if self.leaf.emission == "terminal":
            return ("policy",)
        return ("time", "policy") + ("state", "duration")[: len(self.leaf.dimensions)]


class PaymentSample(NamedTuple):
    state: int
    edge: int | None
    grid: GridSamples | None


def payment_samples(
    components: CashflowComponentSpecs, sampling: SamplingPlan
) -> dict[int, PaymentSample]:
    """One sampling domain per core, independent of weights and output grouping."""
    tasks: dict[int, PaymentSample] = {}
    for component in components:
        if isinstance(component, DurationEventSpec):
            for target in component.targets:
                tasks[target.task_id] = PaymentSample(target.state_index, None, None)
            continue
        grid = (
            sampling.event
            if isinstance(component, ScheduledEventSpec)
            else sampling.payment
        )
        for item in component.payments:
            if isinstance(item, TransitionPayment):
                tasks[item.task_id] = PaymentSample(
                    item.source_index, item.hazard_slot, grid
                )
            else:
                tasks[item.task_id] = PaymentSample(item.state_index, None, grid)
    return tasks


class PlanContexts(NamedTuple):
    """Where a plan samples each function; see ``SolverPlan.contexts``.

    ``intensities`` has one set per reachable state, ``tasks`` one per payment
    task (including unit measures) and ``outputs`` one per cashflow view: the
    contexts of the tasks it reads and of its weight.
    """

    intensities: tuple[frozenset[Context], ...]
    tasks: dict[int, frozenset[Context]]
    outputs: dict[str, frozenset[Context]]


class SolverPlan(NamedTuple):
    """Static decisions shared by the reference and experimental engines."""

    reduced: ReducedModel
    step_size: float
    record_every: int
    probability: CallbackFn
    output: type[Any] | None
    has_cashflows: bool
    components: CashflowComponentSpecs
    views: PreparedCashflowViews
    config: DurationGrid
    fields: FieldGraph
    rows: tuple[StateRow, ...]
    # Bound occupancy parts other than whole-state occupancy, by result path.
    parts: tuple[tuple[tuple[str, ...], Part], ...] = ()

    @property
    def snapshots(self) -> bool:
        return self.output in (StateProbability, DurationOccupancy, OccupancySet)

    @property
    def probability_disabled(self) -> bool:
        return self.output is None

    @property
    def records(self) -> int:
        return self.config.n_steps // self.record_every

    def consumers(self) -> tuple[Any, ...]:
        """Every function that reads inputs or derived fields."""
        found: list[Any] = [fn for row in self.reduced.solver_matrix for fn in row]
        for spec in self.components:
            if isinstance(spec, ScheduledEventSpec):
                found.append(spec.when)
            if isinstance(spec, DurationEventSpec):
                for target in spec.targets:
                    found.extend((target.at_duration, target.payment, target.weight))
            else:
                for payment in spec.payments:
                    found.extend((payment.payment, payment.weight))
        found.extend(view.weight for view in self.views)
        return tuple(found)

    def prune_fields(self) -> SolverPlan:
        """Drop derived fields that no remaining consumer can read."""
        return self._replace(fields=self.fields.prune(self.consumers()))

    def probability_requirements(self) -> tuple[OutputRequirement, ...] | None:
        """An empty tuple disables output. None leaves the full state to JAX."""
        vector = (len(self.rows),)

        def snapshot(
            source: ProbabilitySource, path: tuple[str, ...] = ()
        ) -> OutputRequirement:
            if isinstance(source, PointSource):
                dimensions: tuple[int, ...] = ()
            elif source == "density":
                dimensions = (*vector, self.config.width)
            else:
                dimensions = vector
            return OutputRequirement(
                source, OutputLeaf(path, "snapshot", dimensions), self.record_every
            )

        if self.output is None:
            return ()
        if isinstance(self.probability, OccupancySet):
            return tuple(
                OutputRequirement(
                    self.probability.reducer(r) or "occupancy",
                    OutputLeaf(r.path, "snapshot", vector),
                    r.stride * self.record_every,
                )
                for r in self.probability.requests
            )
        if isinstance(self.probability, DurationOccupancy):
            return (snapshot(self.probability),)
        if self.output is StateProbability:
            return (snapshot("occupancy"),)
        if not self.parts:
            return None  # A custom reducer sees the whole state.
        requests: list[OutputRequirement] = []
        for path, part in self.parts:
            if part == "continuous":
                requests.append(snapshot("continuous_mass", path))
            elif part == "cells":
                requests.append(snapshot("density", path))
            elif part == "point":
                requests.extend(
                    snapshot(PointSource(i), (*path, self.reduced.reachable_states[i]))
                    for i, row in enumerate(self.rows)
                    if row.point_index is not None
                )
            else:
                requests.append(snapshot("tail_mass", (*path, "mass")))
                requests.append(snapshot("tail_duration", (*path, "duration")))
        return tuple(requests)

    def probability_paths(self) -> dict[str, tuple[str, ...]]:
        """Result path of each whole-state probability source requested."""
        return {
            r.source: r.leaf.path
            for r in self.probability_requirements() or ()
            if isinstance(r.source, str)
        }

    def cashflow_requirements(self) -> tuple[OutputRequirement, ...] | None:
        """Distinguish absent cashflows (None) from an empty view mapping (())."""
        if not self.has_cashflows:
            return None
        return tuple(
            OutputRequirement(
                source,
                OutputLeaf(
                    (view.name, key) if view.output == "mapping" else (view.name,),
                    "terminal" if view.terminal else "interval",
                ),
                None if view.terminal else (view.every or self.record_every),
                view.weight,
            )
            for view in self.views
            for key, source in zip(view.leaf_names, view.sources, strict=True)
        )

    def contexts(self) -> PlanContexts:
        """Sampling contexts of every function this plan evaluates.

        Intensities of a state are sampled on the intensity grid and at its
        exact point. A payment task follows its clock: state rates and
        transition lumps on the midpoint payment grid, at exact points and at
        same-step arrivals or chained transfers; scheduled events on the left
        payment grid and exact points; duration events at their target. A
        view weight is evaluated at the clocks of the contributions it
        weights. Values may be shared only between equal contexts.
        """
        config = self.config
        intensities = tuple(
            frozenset(
                {Context("grid", "mid", config.intensity_limit)}
                | (
                    {Context("point", "mid", config.intensity_limit, i)}
                    if row.point_index is not None
                    else set()
                )
            )
            if row.targets
            else frozenset()
            for i, row in enumerate(self.rows)
        )
        limit = config.payment_limit
        tasks: dict[int, frozenset[Context]] = {}
        owners: dict[int, tuple[int, int]] = {}  # task -> (state, kind)
        for spec in self.components:
            kind = _KIND_INDEX[type(spec)]
            for attachment in _attachments(spec):
                task = cast(int, attachment.task_id)
                if isinstance(attachment, DurationTargetPayment):
                    state = attachment.state_index
                    found = {Context("target", "left", limit, state, task)}
                else:
                    state = (
                        attachment.source_index
                        if isinstance(attachment, TransitionPayment)
                        else attachment.state_index
                    )
                    phase: Literal["mid", "left"] = "left" if kind == 2 else "mid"
                    found = {Context("grid", phase, limit)}
                    if self.rows[state].point_index is not None:
                        found.add(Context("point", phase, limit, state))
                    if self.rows[state].incoming and kind == 0 and limit is None:
                        found.add(Context("arrival", "mid", state=state))
                    if self.rows[state].incoming and kind == 1:
                        found.add(Context("chained", "mid", limit, state))
                tasks[task] = tasks.get(task, frozenset()) | found
                owners[task] = (state, kind)

        def members(source: CashflowViewSource) -> set[int]:
            if isinstance(source, ComponentSource):
                indices: tuple[int, ...] = (source.component_index,)
            elif isinstance(source, ComponentSumSource):
                indices = source.component_indices
            else:
                indices = tuple(range(len(self.components)))
            found = {
                cast(int, a.task_id)
                for i in indices
                for a in _attachments(self.components[i])
            }
            if isinstance(source, StateSource):
                return {t for t in found if owners[t][0] == source.state_index}
            if isinstance(source, KindSource):
                return {t for t in found if owners[t][1] == source.kind_index}
            return found

        outputs: dict[str, frozenset[Context]] = {}
        for view in self.views:
            read = {t for source in view.sources for t in members(source)}
            found = {c for t in read for c in tasks[t]}
            if view.weight is not None:
                phases = {"left" if owners[t][1] >= 2 else "mid" for t in read}
                found |= {Context("time", phase) for phase in phases}  # type: ignore[arg-type]
            outputs[view.name] = frozenset(found)
        return PlanContexts(intensities, tasks, outputs)

    def streamed(self) -> tuple[bool, ...]:
        """Every leaf in a view shares its recording boundary."""
        intervals = {
            r.leaf.path[0]
            for r in self.cashflow_requirements() or ()
            if r.record_every is not None
        }
        return tuple(
            v.name in intervals or (not v.sources and not v.terminal)
            for v in self.views
        )

    def output_sizes(self, batch: int) -> tuple[int, ...] | None:
        """Elements in each output buffer under its own recording schedule."""
        probability = self.probability_requirements()
        if probability is None:
            return None
        return tuple(
            math.prod(r.leaf.shape(self.config.n_steps // (r.record_every or 1), batch))
            for r in probability + (self.cashflow_requirements() or ())
        )

    def probability_leaves(self) -> tuple[OutputLeaf, ...] | None:
        requests = self.probability_requirements()
        return None if requests is None else tuple(r.leaf for r in requests)

    def cashflow_leaves(self) -> tuple[OutputLeaf, ...]:
        return tuple(r.leaf for r in self.cashflow_requirements() or ())


class _SolveInputs(NamedTuple):
    initial: _CanonicalDistribution
    batch_size: int
    dtype: _DType
    duration_mid: jnp.ndarray
    duration_left: jnp.ndarray
    covariates: dict[str, Any]


def _get_covariate_batch_size(kwargs: Mapping[str, Any]) -> int | None:
    batch_size = None
    for name, value in kwargs.items():
        paths = cast(
            list[tuple[tuple[Any, ...], Any]],
            jax.tree_util.tree_flatten_with_path(value)[0],
        )
        for path, leaf in paths:
            shape = jnp.shape(leaf)
            if len(shape) == 0:
                continue
            if batch_size is None:
                batch_size = shape[0]
            elif batch_size != shape[0]:
                location = f"{name}{jax.tree_util.keystr(path)}"
                raise ValueError(
                    f"Covariate batch dimensions must match: {location} "
                    f"has size {shape[0]}, expected {batch_size}."
                )
    return batch_size


def _solver_value_dtype(
    canonical: _CanonicalDistribution,
    kwargs: Mapping[str, Any],
) -> _DType:
    leaves = [
        jnp.asarray(value)
        for value in (
            *canonical.masses,
            *canonical.durations,
            *jax.tree_util.tree_leaves(kwargs),
        )
    ]
    float_leaves = [leaf for leaf in leaves if jnp.issubdtype(leaf.dtype, jnp.inexact)]
    if not float_leaves:
        return cast(_DType, jnp.asarray(0.0).dtype)
    return cast(_DType, jnp.result_type(*float_leaves))


def _broadcast_batch(value: ArrayLike, batch_size: int) -> jnp.ndarray:
    arr = jnp.asarray(value)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (batch_size,))
    if arr.ndim == 1 and arr.shape[0] == batch_size:
        return arr
    raise ValueError("Expected a scalar or (batch,) array.")


def _validate_positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer.")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _validate_duration_limit(name: str, value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative Python scalar or None.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return result


def _duration_width(limit: float | None, steps_per_unit: int, n_steps: int) -> int:
    if limit is None or limit >= n_steps / steps_per_unit:
        return n_steps
    scaled = limit * steps_per_unit
    nearest = round(scaled)
    if math.isclose(scaled, nearest, rel_tol=0.0, abs_tol=1e-10):
        scaled = float(nearest)
    return min(n_steps, math.floor(scaled) + 1)


def _canonicalize_initial(
    initial: str | ArrayLike | InitialDistribution,
    initial_duration: ArrayLike,
) -> InitialDistribution:
    if isinstance(initial, InitialDistribution):
        try:
            has_nonzero_duration = bool(jnp.any(jnp.asarray(initial_duration) != 0.0))
        except Exception:
            has_nonzero_duration = initial_duration != 0.0
        if has_nonzero_duration:
            raise ValueError(
                "initial_duration is invalid when initial is an InitialDistribution."
            )
        return initial
    if isinstance(initial, str):
        return InitialDistribution.at(initial, duration=initial_duration)
    return InitialDistribution.per_individual(
        states=initial,
        duration=initial_duration,
        initial_states=None,
    )


def seed_point_mass(
    mass: ArrayLike,
    duration: ArrayLike,
    batch_size: int,
    dtype: _DType,
) -> _PointMass:
    return _PointMass(
        value=_broadcast_batch(mass, batch_size).astype(dtype),
        d_0=_broadcast_batch(duration, batch_size).astype(dtype),
    )


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _build_duration_grids(
    horizon: int,
    solver_steps: int,
    width: int,
    probability_duration_limit: float | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    grid = jnp.linspace(0, horizon, solver_steps + 1, endpoint=True)[None, :]
    duration_left = grid[:, :width]
    duration_mid = 0.5 * (duration_left + grid[:, 1 : width + 1])
    if probability_duration_limit is not None:
        tail_grid = jnp.full((1, 1), probability_duration_limit, dtype=grid.dtype)
        duration_left = jnp.concatenate((duration_left, tail_grid), axis=-1)
        duration_mid = jnp.concatenate((duration_mid, tail_grid), axis=-1)
    return duration_left, duration_mid


def _prepare_cashflow_components(
    declaration: CashflowDeclaration | None,
    reachable_states: tuple[str, ...],
    solver_matrix: Sequence[Sequence[Intensity | None]],
    *,
    task_start: int = 0,
) -> CashflowComponentSpecs:
    if declaration is None:
        return ()

    state_index = {state: i for i, state in enumerate(reachable_states)}
    transition_slot = {}
    for source_index, row in enumerate(solver_matrix):
        slot = 0
        for target_index, fn in enumerate(row):
            if fn is not None:
                transition_slot[(source_index, target_index)] = slot
                slot += 1

    # Names select shared computations within this declaration. Callable identity
    # remains in the static records solely to keep JIT cache entries correct.
    task_ids: dict[object, int] = {}

    def bind(
        value: Payment | Scaled,
        context: tuple[object, ...],
        label: str,
    ) -> tuple[Payment, int, Weight | Scalar | None, str]:
        if isinstance(value, Scaled):
            key = (value.core, context)
            core = declaration.cores[value.core]
            weight = _normalise_weight(value.weight)
            if callable(weight):
                weight = IdentityCallable(weight)
            elif weight == 1:
                weight = None
        else:
            key = object()  # Ordinary attachments do not implicitly share.
            core = value
            weight = None
        task_id = task_ids.setdefault(key, task_start + len(task_ids))
        return IdentityCallable(core), task_id, weight, label

    prepared: list[
        StateRateSpec | TransitionLumpSpec | ScheduledEventSpec | DurationEventSpec
    ] = []
    for name, component in declaration.components:
        if isinstance(component, StateRate):
            payments = tuple(
                StatePayment(
                    state_index[state],
                    *bind(fn, ("state_rate", state), f"StateRate({name!r})[{state!r}]"),
                )
                for state, fn in component.payments.items()
                if state in state_index
            )
            prepared.append(StateRateSpec(payments=payments))
        elif isinstance(component, TransitionLump):
            payments = tuple(
                TransitionPayment(
                    state_index[source],
                    transition_slot[(state_index[source], state_index[target])],
                    *bind(
                        fn,
                        ("transition_lump", source, target),
                        f"TransitionLump({name!r})[{(source, target)!r}]",
                    ),
                )
                for (source, target), fn in component.payments.items()
                if source in state_index and target in state_index
            )
            prepared.append(TransitionLumpSpec(payments=payments))
        elif isinstance(component, ScheduledEvent):
            when = IdentityCallable(component.when)
            payments = tuple(
                StatePayment(
                    state_index[state],
                    *bind(
                        fn,
                        ("scheduled_event", state, when),
                        f"ScheduledEvent({name!r})[{state!r}]",
                    ),
                )
                for state, fn in component.payments.items()
                if state in state_index
            )
            prepared.append(ScheduledEventSpec(when=when, payments=payments))
        elif isinstance(component, DurationEvent):  # pyright: ignore[reportUnnecessaryIsInstance]
            targets: list[DurationTargetPayment] = []
            for state, fn in component.payments.items():
                if state not in state_index:
                    continue
                at = component.at_durations[state]
                target = IdentityCallable(at) if callable(at) else cast(Scalar, at)
                targets.append(
                    DurationTargetPayment(
                        state_index[state],
                        target,
                        *bind(
                            fn,
                            ("duration_event", state, target),
                            f"DurationEvent({name!r})[{state!r}]",
                        ),
                    )
                )
            prepared.append(DurationEventSpec(targets=tuple(targets)))
    return tuple(prepared)


# --- Output binding: the canonical query IR to a solver plan ----------------


def _one(t: Any, d: Any) -> float:
    return 1.0


_unit = Pointwise(_one)


@Pointwise
def _duration(t: Any, d: Any) -> Any:
    return d


_KIND_INDEX: dict[type[Any], int] = {
    StateRateSpec: 0,
    TransitionLumpSpec: 1,
    ScheduledEventSpec: 2,
    DurationEventSpec: 3,
}


def _attachments(spec: CashflowComponentSpec) -> tuple[Any, ...]:
    return spec.targets if isinstance(spec, DurationEventSpec) else spec.payments


def _partition(spec: CashflowComponentSpec, state: int) -> CashflowComponentSpec:
    """The attachments of ``spec`` at one source state, keeping task IDs."""
    if isinstance(spec, DurationEventSpec):
        return DurationEventSpec(
            tuple(p for p in spec.targets if p.state_index == state)
        )
    if isinstance(spec, TransitionLumpSpec):
        return TransitionLumpSpec(
            tuple(p for p in spec.payments if p.source_index == state)
        )
    if isinstance(spec, ScheduledEventSpec):
        return spec._replace(
            payments=tuple(p for p in spec.payments if p.state_index == state)
        )
    return StateRateSpec(tuple(p for p in spec.payments if p.state_index == state))


class _Part(NamedTuple):
    """A bound component: a declared one, or its attachments at one state."""

    component: int
    kind: int
    state: int | None
    target: int | None = None


def _sum(parts: Sequence[int]) -> CashflowViewSource:
    return (
        ComponentSource(parts[0])
        if len(parts) == 1
        else ComponentSumSource(tuple(parts))
    )


def _bind_payments(
    components: CashflowComponentSpecs,
    names: tuple[str, ...],
    states: tuple[str, ...],
    rows: tuple[StateRow, ...],
    requests: Sequence[Request],
    explicit: bool,
) -> tuple[CashflowComponentSpecs, list[PreparedCashflowView]]:
    """Retain only selected components and bind one source per output leaf.

    Totals, state and kind groupings of every component use the solver's
    aggregate sources unless ``explicit``: those sum every bound component,
    which would include unit measures. Grouping a selection by state splits
    its components by source state.
    """
    index = {name: i for i, name in enumerate(names)}

    def selected(measure: PaymentMeasure) -> tuple[int, ...]:
        chosen = names if measure.components is None else measure.components
        return tuple(index[name] for name in chosen)

    measures = [cast(PaymentMeasure, r.measure) for r in requests]
    for m in measures:
        for field, values, domain in (
            ("states", m.states, states),
            ("kinds", m.kinds, KINDS),
            ("targets", m.targets, states),
        ):
            if values is not None and (
                type(values) is not tuple
                or not values
                or any(v not in domain for v in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(
                    f"Payment {field} must select distinct names from {domain}."
                )
    used = sorted({i for m in measures for i in selected(m)})
    # A target is meaningful only on a transition lump. Partition by edge
    # only where requested, preserving task IDs across all matching views.
    edge_split: set[int] = set()
    for m in measures:
        axes = m.group_by if isinstance(m.group_by, tuple) else (m.group_by,)
        if m.targets or "target" in axes:
            for i in selected(m):
                kind = KINDS[_KIND_INDEX[type(components[i])]]
                if (
                    not m.targets
                    and (m.kinds is None or kind in m.kinds)
                    and not isinstance(components[i], TransitionLumpSpec)
                ):
                    raise ValueError("Grouping by target requires transition lumps.")
                edge_split.add(i)
    split = {
        i
        for m in measures
        if m.states
        or (m.group_by == "state" and (explicit or m.components is not None or m.kinds))
        or (isinstance(m.group_by, tuple) and "state" in m.group_by)
        for i in selected(m)
    }
    parts: list[CashflowComponentSpec] = []
    labels: list[_Part] = []

    def matches(m: PaymentMeasure, part: _Part) -> bool:
        return (
            (m.kinds is None or KINDS[part.kind] in m.kinds)
            and (
                m.states is None
                or (part.state is not None and states[part.state] in m.states)
            )
            and (
                m.targets is None
                or (part.target is not None and states[part.target] in m.targets)
            )
        )

    def add(part: CashflowComponentSpec, label: _Part) -> None:
        if any(label.component in selected(m) and matches(m, label) for m in measures):
            parts.append(part)
            labels.append(label)

    for i in used:
        spec = components[i]
        kind = _KIND_INDEX[type(spec)]
        if i in edge_split and isinstance(spec, TransitionLumpSpec):
            for a in spec.payments:
                target = rows[a.source_index].targets[a.hazard_slot]
                add(TransitionLumpSpec((a,)), _Part(i, kind, a.source_index, target))
            continue
        for state in range(len(states)) if i in split else (None,):
            part = spec if state is None else _partition(spec, state)
            if state is None or _attachments(part):
                add(part, _Part(i, kind, state))

    views: list[PreparedCashflowView] = []
    for request, measure in zip(requests, measures, strict=True):
        chosen = selected(measure)
        group = measure.group_by
        keys: tuple[str, ...]
        joint: tuple[tuple[str, ...], ...] = ()
        aggregate = (
            not explicit
            and measure.components is None
            and not (measure.states or measure.kinds or measure.targets)
        )
        members = [
            (p, x)
            for p, x in enumerate(labels)
            if x.component in chosen and matches(measure, x)
        ]
        if aggregate and group is None:
            keys, sources = (request.name,), (TotalSource(),)
        elif aggregate and group == "state":
            keys = states
            sources = tuple(StateSource(s) for s in range(len(states)))
        elif aggregate and group == "kind":
            keys = KINDS
            sources = tuple(KindSource(k) for k in range(len(KINDS)))
        elif group is None:
            keys = (request.name,)
            sources = (
                _sum([p for i in chosen for p, x in members if x.component == i]),
            )
        else:
            axes = group if isinstance(group, tuple) else (group,)
            domains = {
                "component": tuple(names[i] for i in sorted(chosen)),
                "state": states,
                "target": states,
                "kind": KINDS,
            }
            coordinates = tuple(product(*(domains[a] for a in axes)))
            if isinstance(group, tuple):
                joint = coordinates
                keys = tuple(map(str, range(len(joint))))
            else:
                keys = domains[group]
            buckets: dict[tuple[str, ...], list[int]] = {c: [] for c in coordinates}
            for p, x in members:
                values = {
                    "component": names[x.component],
                    "kind": KINDS[x.kind],
                }
                if x.state is not None:
                    values["state"] = states[x.state]
                if x.target is not None:
                    values["target"] = states[x.target]
                buckets[tuple(values[a] for a in axes)].append(p)
            sources = tuple(
                _sum(g) if group == "component" else ComponentSumSource(tuple(g))
                for g in buckets.values()
            )
        views.append(
            PreparedCashflowView(
                name=request.name,
                terminal=isinstance(request.evaluation, Terminal),
                weight=measure.weight,
                sources=sources,
                leaf_names=keys,
                output="single" if group is None else "mapping",
                joint_keys=joint,
            )
        )
    return tuple(parts), views


def _bind_measures(
    plan: SolverPlan,
    state_space: StateSpace,
    components: CashflowComponentSpecs,
    requests: Sequence[Request],
) -> tuple[CashflowComponentSpecs, list[PreparedCashflowView]]:
    """Append one unit payment per distinct state or edge, in its own namespace.

    Payment sources never refer to these components, so payment totals can
    never include a count or exposure.
    """
    # One unit component per distinct state or edge, shared by its requests.
    slots: list[int] = []
    keys: dict[object, int] = {}
    units: dict[str, CashflowComponent] = {}
    for request in requests:
        measure = request.measure
        assert isinstance(measure, (CountMeasure, ExposureMeasure))
        if measure.duration_weighted and (
            plan.config.width < plan.config.n_steps
            or plan.config.payment_limit is not None
        ):
            raise ValueError(
                "Duration-weighted measures require an uncompressed grid "
                "and no payment duration limit."
            )
        core = measure.weight
        if core is None:
            core = _duration if measure.duration_weighted else _unit
        if isinstance(measure, CountMeasure):
            key, unit = (
                (measure.edge, measure.duration_weighted, measure.weight),
                TransitionLump({measure.edge: core}),
            )
        else:
            key, unit = (
                (measure.state, measure.duration_weighted, measure.weight),
                StateRate({measure.state: core}),
            )
        if key not in keys:
            keys[key] = len(units)
            units[request.name] = unit
        slots.append(len(components) + keys[key])
    declaration = state_space.cashflows(units)
    # Pruning can leave holes in the task numbering; start after the last.
    last = max(
        (a.task_id for spec in components for a in _attachments(spec)), default=-1
    )
    bound = _prepare_cashflow_components(
        declaration,
        plan.reduced.reachable_states,
        plan.reduced.solver_matrix,
        task_start=last + 1,
    )
    views = [
        PreparedCashflowView(
            name=request.name,
            terminal=isinstance(request.evaluation, Terminal),
            weight=None,
            sources=(ComponentSource(slot),),
            leaf_names=(request.name,),
            output="single",
        )
        for request, slot in zip(requests, slots, strict=True)
    ]
    return components + bound, views


def _bind_occupancy(
    plan: SolverPlan, query: LogicalQuery, steps_per_unit: int
) -> SolverPlan:
    """Bind one or more snapshot schedules on a common base interval."""
    steps = plan.config.n_steps
    snapshots: list[OccupancySnapshot] = []
    for request in query.occupancy:
        path = () if query.single else (request.name,)
        measure = cast(OccupancyMeasure, request.measure)
        minimum = measure.minimum_steps
        if plan.config.width < steps and measure.duration_weighted:
            raise ValueError(
                "Duration-weighted occupancy requires an uncompressed duration grid."
            )
        if type(minimum) is not int or minimum < 0:
            raise ValueError("minimum_steps must be a nonnegative integer.")
        if plan.config.width < steps and minimum >= plan.config.width:
            raise ValueError(
                "Duration threshold lies beyond the compressed tail cutoff."
            )
        every = cast(Snapshot, request.evaluation).every
        if every is None:
            every = plan.record_every
        else:
            every = _validate_positive_integer("every", every)
            if steps % every:
                raise ValueError("every must divide the step count.")
        snapshots.append(
            OccupancySnapshot(path, minimum, every, measure.duration_weighted)
        )
    if (
        query.single
        and snapshots[0].stride == plan.record_every
        and not snapshots[0].duration_weighted
    ):
        # One schedule on the recording grid keeps the plain reductions.
        if snapshots[0].minimum == 0:
            return plan
        reducer = DurationOccupancy(snapshots[0].minimum, steps_per_unit)
        return plan._replace(probability=reducer, output=DurationOccupancy)
    base = math.gcd(*(r.stride for r in snapshots))
    occupancy = OccupancySet(
        tuple(r._replace(stride=r.stride // base) for r in snapshots),
        steps_per_unit,
    )
    return plan._replace(record_every=base, probability=occupancy, output=OccupancySet)


def _bind_parts(
    plan: SolverPlan, query: LogicalQuery, parts: Mapping[str, Part]
) -> SolverPlan:
    """Bind a layout of numerical state components with its reference reducer.

    A layout equal to a built-in probability output, names included, uses
    that output's reducer. Other named layouts combine the single-part
    reducers. Either way the bound parts give every other engine the same
    leaves. Engines write one of continuous mass or cells per solve, and
    whole-state occupancy has its own path, so layouts hold ``state`` alone
    and at most one of ``continuous`` and ``cells``.
    """
    layout = tuple(parts.items())
    output: type[Any] | None = None
    for candidate, legacy in LEGACY_PARTS.items():
        if legacy == layout:
            output = candidate
            break
    kinds = [part for _, part in layout]
    if output is None and (
        "state" in kinds
        or len(set(kinds)) != len(kinds)
        or {"continuous", "cells"} <= set(kinds)
    ):
        raise ValueError(
            "Occupancy parts must be distinct, keep 'state' alone and include "
            "at most one of 'continuous' and 'cells'."
        )
    for request in query.occupancy:
        measure = cast(OccupancyMeasure, request.measure)
        if (
            measure.duration_weighted
            or measure.minimum_steps
            or cast(Snapshot, request.evaluation).every
        ):
            raise ValueError(
                "Occupancy parts cannot take a minimum duration, weight or schedule."
            )
    bound = tuple(((name,) if name else (), part) for name, part in layout)
    states = plan.reduced.reachable_states
    if output is None:
        return plan._replace(
            probability=PartLayout(
                tuple(
                    (name, resolve_callback(PART_OUTPUTS[part](), states))
                    for name, part in layout
                )
            ),
            output=PartLayout,
            parts=bound,
        )
    if output is Full and plan.config.probability_limit is None:
        # Without compression there is no tail to report.
        bound = tuple(item for item in bound if item[1] != "tail")
    return plan._replace(
        probability=resolve_callback(cast(ProbabilityOutput, output()), states),
        output=output,
        parts=bound,
    )


def bind_outputs(
    plan: SolverPlan,
    query: LogicalQuery,
    declaration: CashflowDeclaration | None,
    state_space: StateSpace,
    points: tuple[str, ...],
    steps_per_unit: int,
) -> SolverPlan:
    """The only binder from the canonical query IR to a solver plan.

    ``plan`` holds the dynamics and every declared component; this selects
    the probability reduction, snapshot schedules, components and views.
    """
    states = plan.reduced.reachable_states
    # Streams without their own interval follow the requested record_every
    # even when several occupancy schedules lower the base snapshot interval.
    requested = plan.record_every
    parts: dict[str, Part] = {
        r.name: cast(OccupancyMeasure, r.measure).part for r in query.occupancy
    }
    if any(part != "state" for part in parts.values()):
        plan = _bind_parts(plan, query, parts)
    elif query.occupancy:
        plan = plan._replace(
            probability=resolve_callback(StateProbability(), states),
            output=StateProbability,
        )
        plan = _bind_occupancy(plan, query, steps_per_unit)
    else:
        plan = plan._replace(
            probability=resolve_callback(query.probability, states),
            output=None if query.probability is None else type(query.probability),
        )
    if query.checkpoint_every is not None:
        every = _validate_positive_integer("checkpoint_every", query.checkpoint_every)
        reducer = plan.probability
        if not isinstance(reducer, OccupancySet):
            raise ValueError("checkpoint_every requires several occupancy schedules.")
        if every % plan.record_every or plan.config.n_steps % every:
            raise ValueError(
                "checkpoint_every must be a multiple of the snapshot base "
                "and divide the step count."
            )
        plan = plan._replace(
            probability=reducer._replace(group=every // plan.record_every)
        )

    payments = [r for r in query.flows if isinstance(r.measure, PaymentMeasure)]
    measures = query.measures
    if payments and declaration is None:
        raise ValueError("Payment queries require cashflows.")
    components, views = _bind_payments(
        plan.components,
        declaration.names if declaration is not None else (),
        states,
        plan.rows,
        payments,
        explicit=bool(measures),
    )
    if measures:
        components, more = _bind_measures(plan, state_space, components, measures)
        views.extend(more)
    requests = {r.name: r for r in query.flows}
    for i, view in enumerate(views):
        evaluation = requests[view.name].evaluation
        if isinstance(evaluation, Terminal):
            continue
        every = cast(Interval, evaluation).every
        if every is None:
            every = requested
        else:
            every = _validate_positive_integer("every", every)
            if plan.config.n_steps % every:
                raise ValueError(
                    "every requires an interval and must divide the step count."
                )
        views[i] = view._replace(
            every=None if every == plan.record_every else every,
            cumulative=cast(Interval, evaluation).cumulative,
        )
    return plan._replace(
        has_cashflows=query.cashflows or bool(query.flows),
        components=components,
        views=tuple(views),
        rows=_state_rows(plan.reduced, points, components),
    ).prune_fields()


def _check_topology(declared: StateSpace, model: StateSpace) -> None:
    """Accept cashflows declared on the model's topology or an equal one.

    Binding resolves states and transitions by name, and declaration
    validated every name against ``declared``. An equal topology has the
    same states in the same order and the same transitions.
    """
    if declared is model:
        return
    if declared.states != model.states:
        raise ValueError(
            "cashflows must be declared on the model's topology: states "
            f"{declared.states} differ from {model.states}."
        )
    if declared.transitions != model.transitions:
        missing = sorted(declared.transitions ^ model.transitions)
        raise ValueError(
            "cashflows must be declared on the model's topology: transitions "
            f"differ at {missing[0]}."
        )


def prepare_solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    probability: None | ProbabilityOutput | CallbackFn = StateProbability(),
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    *,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    query: LogicalQuery | None = None,
    **kwargs: Any,
) -> tuple[SolverPlan, _SolveInputs, Placement]:
    """Bind a solve. ``query`` replaces ``probability`` and ``cashflow_views``."""
    if "freeze_initial" in kwargs:
        raise TypeError("solve() got an unexpected keyword argument 'freeze_initial'")
    if "callback" in kwargs:
        raise TypeError("solve() got an unexpected keyword argument 'callback'")

    reserved = {"initial", "initial_duration"}
    overlap = reserved.intersection(kwargs)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise ValueError(f"Reserved covariate names are not allowed: {names}")

    intensity_duration_limit = _validate_duration_limit(
        "intensity_duration_limit",
        intensity_duration_limit,
    )
    payment_duration_limit = _validate_duration_limit(
        "payment_duration_limit",
        payment_duration_limit,
    )
    probability_duration_limit = _validate_duration_limit(
        "probability_duration_limit",
        probability_duration_limit,
    )
    horizon = _validate_positive_integer("horizon", horizon)
    steps_per_unit = _validate_positive_integer("steps_per_unit", steps_per_unit)
    solver_steps = steps_per_unit * horizon
    record_every = _validate_positive_integer("record_every", record_every)
    if solver_steps % record_every != 0:
        raise ValueError(
            "record_every must be a positive integer dividing horizon * steps_per_unit."
        )

    if cashflow_views is not None and cashflows is None:
        raise ValueError("cashflow_views requires cashflows.")
    if cashflows is not None and not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
        cashflows, CashflowDeclaration
    ):
        raise TypeError("cashflows must be a CashflowDeclaration or None.")
    if cashflows is not None:
        _check_topology(cashflows.state_space, model.state_space)
    if query is None:
        # Report invalid views before evaluating fields or reducing the model.
        query = from_legacy(
            probability,
            validate_cashflow_views(cashflows, cashflow_views)
            if cashflows is not None
            else None,
        )

    kwargs, shared = split_shared(kwargs)
    field_graph = FieldGraph.build(
        model.derived,
        cashflows.derived if cashflows is not None else None,
        derived,
        kwargs,
        shared,
    )

    initial_distribution = _canonicalize_initial(initial, initial_duration)
    model_states = model.state_space.states
    initial_distribution.validate_for_model(model_states)
    canonical = initial_distribution.canonicalize(model_states)

    reduced = model.reduce(canonical.states)
    solver_matrix = reduced.solver_matrix
    width = _duration_width(probability_duration_limit, steps_per_unit, solver_steps)
    duration_left, duration_mid = cast(
        tuple[jnp.ndarray, jnp.ndarray],
        _build_duration_grids(horizon, solver_steps, width, probability_duration_limit),
    )
    step_size = 1 / steps_per_unit
    prepared_cashflow_components = _prepare_cashflow_components(
        cashflows,
        reduced.reachable_states,
        solver_matrix,
    )
    rows = _state_rows(reduced, canonical.states, prepared_cashflow_components)
    duration_config = DurationGrid(
        solver_steps,
        width,
        intensity_duration_limit,
        payment_duration_limit,
        probability_duration_limit,
    )

    distribution_batch = canonical.batch_size
    intensity_kwargs = {
        name: as_field_value(value, name) for name, value in kwargs.items()
    }
    covariate_batch = _get_covariate_batch_size(
        {n: v for n, v in intensity_kwargs.items() if n not in shared}
    )
    if (
        distribution_batch is not None
        and covariate_batch is not None
        and distribution_batch != covariate_batch
    ):
        raise ValueError(
            "InitialDistribution batch size must match covariate batch size."
        )

    batch_size = distribution_batch
    if batch_size is None:
        batch_size = covariate_batch
    if batch_size is None:
        batch_size = 1
    value_dtype = _solver_value_dtype(canonical, intensity_kwargs)

    plan = SolverPlan(
        reduced,
        step_size,
        record_every,
        resolve_callback(None, ()),
        None,
        False,
        prepared_cashflow_components,
        (),
        duration_config,
        field_graph,
        rows,
    )
    return (
        bind_outputs(
            plan,
            query,
            cashflows,
            model.state_space,
            canonical.states,
            steps_per_unit,
        ),
        _SolveInputs(
            canonical,
            batch_size,
            value_dtype,
            duration_mid,
            duration_left,
            intensity_kwargs,
        ),
        Placement(_resolve_devices(devices)),
    )

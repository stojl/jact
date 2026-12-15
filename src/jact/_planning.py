# pyright: strict, reportMissingImports=false, reportUnknownMemberType=false, reportUntypedFunctionDecorator=false, reportPrivateUsage=false
"""Bind solve arguments to immutable numerical decisions and runtime operands."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from numbers import Integral
from typing import Any, Literal, NamedTuple, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np

from ._cashflow_ir import (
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
from ._local import split_shared
from ._physical import Placement, _resolve_devices
from ._sampling import GridSamples, SamplingPlan
from .cashflows import (
    ByKind,
    ByState,
    CashflowDeclaration,
    CashflowView,
    DurationEvent,
    Group,
    Raw,
    Scalar,
    Scaled,
    ScheduledEvent,
    StateRate,
    Total,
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
    MarginalComponents,
    PointMass,
    ProbabilityOutput,
    StateCarry,
    StateProbability,
    Tail,
    _PointMass,
    resolve_callback,
)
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

    def __call__(
        self, state: tuple[StateCarry, ...], step: int | jnp.ndarray = 0
    ) -> jnp.ndarray:
        values: list[jnp.ndarray] = []
        for carry in state:
            mass = jnp.sum(carry.density[:, self.minimum :], axis=-1)
            # Binding rejects thresholds inside the compressed tail.
            if carry.tail is not None:
                mass += carry.tail.mass
            point = carry.point_mass
            if point is not None:
                remaining = jnp.asarray(self.minimum - step, dtype=point.d_0.dtype)
                threshold = remaining / self.steps_per_unit
                mass += jnp.where(point.d_0 >= threshold, point.value, 0)
            values.append(mass)
        return jnp.stack(values, axis=-1)


class OccupancySnapshot(NamedTuple):
    """One occupancy request recorded every ``stride`` base snapshots.

    An empty path stores the single unnamed vector. A zero minimum uses the
    ordinary state probability reduction and keeps marginal storage.
    """

    path: tuple[str, ...]
    minimum: int
    stride: int


class OccupancySet(NamedTuple):
    """Occupancy requests sharing a base snapshot interval and one solve.

    The reference scan reduces each request at every base boundary and keeps
    every ``stride``-th snapshot afterwards. Reverse mode then saves no output
    buffer in the scan carry. Pallas writes each request on its own schedule.
    """

    requests: tuple[OccupancySnapshot, ...]
    steps_per_unit: int
    # Base blocks per reverse-mode checkpoint in the reference scan.
    group: int = 1

    def reducer(self, request: OccupancySnapshot) -> DurationOccupancy | None:
        """The duration restriction, or None for ordinary state probability."""
        if request.minimum:
            return DurationOccupancy(request.minimum, self.steps_per_unit)
        return None

    def __call__(
        self, state: tuple[StateCarry, ...], step: int | jnp.ndarray = 0
    ) -> dict[tuple[str, ...], jnp.ndarray]:
        unrestricted = resolve_callback(StateProbability(), ())
        values: dict[tuple[str, ...], jnp.ndarray] = {}
        for request in self.requests:
            reducer = self.reducer(request)
            values[request.path] = (
                unrestricted(state) if reducer is None else reducer(state, step)
            )
        return values

    def select(self, history: dict[tuple[str, ...], jnp.ndarray]) -> Any:
        """Keep each request's boundaries, including time zero."""
        values = {r.path: history[r.path][:: r.stride] for r in self.requests}
        if values.keys() == {()}:
            return values[()]
        return {path[0]: value for path, value in values.items()}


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
        if self.output is DensityProbability:
            return (snapshot("continuous_mass"),)
        if self.output is Density:
            return (snapshot("density"),)
        if self.output not in (Full, MarginalComponents, PointMass, Tail):
            return None
        requests: list[OutputRequirement] = []
        if self.output in (Full, MarginalComponents):
            requests.append(
                snapshot(
                    "density" if self.output is Full else "continuous_mass",
                    ("density",),
                )
            )
        if self.output is not Tail:
            prefix = () if self.output is PointMass else ("point_mass",)
            requests.extend(
                snapshot(PointSource(i), (*prefix, self.reduced.reachable_states[i]))
                for i, row in enumerate(self.rows)
                if row.point_index is not None
            )
        if self.output is Tail or (
            self.output is Full and self.config.probability_limit is not None
        ):
            prefix = () if self.output is Tail else ("tail",)
            requests.append(snapshot("tail_mass", (*prefix, "mass")))
            requests.append(snapshot("tail_duration", (*prefix, "duration")))
        return tuple(requests)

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

    def bind_payments(self, points: tuple[str, ...]) -> SolverPlan:
        """Retain component positions for Raw and Group after declaration validation."""
        selected: set[int] = set()
        for request in self.cashflow_requirements() or ():
            source = request.source
            if isinstance(source, ComponentSource):
                selected.add(source.component_index)
            elif isinstance(source, ComponentSumSource):
                selected.update(source.component_indices)
            else:
                # Total, ByState and ByKind include all components.
                return self
        if len(selected) == len(self.components):
            return self
        # An empty rate contributes zero and carries no event clock or task.
        components = tuple(
            component if i in selected else StateRateSpec(())
            for i, component in enumerate(self.components)
        )
        return self._replace(
            components=components, rows=_state_rows(self.reduced, points, components)
        )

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


def prepare_cashflow_views(
    declaration: CashflowDeclaration,
    views: Mapping[str, CashflowView] | None,
    reachable_states: tuple[str, ...],
) -> PreparedCashflowViews:
    frozen_views = validate_cashflow_views(declaration, views)
    return _bind_views(declaration, frozen_views, reachable_states)


def _bind_views(
    declaration: CashflowDeclaration,
    frozen_views: tuple[tuple[str, CashflowView], ...],
    reachable_states: tuple[str, ...],
) -> PreparedCashflowViews:
    component_index = {
        name: i for i, (name, _component) in enumerate(declaration.components)
    }
    prepared: list[PreparedCashflowView] = []
    for view_name, view in frozen_views:
        # validate_cashflow_views normalizes scalar arrays and rejects all
        # remaining non-callable ArrayLike weights.
        weight = cast(Weight | Scalar | None, view.weight)
        if isinstance(view, Raw):
            if view.name is None:
                leaf_names = declaration.names
                sources = tuple(
                    ComponentSource(component_index[name]) for name in leaf_names
                )
                output = "mapping"
            else:
                leaf_names = (view.name,)
                sources = (ComponentSource(component_index[view.name]),)
                output = "single"
        elif isinstance(view, Group):
            leaf_names = (view_name,)
            sources = (
                ComponentSumSource(
                    tuple(component_index[member] for member in view.members)
                ),
            )
            output = "single"
        elif isinstance(view, Total):
            leaf_names = (view_name,)
            sources = (TotalSource(),)
            output = "single"
        elif isinstance(view, ByState):
            leaf_names = reachable_states
            sources = tuple(
                StateSource(index) for index, _state in enumerate(reachable_states)
            )
            output = "mapping"
        elif isinstance(view, ByKind):  # pyright: ignore[reportUnnecessaryIsInstance]
            leaf_names = (
                "state_rate",
                "transition_lump",
                "scheduled_event",
                "duration_event",
            )
            sources = tuple(KindSource(index) for index in range(4))
            output = "mapping"
        else:  # pragma: no cover - validated by validate_cashflow_views
            raise TypeError(f"Unsupported cashflow view: {type(view)}.")
        prepared.append(
            PreparedCashflowView(
                name=view_name,
                terminal=view.terminal,
                weight=weight,
                sources=sources,
                leaf_names=tuple(leaf_names),
                output=output,
            )
        )
    return tuple(prepared)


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
    **kwargs: Any,
) -> tuple[SolverPlan, _SolveInputs, Placement]:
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
    if cashflows is not None and cashflows.state_space is not model.state_space:
        raise ValueError("cashflows must be declared from model.state_space.")
    if cashflows is not None:
        # Report invalid views before evaluating fields or reducing the model.
        # ByState sources are bound to reachable-state indices after reduction.
        frozen_views = validate_cashflow_views(cashflows, cashflow_views)
    else:
        frozen_views = ()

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
    prob_callback = resolve_callback(probability, reduced.reachable_states)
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
    prepared_cashflow_views = (
        _bind_views(cashflows, frozen_views, reduced.reachable_states)
        if cashflows is not None
        else ()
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
        prob_callback,
        type(probability) if probability is not None else None,
        cashflows is not None,
        prepared_cashflow_components,
        prepared_cashflow_views,
        duration_config,
        field_graph,
        rows,
    )
    return (
        plan.bind_payments(canonical.states).prune_fields(),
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

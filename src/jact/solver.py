# pyright: strict, reportMissingImports=false, reportUnknownMemberType=false, reportUntypedFunctionDecorator=false, reportPrivateUsage=false
"""Semi-Markov solver with midpoint quadrature."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, NamedTuple, Protocol, TypeAlias, TypeVar, cast, overload

import jax
import jax.numpy as jnp
import numpy as np

from ._cashflow_ir import (
    CashflowComponentSpecs,
    CashflowStreamValues,
    CashflowViewSource,
    CashflowViewValues,
    ComponentSource,
    ComponentSumSource,
    DurationEventSpec,
    FormattedCashflows,
    FormattedCashflowValue,
    IdentityCallable,
    KindSource,
    PreparedCashflowViews,
    ResolvedDurationEvent,
    ResolvedDurationEvents,
    ResolvedDurationTarget,
    ResolvedScheduledEvent,
    ResolvedScheduledEvents,
    ScheduledEventSpec,
    StatePayment,
    StateRateSpec,
    StateSource,
    StepAggregation,
    TransitionLumpSpec,
    TransitionPayment,
)
from ._derived import FieldGraph, FieldRuntime
from ._local import shared_leaf_mask
from ._physical import Placement, _DurationConfig, _local_devices, scan_config
from ._planning import (
    DurationOccupancy,
    OccupancySet,
    SolverPlan,
    StateRow,
    _SolveInputs,
    payment_samples,
    prepare_solve,
    seed_point_mass,
)
from ._pointwise import PreparedRate
from ._sampling import Context, GridSamples, Phase, SamplingPlan
from ._tracing import transformed
from .cashflows import (
    CashflowDeclaration,
    CashflowView,
    Scalar,
)
from .initial_distribution import InitialDistribution, _CanonicalDistribution
from .model import Model, _GroupedSlice
from .probability import (
    CallbackFn,
    ComponentsResult,
    Density,
    DensityProbability,
    Full,
    MarginalComponents,
    PointMass,
    PointMassResult,
    ProbabilityOutput,
    StateCarry,
    StateProbability,
    Tail,
    TailResult,
    _PointMass,
    _TailProbability,
)
from .result import ModelResult
from .typing import ArrayLike, Derived, Intensity, Weight

__all__ = ["solve"]

_KIND_STATE_RATE = 0
_KIND_TRANSITION_LUMP = 1
_KIND_SCHEDULED_EVENT = 2
_KIND_DURATION_EVENT = 3
_MARGINAL_MASS_WIDTH = 2

_ProbabilityTree: TypeAlias = Any
_DType: TypeAlias = np.dtype[np.generic]
_PyTreeT = TypeVar("_PyTreeT")


class _CovariateTreeDef(Protocol):
    def unflatten(self, leaves: tuple[jnp.ndarray, ...], /) -> dict[str, Any]: ...


def _grid_output_key(
    fn: Intensity, grid: GridSamples
) -> tuple[IdentityCallable, Context]:
    identity = fn if isinstance(fn, IdentityCallable) else IdentityCallable(fn)
    return identity, grid.context


def _evaluate_grid(
    fn: Intensity,
    t: jnp.ndarray,
    grid: GridSamples,
    kwargs: FieldRuntime,
    batch_size: int,
    label: str,
    *,
    uniform: bool = False,
) -> jnp.ndarray:
    width = grid.durations.shape[-1]
    values = kwargs.grid_outputs.get(_grid_output_key(fn, grid))
    if values is None:
        values = kwargs.evaluate(fn, grid.context, t, grid.durations)
    if uniform:
        # Validate explicit broadcasts against the original width before
        # selecting a column. Keep implicit broadcasts narrow throughout.
        shape = jnp.shape(values)
        if shape and shape[-1] != 1:
            return _broadcast_grid_output(values, (batch_size, width), label)[:, :1]
        return _broadcast_grid_output(values, (batch_size, 1), label)
    values = _broadcast_grid_output(values, (batch_size, width), label)
    return grid.expand(values)


class _RowHazards(NamedTuple):
    """Per-source-state hazards shared between the advance and cashflow steps."""

    density_hazards: tuple[tuple[int, jnp.ndarray], ...]
    point_hazards: tuple[tuple[int, jnp.ndarray], ...]
    density_transfer_factor: jnp.ndarray
    point_transfer_factor: jnp.ndarray
    density_midpoint_factor: jnp.ndarray
    density_total: jnp.ndarray
    point_total: jnp.ndarray


class _SameStepTransfers(NamedTuple):
    """Mass transferred inside one step and settled for reuse."""

    survived_inflow: tuple[jnp.ndarray, ...]
    chained_by_source: tuple[tuple[jnp.ndarray, ...], ...]
    next_inflow_zero: tuple[jnp.ndarray, ...]
    next_inflow_one: tuple[jnp.ndarray, ...]


class _SolverResult(NamedTuple):
    """Fixed internal solver output; callback leaves remain deliberately dynamic."""

    probability: _ProbabilityTree
    cashflow_streams: CashflowStreamValues | None
    cashflow_terminal: CashflowViewValues | None


def _state_densities(state: tuple[StateCarry, ...]) -> tuple[jnp.ndarray, ...]:
    # Treat the fixed tail as the final cell during survival and transfers.
    # Only the regular cells shift; the final cell accumulates survivors.
    return tuple(
        carry.density
        if carry.tail is None
        else jnp.concatenate((carry.density, carry.tail.mass[:, None]), axis=-1)
        for carry in state
    )


def _restore_state(
    densities: tuple[jnp.ndarray, ...],
    points: tuple[_PointMass | None, ...],
    config: _DurationConfig,
) -> tuple[StateCarry, ...]:
    state: list[StateCarry] = []
    for i, point_mass in enumerate(points):
        density = densities[i]
        tail = None
        if config.probability_limit is not None and i not in config.fixed_states:
            tail = _TailProbability(
                mass=density[:, -1],
                duration=jnp.full_like(density[:, -1], config.probability_limit),
            )
            density = density[:, :-1]
        state.append(StateCarry(density=density, point_mass=point_mass, tail=tail))
    return tuple(state)


def _broadcast_grid_output(
    value: ArrayLike,
    target_shape: tuple[int, int],
    label: str,
) -> jnp.ndarray:
    arr = jnp.asarray(value)
    try:
        return jnp.broadcast_to(arr, target_shape)
    except ValueError as exc:
        raise ValueError(
            f"{label} with shape {arr.shape} cannot broadcast to {target_shape}."
        ) from exc


def _broadcast_vector_output(
    value: ArrayLike,
    target_shape: tuple[int, ...],
    label: str,
) -> jnp.ndarray:
    arr = jnp.asarray(value)
    try:
        return jnp.broadcast_to(arr, target_shape)
    except ValueError as exc:
        raise ValueError(
            f"{label} with shape {arr.shape} cannot broadcast to {target_shape}."
        ) from exc


def _broadcast_point_output(
    value: ArrayLike,
    batch_size: int,
    label: str,
) -> jnp.ndarray:
    arr = jnp.asarray(value)
    if arr.ndim == 2 and arr.shape == (batch_size, 1):
        arr = arr[:, 0]
    try:
        return _broadcast_vector_output(arr, (batch_size,), label)
    except ValueError:
        return _broadcast_grid_output(arr, (batch_size, 1), label)[:, 0]


def _evaluate_intensity_at_point(
    fn: Intensity,
    t: jnp.ndarray,
    d_per_individual: jnp.ndarray,
    intensity_kwargs: FieldRuntime,
    context: Context,
    threshold_value: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate individual durations, reusing an available threshold sample."""
    d = context.clamp(d_per_individual)

    def evaluate() -> jnp.ndarray:
        values = intensity_kwargs.evaluate(fn, context, t, d[:, None])
        return _broadcast_point_output(values, d.shape[0], "Point callable output")

    if context.limit is None or threshold_value is None:
        return evaluate()
    older = d_per_individual >= context.limit
    # Fields and grouped slices share traced expressions across consumers.
    # Never cache a tracer created inside a conditional branch.
    if intensity_kwargs.graph.nodes or isinstance(fn, _GroupedSlice):
        return jnp.where(older, threshold_value, evaluate())
    return cast(
        jnp.ndarray,
        jax.lax.cond(
            jnp.all(older),
            lambda: threshold_value,
            lambda: jnp.where(older, threshold_value, evaluate()),
        ),
    )


def _transfer_factor(total_hazard: jnp.ndarray) -> jnp.ndarray:
    transfer_mass = -jnp.expm1(-total_hazard)
    safe_total = jnp.where(total_hazard > 0, total_hazard, 1.0)
    transfer_factor = transfer_mass / safe_total
    return jnp.where(total_hazard > 0, transfer_factor, 1.0)


def _advance_density(
    density: jnp.ndarray,
    total_hazard: jnp.ndarray,
    inflow_zero: jnp.ndarray,
    inflow_one: jnp.ndarray,
) -> jnp.ndarray:
    survived = _survive_density(density, total_hazard)
    if density.shape[-1] == 1:
        return (survived + inflow_zero[:, None] + inflow_one[:, None]).astype(
            density.dtype
        )

    # The final cell retains its own survivors and receives the preceding
    # cell. On a two-cell grid it also receives the second inflow.
    last = (survived[:, -1:] + survived[:, -2:-1]).astype(density.dtype)
    if density.shape[-1] == 2:
        return jnp.concatenate((inflow_zero[:, None], last + inflow_one[:, None]), -1)
    shifted = survived[:, :-2].astype(density.dtype)
    return jnp.concatenate(
        (
            inflow_zero[:, None],
            shifted[:, :1] + inflow_one[:, None],
            shifted[:, 1:],
            last,
        ),
        axis=-1,
    )


def _split_midpoint_inflow(
    inflow: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    half = 0.5 * inflow
    return half, inflow - half


def _survive_density(density: jnp.ndarray, hazard: jnp.ndarray) -> jnp.ndarray:
    survived = density + density * jnp.expm1(-hazard)
    # Retain the derivative from the nonnegative side at zero mass.
    return jnp.where(survived >= 0, survived, jnp.zeros_like(density))


def _add_inflow(
    total: jnp.ndarray, residual: jnp.ndarray, inflow: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    # Retain the rounding residual so small inflows survive long float32 runs.
    corrected = inflow + residual
    next_total = total + corrected
    return next_total, corrected - (next_total - total)


def _accumulate_marginal_mass(
    mass: jnp.ndarray, inflow: jnp.ndarray
) -> jnp.ndarray:
    return jnp.stack(_add_inflow(mass[:, 0], mass[:, 1], inflow), axis=-1)


def _survive_marginal(
    total: jnp.ndarray, residual: jnp.ndarray, hazard: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    decay = jnp.expm1(-hazard)
    loss = total * decay
    survived = total + loss
    # Retain rounding error from subtracting the loss and advance the
    # existing residual with the same hazard as the rest of the mass.
    error = (loss - (survived - total)) + (residual + residual * decay)
    return jnp.where(survived >= 0, survived, 0.), jnp.where(survived >= 0, error, 0.)


def _survive_uniform_mass(mass: jnp.ndarray, hazard: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack(
        _survive_marginal(mass[:, 0], mass[:, 1], hazard[:, 0]), axis=-1
    )


def _incoming_state_indices(row_hazards: tuple[_RowHazards, ...]) -> frozenset[int]:
    return frozenset(
        target_index
        for hz in row_hazards
        for target_index, _hazard in hz.density_hazards
    )


def _zero_leaves(count: int, template: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    return tuple(jnp.zeros_like(template) for _ in range(count))


def _add_leaf(
    leaves: tuple[jnp.ndarray, ...],
    index: int,
    value: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    return tuple(leaf + value if i == index else leaf for i, leaf in enumerate(leaves))


def _add_cashflow_contribution(
    component_total: jnp.ndarray,
    by_state: tuple[jnp.ndarray, ...],
    by_kind: tuple[jnp.ndarray, ...],
    *,
    state_index: int,
    kind: int,
    contribution: jnp.ndarray,
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, ...], tuple[jnp.ndarray, ...]]:
    return (
        component_total + contribution,
        _add_leaf(by_state, state_index, contribution),
        _add_leaf(by_kind, kind, contribution),
    )


def _sum_leaves(values: tuple[jnp.ndarray, ...]) -> jnp.ndarray:
    total = jnp.zeros_like(values[0])
    for value in values:
        total = total + value
    return total


def _scheduled_event_index(
    event_time: jnp.ndarray,
    step_size: float,
) -> jnp.ndarray:
    dtype = cast(_DType, jnp.result_type(event_time, 1.0))
    x = jnp.asarray(event_time, dtype=dtype) / jnp.asarray(step_size, dtype=dtype)
    nearest = jnp.round(x)
    tol = jnp.sqrt(jnp.asarray(jnp.finfo(x.dtype).eps, dtype=x.dtype))
    snapped = jnp.where(jnp.abs(x - nearest) <= tol, nearest, jnp.floor(x))
    return snapped.astype(jnp.int32)


def _duration_event_index(
    at_duration: jnp.ndarray,
    step_size: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    dtype = cast(_DType, jnp.result_type(at_duration, 1.0))
    step = jnp.asarray(step_size, dtype=dtype)
    at_duration_index = _scheduled_event_index(at_duration, step_size)
    effective_at_duration = at_duration_index.astype(dtype) * step
    return at_duration_index, effective_at_duration


def _is_near_grid_zero(
    value: jnp.ndarray,
    step_size: float,
) -> jnp.ndarray:
    dtype = cast(_DType, jnp.result_type(value, 1.0))
    x = jnp.asarray(value, dtype=dtype) / jnp.asarray(step_size, dtype=dtype)
    tol = jnp.sqrt(jnp.asarray(jnp.finfo(x.dtype).eps, dtype=x.dtype))
    return jnp.abs(x) <= tol


def _point_event_index(
    target: jnp.ndarray, initial_duration: jnp.ndarray, step_size: float
) -> jnp.ndarray:
    delta = target - initial_duration
    valid = (delta >= 0) | _is_near_grid_zero(delta, step_size)
    return jnp.where(valid, _scheduled_event_index(delta, step_size), -1)


def _solver_step_dynamics(
    state: tuple[StateCarry, ...],
    t: jnp.ndarray,
    grid: GridSamples,
    step_size: float,
    solver_matrix: Sequence[Sequence[Intensity | None]],
    intensity_kwargs: FieldRuntime,
    config: _DurationConfig,
) -> tuple[
    tuple[jnp.ndarray, ...],
    tuple[_PointMass | None, ...],
    tuple[_RowHazards, ...],
    _SameStepTransfers,
]:
    densities = _state_densities(state)
    batch_size = densities[0].shape[0]
    points = tuple(carry.point_mass for carry in state)
    row_hazards_list: list[_RowHazards] = []
    midpoint = grid.context.clock(t, step_size)

    for source_index, row in enumerate(solver_matrix):
        track_density = source_index not in config.empty_density_states
        uniform = source_index in config.uniform_states
        density = densities[source_index]
        density_total = jnp.zeros_like(density[:, :1] if uniform else density)
        point = points[source_index]
        point_total = jnp.zeros_like(density[:, 0])
        density_hazards: list[tuple[int, jnp.ndarray]] = []
        point_hazards: list[tuple[int, jnp.ndarray]] = []

        for target_index, fn in enumerate(row):
            if fn is None:
                continue

            # Keep trace-time grid validation and the threshold sample used
            # by point masses even when the state has no continuous mass.
            rate = _evaluate_grid(
                fn,
                midpoint,
                grid,
                intensity_kwargs,
                batch_size,
                "Intensity output",
                uniform=uniform,
            )
            density_hazard = jnp.maximum(step_size * rate, 0.0)
            if config.progressive and track_density:
                density_hazard = density_hazard[:, : density.shape[-1]]
            if track_density:
                density_total = density_total + density_hazard
            density_hazards.append((target_index, density_hazard))

            if point is not None:
                point_rate = _evaluate_intensity_at_point(
                    fn,
                    midpoint,
                    point.d_0 + midpoint,
                    intensity_kwargs,
                    grid.point(source_index),
                    grid.threshold(rate),
                )
                point_hazard = jnp.maximum(step_size * point_rate, 0.0)
                point_total = point_total + point_hazard
                point_hazards.append((target_index, point_hazard))

        row_hazards_list.append(
            _RowHazards(
                density_hazards=tuple(density_hazards),
                point_hazards=tuple(point_hazards),
                density_transfer_factor=_transfer_factor(density_total),
                point_transfer_factor=_transfer_factor(point_total),
                density_midpoint_factor=jnp.exp(-0.5 * density_total),
                density_total=density_total,
                point_total=point_total,
            )
        )

    row_hazards = tuple(row_hazards_list)
    transfers = _compute_same_step_transfers(
        densities,
        points,
        row_hazards,
        config.empty_density_states,
    )

    return (
        densities,
        points,
        row_hazards,
        transfers,
    )


def _compute_same_step_transfers(
    densities: tuple[jnp.ndarray, ...],
    points: tuple[_PointMass | None, ...],
    row_hazards: tuple[_RowHazards, ...],
    empty_density_states: frozenset[int],
) -> _SameStepTransfers:
    # State indices are static during tracing. Build one expression per target
    # so unrelated transfers can fuse without scattering into a shared buffer.
    zero_mass = jnp.zeros_like(densities[0][:, 0])
    raw_inflow = [zero_mass] * len(densities)

    for source_index, hazards in enumerate(row_hazards):
        if source_index not in empty_density_states:
            density = densities[source_index]
            for target_index, density_hazard in hazards.density_hazards:
                transfer_fraction = density_hazard * hazards.density_transfer_factor
                contribution = jnp.sum(density * transfer_fraction, axis=-1)
                raw_inflow[target_index] = (
                    raw_inflow[target_index] + contribution
                ).astype(zero_mass.dtype)

        point = points[source_index]
        if point is not None:
            for target_index, point_hazard in hazards.point_hazards:
                contribution = (
                    point.value * point_hazard * hazards.point_transfer_factor
                )
                raw_inflow[target_index] = (
                    raw_inflow[target_index] + contribution
                ).astype(zero_mass.dtype)

    survived_inflow = [zero_mass] * len(densities)
    next_inflow_zero = [zero_mass] * len(densities)
    next_inflow_one = [zero_mass] * len(densities)
    chained_by_source: list[tuple[jnp.ndarray, ...]] = []
    incoming_state_indices = _incoming_state_indices(row_hazards)
    for source_index, hazards in enumerate(row_hazards):
        inflow = raw_inflow[source_index]
        if source_index not in incoming_state_indices:
            # Cashflows index these contributions in outgoing transition order.
            chained_by_source.append(
                tuple(jnp.zeros_like(inflow) for _ in hazards.density_hazards)
            )
            continue

        chained_from_source: list[jnp.ndarray] = []
        survived = inflow
        if hazards.density_hazards:
            # New entrants experience the remaining half-step at duration zero.
            half_total = 0.5 * hazards.density_total[..., 0]
            half_survival = jnp.exp(-half_total)
            half_transfer_factor = _transfer_factor(half_total)
            survived = inflow * half_survival
            for target_index, density_hazard in hazards.density_hazards:
                chained = inflow * (0.5 * density_hazard[..., 0]) * half_transfer_factor
                next_inflow_zero[target_index] = (
                    next_inflow_zero[target_index] + chained
                ).astype(zero_mass.dtype)
                chained_from_source.append(chained)

        survived_inflow[source_index] = survived.astype(zero_mass.dtype)
        duration_zero, duration_one = _split_midpoint_inflow(survived)
        next_inflow_zero[source_index] = (
            next_inflow_zero[source_index] + duration_zero
        ).astype(zero_mass.dtype)
        next_inflow_one[source_index] = duration_one.astype(zero_mass.dtype)
        chained_by_source.append(tuple(chained_from_source))

    return _SameStepTransfers(
        survived_inflow=tuple(survived_inflow),
        chained_by_source=tuple(chained_by_source),
        next_inflow_zero=tuple(next_inflow_zero),
        next_inflow_one=tuple(next_inflow_one),
    )


def _advance_solver_step_from_dynamics(
    densities: tuple[jnp.ndarray, ...],
    points: tuple[_PointMass | None, ...],
    row_hazards: tuple[_RowHazards, ...],
    same_step_transfers: _SameStepTransfers,
    config: _DurationConfig,
) -> tuple[StateCarry, ...]:
    next_points: list[_PointMass | None] = []
    for point, hazards in zip(points, row_hazards):
        if point is not None:
            next_log_survival = point.log_survival - hazards.point_total
            point = _PointMass(
                value=(point.initial_value * jnp.exp(next_log_survival)).astype(
                    point.value.dtype
                ),
                d_0=point.d_0,
                initial_value=point.initial_value,
                log_survival=next_log_survival.astype(point.log_survival.dtype),
            )
        next_points.append(point)

    # A full-width grid has no omitted regular cells. Advance it with the
    # uncompressed transport rule and keep the requested tail empty.
    empty_tail = config.probability_limit is not None and config.width == config.n_steps
    next_densities: list[jnp.ndarray] = []
    for state_index, hazards in enumerate(row_hazards):
        stored_density = densities[state_index]
        if state_index in config.empty_density_states:
            next_densities.append(stored_density)
            continue
        # A window has no tail; its final cell is the exact overflow.
        trim = empty_tail and state_index not in config.fixed_states

        inflow_zero = same_step_transfers.next_inflow_zero[state_index]
        inflow_one = same_step_transfers.next_inflow_one[state_index]
        if state_index in config.marginal_states:
            mass = stored_density
            if state_index in config.uniform_states and hazards.density_hazards:
                mass = _survive_uniform_mass(mass, hazards.density_total)
            next_densities.append(
                _accumulate_marginal_mass(mass, inflow_zero + inflow_one)
            )
            continue

        # Advance only the regular grid when the tail cannot receive mass.
        density = stored_density
        total_hazard = hazards.density_total
        if trim:
            density = density[..., :-1]
            total_hazard = total_hazard[..., :-1]
        next_density = _advance_density(
            density,
            total_hazard,
            inflow_zero,
            inflow_one,
        )
        if trim:
            next_density = jnp.concatenate(
                (next_density, jnp.zeros_like(stored_density[..., -1:])), axis=-1
            )
        next_densities.append(next_density)

    return _restore_state(
        tuple(next_densities),
        tuple(next_points),
        config,
    )


class _MidpointCashflowInputs(NamedTuple):
    densities: tuple[jnp.ndarray, ...]
    points: tuple[_PointMass | None, ...]
    hazards: tuple[_RowHazards, ...]
    transfers: _SameStepTransfers
    time: jnp.ndarray
    sampling: SamplingPlan
    step_size: float
    fields: FieldRuntime
    template: jnp.ndarray
    config: _DurationConfig
    incoming_states: frozenset[int]


def _state_rate_contribution(
    attachment: StatePayment,
    step: _MidpointCashflowInputs,
) -> jnp.ndarray:
    state_index = attachment.state_index
    hazards = step.hazards[state_index]
    density = step.densities[state_index]
    point = step.points[state_index]
    grid = step.sampling.payment
    payment = _evaluate_grid(
        attachment.payment,
        step.time,
        grid,
        step.fields,
        step.template.shape[0],
        "Payment output",
        uniform=state_index in step.config.uniform_states,
    )
    if step.config.progressive:
        payment = payment[:, :density.shape[-1]]
    contribution = jnp.zeros_like(step.template)
    if state_index not in step.config.empty_density_states:
        density_midpoint = density * hazards.density_midpoint_factor
        contribution = step.step_size * jnp.sum(
            density_midpoint * payment,
            axis=-1,
        )
    if point is not None:
        point_payment = _evaluate_intensity_at_point(
            attachment.payment,
            step.time,
            point.d_0 + step.time,
            step.fields,
            grid.point(state_index),
            grid.threshold(payment),
        )
        point_midpoint = point.initial_value * jnp.exp(
            point.log_survival - 0.5 * hazards.point_total
        )
        contribution = contribution + (step.step_size * point_midpoint * point_payment)
    if state_index in step.incoming_states:
        same_step_inflow = step.transfers.survived_inflow[state_index]
        arrival = step.sampling.arrival(state_index)
        same_step_payment = (
            _evaluate_intensity_at_point(
                attachment.payment,
                step.time,
                jnp.full_like(step.template, arrival.fixed_duration(step.step_size)),
                step.fields,
                arrival,
            )
            if arrival.kind == "arrival"
            else payment[:, 0]
        )
        contribution = contribution + (
            0.5 * step.step_size * same_step_inflow * same_step_payment
        )
    return contribution


def _transition_lump_contribution(
    attachment: TransitionPayment,
    step: _MidpointCashflowInputs,
) -> jnp.ndarray:
    source_index = attachment.source_index
    hazards = step.hazards[source_index]
    density = step.densities[source_index]
    point = step.points[source_index]
    hazard_slot = attachment.hazard_slot
    grid = step.sampling.payment
    payment = _evaluate_grid(
        attachment.payment,
        step.time,
        grid,
        step.fields,
        step.template.shape[0],
        "Payment output",
        uniform=source_index in step.config.uniform_states,
    )
    if step.config.progressive:
        payment = payment[:, :density.shape[-1]]
    contribution = jnp.zeros_like(step.template)
    if source_index not in step.config.empty_density_states:
        _, density_hazard = hazards.density_hazards[hazard_slot]
        contribution = jnp.sum(
            density * density_hazard * hazards.density_transfer_factor * payment,
            axis=-1,
        )
    if point is not None:
        _, point_hazard = hazards.point_hazards[hazard_slot]
        point_payment = _evaluate_intensity_at_point(
            attachment.payment,
            step.time,
            point.d_0 + step.time,
            step.fields,
            grid.point(source_index),
            grid.threshold(payment),
        )
        contribution = contribution + (
            point.value * point_hazard * hazards.point_transfer_factor * point_payment
        )
    if source_index in step.incoming_states:
        chained_exit = step.transfers.chained_by_source[source_index][hazard_slot]
        chained = step.sampling.chained(source_index)
        chained_payment = _evaluate_intensity_at_point(
            attachment.payment,
            step.time,
            jnp.full_like(step.template, chained.fixed_duration(step.step_size)),
            step.fields,
            chained,
            grid.threshold(payment),
        )
        contribution = contribution + chained_exit * chained_payment
    return contribution


def _compute_cashflow_step(
    densities: tuple[jnp.ndarray, ...],
    points: tuple[_PointMass | None, ...],
    row_hazards: tuple[_RowHazards, ...],
    same_step_transfers: _SameStepTransfers,
    t: jnp.ndarray,
    sampling: SamplingPlan,
    step_size: float,
    intensity_kwargs: FieldRuntime,
    cashflow_components: CashflowComponentSpecs,
    scheduled_events: ResolvedScheduledEvents,
    duration_events: ResolvedDurationEvents,
    config: _DurationConfig,
) -> StepAggregation:
    template = densities[0][:, 0]
    batch_size = template.shape[0]
    by_component = _zero_leaves(len(cashflow_components), template)
    by_state = _zero_leaves(len(densities), template)
    by_kind = _zero_leaves(4, template)
    event_by_component = _zero_leaves(len(cashflow_components), template)
    event_by_state = _zero_leaves(len(densities), template)
    event_by_kind = _zero_leaves(4, template)
    t_mid = sampling.payment.context.clock(t, step_size)
    n_steps = config.n_steps
    midpoint = _MidpointCashflowInputs(
        densities=densities,
        points=points,
        hazards=row_hazards,
        transfers=same_step_transfers,
        time=t_mid,
        sampling=sampling,
        step_size=step_size,
        fields=intensity_kwargs,
        template=template,
        config=config,
        incoming_states=_incoming_state_indices(row_hazards),
    )
    # This Python dictionary shares traced expressions within one scan body.
    # Each expression is evaluated afresh at every numerical solver step.
    core_values: dict[int, jnp.ndarray] = {}

    for component_index, component in enumerate(cashflow_components):
        component_total = jnp.zeros_like(template)
        event_component_total = jnp.zeros_like(template)

        if isinstance(component, StateRateSpec):
            for attachment in component.payments:
                state_index = attachment.state_index
                if attachment.task_id >= 0 and attachment.task_id in core_values:
                    contribution = core_values[attachment.task_id]
                else:
                    contribution = _state_rate_contribution(attachment, midpoint)
                    if attachment.task_id >= 0:
                        core_values[attachment.task_id] = contribution
                if attachment.weight is not None:
                    contribution = contribution * _evaluate_weight(
                        attachment.weight,
                        t_mid,
                        intensity_kwargs,
                        template,
                        "mid",
                        label=attachment.label + " weight",
                    )
                component_total, by_state, by_kind = _add_cashflow_contribution(
                    component_total,
                    by_state,
                    by_kind,
                    state_index=state_index,
                    kind=_KIND_STATE_RATE,
                    contribution=contribution,
                )

        elif isinstance(component, TransitionLumpSpec):
            for attachment in component.payments:
                source_index = attachment.source_index
                if attachment.task_id >= 0 and attachment.task_id in core_values:
                    contribution = core_values[attachment.task_id]
                else:
                    contribution = _transition_lump_contribution(attachment, midpoint)
                    if attachment.task_id >= 0:
                        core_values[attachment.task_id] = contribution
                if attachment.weight is not None:
                    contribution = contribution * _evaluate_weight(
                        attachment.weight,
                        t_mid,
                        intensity_kwargs,
                        template,
                        "mid",
                        label=attachment.label + " weight",
                    )
                component_total, by_state, by_kind = _add_cashflow_contribution(
                    component_total,
                    by_state,
                    by_kind,
                    state_index=source_index,
                    kind=_KIND_TRANSITION_LUMP,
                    contribution=contribution,
                )

        elif isinstance(component, ScheduledEventSpec):
            scheduled_event = scheduled_events[component_index]
            assert scheduled_event is not None
            event_time = _broadcast_vector_output(
                scheduled_event.event_time,
                template.shape,
                "Scheduled event time",
            )
            event_index = _broadcast_vector_output(
                scheduled_event.event_index,
                template.shape,
                "Scheduled event index",
            )
            current_index = jnp.round(t / step_size).astype(jnp.int32)
            event_mask = (
                (event_index == current_index)
                & (event_time >= 0)
                & (event_index < n_steps)
            )
            event_weight = event_mask.astype(template.dtype)
            for attachment in component.payments:
                state_index = attachment.state_index
                payment_fn = attachment.payment
                if attachment.task_id >= 0 and attachment.task_id in core_values:
                    contribution = core_values[attachment.task_id]
                else:
                    payment = _evaluate_grid(
                        payment_fn,
                        t,
                        sampling.event,
                        intensity_kwargs,
                        batch_size,
                        "Payment output",
                        uniform=state_index in config.uniform_states,
                    )
                    contribution = jnp.zeros_like(template)
                    if state_index not in config.empty_density_states:
                        contribution = event_weight * jnp.sum(
                            densities[state_index] * payment,
                            axis=-1,
                        )
                    point = points[state_index]
                    if point is not None:
                        point_payment = _evaluate_intensity_at_point(
                            payment_fn,
                            t,
                            point.d_0 + t,
                            intensity_kwargs,
                            sampling.event.point(state_index),
                            sampling.event.threshold(payment),
                        )
                        contribution = contribution + (
                            event_weight * point.value * point_payment
                        )
                    if attachment.task_id >= 0:
                        core_values[attachment.task_id] = contribution
                if attachment.weight is not None:
                    contribution = contribution * _evaluate_weight(
                        attachment.weight,
                        t,
                        intensity_kwargs,
                        template,
                        "left",
                        label=attachment.label + " weight",
                    )
                # Event subtotals let views apply left-edge weights.
                (
                    event_component_total,
                    event_by_state,
                    event_by_kind,
                ) = _add_cashflow_contribution(
                    event_component_total,
                    event_by_state,
                    event_by_kind,
                    state_index=state_index,
                    kind=_KIND_SCHEDULED_EVENT,
                    contribution=contribution,
                )

        elif isinstance(component, DurationEventSpec):  # pyright: ignore[reportUnnecessaryIsInstance]
            duration_event = duration_events[component_index]
            assert duration_event is not None
            for target in duration_event.targets:
                state_index = target.state_index
                payment_fn = target.payment
                if target.task_id >= 0 and target.task_id in core_values:
                    contribution = core_values[target.task_id]
                else:
                    at_duration = _broadcast_vector_output(
                        target.at_duration,
                        template.shape,
                        "Duration event target",
                    )
                    at_duration_index = _broadcast_vector_output(
                        target.at_duration_index,
                        template.shape,
                        "Duration event index",
                    )
                    effective_at_duration = _broadcast_vector_output(
                        target.effective_at_duration,
                        template.shape,
                        "Effective duration event target",
                    )
                    in_horizon = (at_duration >= 0) & (at_duration_index < n_steps)
                    payment = _evaluate_intensity_at_point(
                        payment_fn,
                        t,
                        effective_at_duration,
                        intensity_kwargs,
                        sampling.target(state_index, target.task_id),
                    )
                    contribution = jnp.zeros_like(template)
                    if state_index not in config.empty_density_states:
                        # Clip the read index before applying the retained-grid mask.
                        safe_index = jnp.clip(at_duration_index, 0, config.width - 1)
                        density_at_duration = jnp.take_along_axis(
                            densities[state_index],
                            safe_index[:, None],
                            axis=-1,
                        )[:, 0]
                        on_retained_grid = in_horizon & (
                            at_duration_index < config.width
                        )
                        contribution = on_retained_grid.astype(template.dtype) * (
                            density_at_duration * payment
                        )

                    point = points[state_index]
                    if point is not None:
                        trigger_index = _point_event_index(
                            effective_at_duration, point.d_0, step_size
                        )
                        current_index = jnp.round(t / step_size).astype(jnp.int32)
                        active_point = in_horizon & (trigger_index == current_index)
                        contribution = contribution + (
                            active_point.astype(template.dtype)
                            * point.value
                            * payment
                        )
                    if target.task_id >= 0:
                        core_values[target.task_id] = contribution
                if target.weight is not None:
                    contribution = contribution * _evaluate_weight(
                        target.weight,
                        t,
                        intensity_kwargs,
                        template,
                        "left",
                        label=target.label + " weight",
                    )
                (
                    event_component_total,
                    event_by_state,
                    event_by_kind,
                ) = _add_cashflow_contribution(
                    event_component_total,
                    event_by_state,
                    event_by_kind,
                    state_index=state_index,
                    kind=_KIND_DURATION_EVENT,
                    contribution=contribution,
                )

        by_component = _add_leaf(by_component, component_index, component_total)
        event_by_component = _add_leaf(
            event_by_component,
            component_index,
            event_component_total,
        )

    return StepAggregation(
        by_component=by_component,
        by_state=by_state,
        by_kind=by_kind,
        event_by_component=event_by_component,
        event_by_state=event_by_state,
        event_by_kind=event_by_kind,
    )


def _compute_scheduled_events(
    cashflow_components: CashflowComponentSpecs,
    step_size: float,
    intensity_kwargs: dict[str, Any],
    graph: FieldGraph = FieldGraph(()),
) -> ResolvedScheduledEvents:
    scheduled_events: list[ResolvedScheduledEvent | None] = []
    resolved: dict[IdentityCallable, ResolvedScheduledEvent] = {}
    for component in cashflow_components:
        if isinstance(component, ScheduledEventSpec):
            when = component.when
            key = when if isinstance(when, IdentityCallable) else IdentityCallable(when)
            if key not in resolved:
                event_time = jnp.asarray(
                    graph.call(
                        when, (), intensity_kwargs, "vector", "Scheduled event time"
                    )
                )
                resolved[key] = ResolvedScheduledEvent(
                    event_time=event_time,
                    event_index=_scheduled_event_index(event_time, step_size),
                )
            scheduled_events.append(resolved[key])
        else:
            scheduled_events.append(None)
    return tuple(scheduled_events)


def _compute_duration_events(
    cashflow_components: CashflowComponentSpecs,
    step_size: float,
    intensity_kwargs: dict[str, Any],
    graph: FieldGraph = FieldGraph(()),
) -> ResolvedDurationEvents:
    duration_events: list[ResolvedDurationEvent | None] = []
    resolved: dict[object, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] = {}
    for component in cashflow_components:
        if isinstance(component, DurationEventSpec):
            targets: list[ResolvedDurationTarget] = []
            for attachment in component.targets:
                at_duration_source = attachment.at_duration
                key = (
                    IdentityCallable(at_duration_source)
                    if callable(at_duration_source)
                    and not isinstance(at_duration_source, IdentityCallable)
                    else at_duration_source
                )
                if key not in resolved:
                    at_duration = (
                        jnp.asarray(
                            graph.call(
                                at_duration_source,
                                (),
                                intensity_kwargs,
                                "vector",
                                "Duration event target",
                            )
                        )
                        if callable(at_duration_source)
                        else jnp.asarray(at_duration_source)
                    )
                    at_duration_index, effective_at_duration = _duration_event_index(
                        at_duration,
                        step_size,
                    )
                    resolved[key] = (
                        at_duration,
                        at_duration_index,
                        effective_at_duration,
                    )
                at_duration, at_duration_index, effective_at_duration = resolved[key]
                targets.append(
                    ResolvedDurationTarget(
                        state_index=attachment.state_index,
                        at_duration=at_duration,
                        at_duration_index=at_duration_index,
                        effective_at_duration=effective_at_duration,
                        payment=attachment.payment,
                        task_id=attachment.task_id,
                        weight=attachment.weight,
                        label=attachment.label,
                    )
                )
            duration_events.append(ResolvedDurationEvent(targets=tuple(targets)))
        else:
            duration_events.append(None)
    return tuple(duration_events)


def _source_value(
    source: CashflowViewSource,
    by_component: tuple[jnp.ndarray, ...],
    by_state: tuple[jnp.ndarray, ...],
    by_kind: tuple[jnp.ndarray, ...],
) -> jnp.ndarray:
    if isinstance(source, ComponentSource):
        return by_component[source.component_index]
    if isinstance(source, ComponentSumSource):
        if not source.component_indices:
            return jnp.zeros_like(by_state[0])
        return _sum_leaves(
            tuple(by_component[index] for index in source.component_indices)
        )
    if isinstance(source, StateSource):
        return by_state[source.state_index]
    if isinstance(source, KindSource):
        return by_kind[source.kind_index]
    return _sum_leaves(by_component)


def _evaluate_weight(
    weight: Weight | Scalar | None,
    t: jnp.ndarray,
    intensity_kwargs: FieldRuntime,
    template: jnp.ndarray,
    phase: Phase,
    *,
    label: str = "Cashflow view weight",
) -> jnp.ndarray:
    if weight is None:
        return jnp.ones_like(template)
    if isinstance(weight, PreparedRate):
        value = weight.vector(intensity_kwargs.inputs, t, phase)
        return jnp.asarray(value, dtype=template.dtype)
    try:
        value = (
            intensity_kwargs.graph.call(
                weight,
                (t,),
                intensity_kwargs.resolve(Context("time", phase), t),
                "vector",
                label,
            )
            if callable(weight)
            else weight
        )
    except KeyError as exc:
        raise ValueError(
            f"{label} requested unavailable field {exc.args[0]!r}; weights receive "
            "only solve inputs and duration-independent derived fields."
        ) from exc
    arr = jnp.asarray(value, dtype=template.dtype)
    return _broadcast_vector_output(arr, template.shape, label)


def _compute_cashflow_views(
    by_component: tuple[jnp.ndarray, ...],
    by_state: tuple[jnp.ndarray, ...],
    by_kind: tuple[jnp.ndarray, ...],
    event_by_component: tuple[jnp.ndarray, ...],
    event_by_state: tuple[jnp.ndarray, ...],
    event_by_kind: tuple[jnp.ndarray, ...],
    t: jnp.ndarray,
    step_size: float,
    intensity_kwargs: FieldRuntime,
    cashflow_views: PreparedCashflowViews,
    template: jnp.ndarray,
) -> CashflowViewValues:
    view_values: list[tuple[jnp.ndarray, ...]] = []
    for view in cashflow_views:
        midpoint_weight = _evaluate_weight(
            view.weight,
            t + 0.5 * step_size,
            intensity_kwargs,
            template,
            "mid",
        )
        event_weight = _evaluate_weight(
            view.weight,
            t,
            intensity_kwargs,
            template,
            "left",
        )
        weighted_sources: list[jnp.ndarray] = []
        for source in view.sources:
            midpoint_value = _source_value(
                source,
                by_component,
                by_state,
                by_kind,
            ) * midpoint_weight
            event_value = _source_value(
                source,
                event_by_component,
                event_by_state,
                event_by_kind,
            ) * event_weight
            weighted_sources.append(midpoint_value + event_value)
        view_values.append(tuple(weighted_sources))
    return tuple(view_values)


def _zero_view_values(
    enabled: tuple[bool, ...],
    cashflow_views: PreparedCashflowViews,
    template: jnp.ndarray,
) -> CashflowViewValues:
    return tuple(
        tuple(
            jnp.zeros_like(template)
            for _source in view.sources
            if active
        )
        for view, active in zip(cashflow_views, enabled, strict=True)
    )


def _shard_batch_array(
    value: jnp.ndarray,
    device_count: int,
    *,
    edge: bool = False,
) -> tuple[jnp.ndarray, int]:
    batch_size = value.shape[0]
    remainder = batch_size % device_count
    padding = 0 if remainder == 0 else device_count - remainder
    if padding:
        pad_width = [(0, 0)] * value.ndim
        pad_width[0] = (0, padding)
        value = jnp.pad(value, tuple(pad_width), mode="edge" if edge else "constant")
    per_device = (batch_size + padding) // device_count
    return value.reshape((device_count, per_device) + value.shape[1:]), batch_size


def _shard_batch_tree(
    tree: _PyTreeT,
    device_count: int,
) -> tuple[_PyTreeT, int]:
    """Pad and shard a batch-major PyTree over a leading device axis."""
    batch_sizes: list[int] = []

    def shard(value: Any) -> Any:
        if value is None:
            return None
        arr = jnp.asarray(value)
        if arr.ndim == 0:
            raise ValueError("Cannot shard scalar values over devices.")
        sharded, batch_size = _shard_batch_array(arr, device_count)
        batch_sizes.append(batch_size)
        return sharded

    sharded = cast(_PyTreeT, jax.tree_util.tree_map(shard, tree))
    if not batch_sizes:
        raise ValueError("Cannot shard an empty tree.")
    batch_size = batch_sizes[0]
    if any(size != batch_size for size in batch_sizes):
        raise ValueError("All sharded leaves must have the same batch size.")
    return sharded, batch_size


def _shard_covariate_tree(
    kwargs: dict[str, Any], device_count: int, shared: frozenset[str] = frozenset()
) -> tuple[tuple[jnp.ndarray, ...], tuple[int | None, ...], _CovariateTreeDef]:
    """Prepare flat covariate leaves and their device axes for pmap."""
    leaves, treedef = cast(
        tuple[list[Any], _CovariateTreeDef], jax.tree_util.tree_flatten(kwargs)
    )
    replicated = shared_leaf_mask(kwargs, shared)
    sharded_leaves: list[jnp.ndarray] = []
    axes: list[int | None] = []
    for leaf, whole in zip(leaves, replicated, strict=True):
        array = jnp.asarray(leaf)
        if array.ndim == 0 or whole:
            sharded_leaves.append(array)
            axes.append(None)
        else:
            sharded_leaves.append(_shard_batch_array(array, device_count)[0])
            axes.append(0)
    return tuple(sharded_leaves), tuple(axes), treedef


def _unshard_batch_array(value: jnp.ndarray, original_batch_size: int) -> jnp.ndarray:
    if value.ndim < 2:
        return value
    if value.ndim == 2:
        # Terminal cashflows have only device and per-device batch axes.
        batch_size = value.shape[0] * value.shape[1]
        batch = value.reshape((batch_size,))
        return batch[:original_batch_size]

    # Probabilities and streamed cashflows regain their leading time axis.
    time_major = jnp.moveaxis(value, 0, 1)
    time_count, device_count, per_device, *output_shape = time_major.shape
    time_and_batch = time_major.reshape(
        (time_count, device_count * per_device, *output_shape)
    )
    return time_and_batch[:, :original_batch_size, ...]


def _unshard_batch_tree(
    tree: _PyTreeT,
    original_batch_size: int,
) -> _PyTreeT:
    """Merge a pmapped solver output tree back onto the public batch axis."""

    def unshard(value: Any) -> Any:
        if value is None:
            return None
        return _unshard_batch_array(jnp.asarray(value), original_batch_size)

    return cast(_PyTreeT, jax.tree_util.tree_map(unshard, tree))


def _add_selected_view_values(
    left: CashflowViewValues, right: CashflowViewValues
) -> CashflowViewValues:
    # Empty tuples occupy the slots belonging to the other lifetime.
    return tuple(
        tuple(a + b for a, b in zip(values, contributions, strict=True))
        if values
        else ()
        for values, contributions in zip(left, right, strict=True)
    )


def _uniform_grid_outputs(
    samples: Any, time_shape: jax.ShapeDtypeStruct
) -> tuple[bool, ...]:
    """Recognize implicit and explicit broadcasts along the duration axis."""
    if not hasattr(samples, "trace"):
        # Older JAX releases only expose the output shapes.
        shapes = jax.eval_shape(samples, time_shape)
        return tuple(not v.shape or v.shape[-1] == 1 for v in shapes)

    # Inspect only the final producer. A broadcast over batch can still
    # vary by duration. In broadcast_in_dim the mapped axes are increasing,
    # so a mapped final output axis corresponds to the final input axis.
    program = samples.trace(time_shape).jaxpr.jaxpr
    broadcasts: set[int] = set()
    for eqn in program.eqns:
        if eqn.primitive is not jax.lax.broadcast_in_dim_p:
            continue
        out = eqn.outvars[0]
        axes = eqn.params["broadcast_dimensions"]
        duration_axis = len(out.aval.shape) - 1
        if duration_axis not in axes or eqn.invars[0].aval.shape[-1] == 1:
            broadcasts.add(id(out))
    return tuple(
        not v.aval.shape or v.aval.shape[-1] == 1 or id(v) in broadcasts
        for v in program.outvars
    )


def _plan_uniform_densities(
    solver_matrix: Sequence[Sequence[Intensity | None]],
    cashflow_components: CashflowComponentSpecs,
    config: _DurationConfig,
    sampling: SamplingPlan,
    new_fields: Callable[[], FieldRuntime],
    step_size: float,
) -> tuple[
    frozenset[int], Callable[[jnp.ndarray], Mapping[object, jnp.ndarray]] | None
]:
    """Prove duration uniformity from the traced grid callables."""
    candidates = set(range(len(solver_matrix)))
    candidates.difference_update(config.fixed_states)
    for component in cashflow_components:
        if isinstance(component, DurationEventSpec):
            candidates.difference_update(
                target.state_index for target in component.targets
            )
    if not candidates:
        return frozenset(), None

    # A group can span candidate and noncandidate states. Trace all grid
    # consumers together so each group and field sees one shared context.
    calls: list[tuple[int, Intensity, GridSamples]] = [
        (i, fn, sampling.intensity)
        for i, row in enumerate(solver_matrix)
        for fn in row
        if fn is not None
    ]
    domains = payment_samples(cashflow_components, sampling)
    for component in cashflow_components:
        if isinstance(component, DurationEventSpec):
            continue
        for payment in component.payments:
            domain = domains[payment.task_id]
            assert domain.grid is not None
            calls.append((domain.state, payment.payment, domain.grid))

    state_calls = tuple((i, _grid_output_key(fn, grid)) for i, fn, grid in calls)
    grid_calls = {
        key: (fn, grid)
        for (_, key), (_, fn, grid) in zip(state_calls, calls, strict=True)
    }

    # Share the JAX trace between shape inspection and the scan body.
    @partial(jax.jit, inline=True)
    def samples(t: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
        fields = new_fields()
        result: list[jnp.ndarray] = []
        for fn, grid in grid_calls.values():
            sample_t = grid.context.clock(t, step_size)
            result.append(fields.evaluate(fn, grid.context, sample_t, grid.durations))
        return tuple(result)

    time_shape = jax.ShapeDtypeStruct(
        (), cast(_DType, sampling.intensity.durations.dtype)
    )
    flags = _uniform_grid_outputs(samples, time_shape)
    uniform = dict(zip(grid_calls, flags, strict=True))
    for state_index, key in state_calls:
        if not uniform[key]:
            candidates.discard(state_index)

    def evaluate(t: jnp.ndarray) -> Mapping[object, jnp.ndarray]:
        values = cast(tuple[jnp.ndarray, ...], samples(t))
        return dict(zip(grid_calls, values, strict=True))

    return frozenset(candidates), evaluate


# JAX accepts arbitrary PyTree axis specifications here, but its public typing
# does not currently expose a corresponding recursive alias.
_PMAP_IN_AXES: Any = (
    0,
    None,
    None,
    None,
    None,
    0,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
)
_PMAP_STATIC_ARGNUMS = (3, 4, 7, 8, 9, 10, 11, 12)
_jax_checkpoint: Callable[[Callable[..., Any]], Callable[..., Any]] = getattr(
    jax,
    "checkpoint",
)


@partial(
    jax.pmap,
    in_axes=_PMAP_IN_AXES,
    static_broadcasted_argnums=_PMAP_STATIC_ARGNUMS,
)
def _midpoint_solver_pmapped_all_devices(
    state_0: tuple[StateCarry, ...],
    duration_mid: jnp.ndarray,
    duration_left: jnp.ndarray,
    step_size: float,
    solver_matrix: Sequence[Sequence[Intensity | None]],
    batch_kwargs: dict[str, jnp.ndarray],
    scalar_kwargs: dict[str, jnp.ndarray],
    prob_callback: CallbackFn,
    record_every: int,
    cashflow_components: CashflowComponentSpecs = (),
    cashflow_views: PreparedCashflowViews = (),
    duration_config: _DurationConfig | None = None,
    field_graph: FieldGraph = FieldGraph(()),
) -> _SolverResult:
    intensity_kwargs = {**scalar_kwargs, **batch_kwargs}
    return cast(
        _SolverResult,
        _midpoint_solver(
            state_0,
            duration_mid,
            duration_left,
            step_size,
            solver_matrix,
            intensity_kwargs,
            prob_callback,
            record_every,
            cashflow_components,
            cashflow_views,
            duration_config,
            field_graph,
        ),
    )


def _midpoint_solver_pmapped_on_devices(
    devices: tuple[Any, ...],
    covariate_axes: int | tuple[int | None, ...] = 0,
) -> Callable[..., _SolverResult]:
    in_axes = _PMAP_IN_AXES[:5] + (covariate_axes,) + _PMAP_IN_AXES[6:] + (None,)
    return jax.pmap(
        _midpoint_solver_pmapped_wrapper,
        in_axes=in_axes,
        static_broadcasted_argnums=(*_PMAP_STATIC_ARGNUMS, 13),
        devices=devices,
    )


def _midpoint_solver_pmapped_wrapper(
    state_0: tuple[StateCarry, ...],
    duration_mid: jnp.ndarray,
    duration_left: jnp.ndarray,
    step_size: float,
    solver_matrix: Sequence[Sequence[Intensity | None]],
    batch_kwargs: dict[str, jnp.ndarray] | tuple[jnp.ndarray, ...],
    scalar_kwargs: dict[str, jnp.ndarray],
    prob_callback: CallbackFn,
    record_every: int,
    cashflow_components: CashflowComponentSpecs,
    cashflow_views: PreparedCashflowViews,
    duration_config: _DurationConfig | None,
    field_graph: FieldGraph,
    covariate_treedef: _CovariateTreeDef | None,
) -> _SolverResult:
    if isinstance(batch_kwargs, dict):
        intensity_kwargs = {**scalar_kwargs, **batch_kwargs}
    else:
        assert covariate_treedef is not None
        # Rebuild domain objects with per-device values inside the mapped call.
        intensity_kwargs = covariate_treedef.unflatten(batch_kwargs)
    return cast(
        _SolverResult,
        _midpoint_solver(
            state_0,
            duration_mid,
            duration_left,
            step_size,
            solver_matrix,
            intensity_kwargs,
            prob_callback,
            record_every,
            cashflow_components,
            cashflow_views,
            duration_config,
            field_graph,
        ),
    )


def _midpoint_impl(
    state_0: tuple[StateCarry, ...],
    duration_mid: jnp.ndarray,
    duration_left: jnp.ndarray,
    step_size: float,
    solver_matrix: Sequence[Sequence[Intensity | None]],
    intensity_kwargs: dict[str, Any],
    prob_callback: CallbackFn,
    record_every: int,
    cashflow_components: CashflowComponentSpecs = (),
    cashflow_views: PreparedCashflowViews = (),
    duration_config: _DurationConfig | None = None,
    field_graph: FieldGraph = FieldGraph(()),
) -> _SolverResult:
    """Run the midpoint solver and record probability outputs."""
    if duration_config is None:
        duration_config = _DurationConfig(
            duration_mid.shape[-1],
            duration_mid.shape[-1],
            None,
            None,
            None,
        )
    config = duration_config
    n_steps = config.n_steps
    sampling = SamplingPlan.build(
        duration_mid,
        duration_left,
        step_size,
        config.intensity_limit,
        config.payment_limit,
        config.probability_limit,
    )
    n_records = n_steps // record_every
    has_cashflows = bool(cashflow_components or cashflow_views)
    value_template = state_0[0].density[:, 0]
    interval = config.interval_views or tuple(not v.terminal for v in cashflow_views)
    # Independently scheduled streams accumulate directly into their output
    # bins across snapshot blocks. Ordinary intervals keep a single accumulator.
    schedules = tuple(v.every for v in cashflow_views)
    independent = any(schedules)
    initial_interval_totals = _zero_view_values(
        tuple(
            flag and not every for flag, every in zip(interval, schedules, strict=True)
        ),
        cashflow_views,
        value_template,
    )
    initial_terminal_totals = _zero_view_values(
        tuple(not flag for flag in interval), cashflow_views, value_template
    )
    if independent:
        initial_terminal_totals = tuple(
            tuple(
                jnp.zeros(
                    (n_steps // view.every, *value_template.shape), value_template.dtype
                )
                for _ in view.sources
            )
            if view.every
            else values
            for view, values in zip(
                cashflow_views, initial_terminal_totals, strict=True
            )
        )
    input_fields = field_graph.input_only(intensity_kwargs)
    grid_fields: dict[Context, dict[str, Any]] = {}
    if any(node.needs_duration and not node.needs_time for node in field_graph.nodes):
        grids: list[GridSamples] = []
        if any(fn is not None for row in solver_matrix for fn in row):
            grids.append(sampling.intensity)
        if any(
            isinstance(component, (StateRateSpec, TransitionLumpSpec))
            and component.payments
            for component in cashflow_components
        ):
            grids.append(sampling.payment)
        if any(
            isinstance(component, ScheduledEventSpec) and component.payments
            for component in cashflow_components
        ):
            grids.append(sampling.event)
        for grid in grids:
            # Two distinct point cutoffs can leave the grid unchanged.
            if (
                grid is sampling.payment
                and grid.layout == sampling.intensity.layout
                and sampling.intensity.context in grid_fields
            ):
                grid_fields[grid.context] = grid_fields[sampling.intensity.context]
            else:
                grid_fields[grid.context] = field_graph.duration_only(
                    input_fields, grid.durations
                )

    def new_fields(
        grid_outputs: Mapping[object, jnp.ndarray] | None = None,
    ) -> FieldRuntime:
        return FieldRuntime(field_graph, input_fields, grid_fields, grid_outputs)

    evaluate_grid = None
    if config.allow_uniform_states:
        uniform_states, evaluate_grid = _plan_uniform_densities(
            solver_matrix,
            cashflow_components,
            config,
            sampling,
            new_fields,
            step_size,
        )
        # Under minimum-duration occupancy a uniform state keeps a window:
        # its cells share one hazard, so the overflow cell stays exact.
        cells = config.uniform_window
        if cells:
            windows = {**dict(config.windows), **dict.fromkeys(uniform_states, cells)}
            config = config._replace(
                uniform_states=uniform_states,
                windows=tuple(sorted(windows.items())),
            )
        else:
            cells = _MARGINAL_MASS_WIDTH
            config = config._replace(
                uniform_states=uniform_states,
                marginal_states=config.marginal_states | uniform_states,
            )
        state_0 = tuple(
            StateCarry(
                density=jnp.zeros_like(carry.density[:, :cells]),
                point_mass=carry.point_mass,
            )
            if i in uniform_states
            else carry
            for i, carry in enumerate(state_0)
        )
    scheduled_events = _compute_scheduled_events(
        cashflow_components,
        step_size,
        input_fields,
        field_graph,
    )
    duration_components = _compute_duration_events(
        cashflow_components,
        step_size,
        input_fields,
        field_graph,
    )

    def block_scan(
        carry: tuple[tuple[StateCarry, ...], CashflowViewValues],
        block_index: jnp.ndarray,
    ) -> tuple[
        tuple[tuple[StateCarry, ...], CashflowViewValues],
        tuple[Any, CashflowStreamValues],
    ]:
        block_start = block_index.astype(duration_mid.dtype) * (
            record_every * step_size
        )
        interval_state, terminal_totals = carry
        offsets = jnp.arange(record_every, dtype=duration_mid.dtype)

        def step_scan(
            inner_carry: tuple[
                tuple[StateCarry, ...],
                CashflowViewValues,
                CashflowViewValues,
            ],
            offset: jnp.ndarray,
        ) -> tuple[
            tuple[
                tuple[StateCarry, ...],
                CashflowViewValues,
                CashflowViewValues,
            ],
            None,
        ]:
            step_state, interval_totals, terminal_totals = inner_carry
            current_t = block_start + offset * step_size
            fields = new_fields(
                evaluate_grid(current_t) if evaluate_grid is not None else None
            )

            dynamics = _solver_step_dynamics(
                step_state,
                current_t,
                sampling.intensity,
                step_size,
                solver_matrix,
                fields,
                config,
            )
            aggregation = _compute_cashflow_step(
                *dynamics,
                current_t,
                sampling,
                step_size,
                fields,
                cashflow_components,
                scheduled_events,
                duration_components,
                config,
            )
            step_cashflows = _compute_cashflow_views(
                aggregation.by_component,
                aggregation.by_state,
                aggregation.by_kind,
                aggregation.event_by_component,
                aggregation.event_by_state,
                aggregation.event_by_kind,
                current_t,
                step_size,
                fields,
                cashflow_views,
                value_template,
            )
            interval_totals = _add_selected_view_values(
                interval_totals,
                step_cashflows,
            )
            if independent:
                step = block_index * record_every + offset.astype(jnp.int32)
                terminal_totals = tuple(
                    tuple(
                        a.at[step // every].add(b) if every else a + b
                        for a, b in zip(values, contributions, strict=True)
                    )
                    if values
                    else ()
                    for every, values, contributions in zip(
                        schedules, terminal_totals, step_cashflows, strict=True
                    )
                )
            else:
                terminal_totals = _add_selected_view_values(
                    terminal_totals,
                    step_cashflows,
                )
            next_state = _advance_solver_step_from_dynamics(
                *dynamics,
                config=config,
            )
            return (next_state, interval_totals, terminal_totals), None

        # Streamed views restart at each record. Terminal views carry across records.
        # Rematerialize each step inside a recorded block during reverse mode.
        # Storing per-step residuals across the block costs more than the
        # extra forward step on the measured GPU workloads.
        (interval_state, interval_totals, terminal_totals), _ = jax.lax.scan(
            _jax_checkpoint(step_scan) if record_every > 1 else step_scan,
            (interval_state, initial_interval_totals, terminal_totals),
            offsets,
            unroll=2 if config.pair_steps and record_every % 2 == 0 else 1,
        )
        stream_output = tuple(
            values if stream else None
            for stream, values in zip(interval, interval_totals, strict=True)
        )
        if isinstance(prob_callback, (DurationOccupancy, OccupancySet)):
            step = (block_index + 1) * record_every
            snapshot = prob_callback(interval_state, step)
        else:
            snapshot = prob_callback(interval_state)
        return (interval_state, terminal_totals), (snapshot, stream_output)

    # Rematerialize one recorded block at a time during reverse-mode so the
    # transpose does not need to retain every inner solver step.
    checkpointed = _jax_checkpoint(block_scan)
    initial_probability = prob_callback(state_0)
    block_indices = jnp.arange(n_records, dtype=jnp.int32)
    # Several occupancy schedules can lower the snapshot base to one step.
    # Checkpoint groups of base blocks so reverse mode keeps fewer carries.
    group = prob_callback.group if isinstance(prob_callback, OccupancySet) else 1
    # Pair cheap marginal-only steps to amortize loop and kernel launches.
    # Keep one copy of the body for wide grids and nested recording intervals.
    compact = len(config.marginal_states | config.empty_density_states) == len(state_0)
    pair_steps = (compact or config.pair_steps) and record_every == 1
    # Benchmark-only progressive scans. Keep the logical grid (including
    # grid-dependent fields) intact, slicing only after callback evaluation.
    ends = [n_records]
    if config.progressive and not compact and n_records >= 3:
        ends = [n_records // 3, 2 * n_records // 3, n_records]
    start = 0
    state, final_terminal_totals = state_0, initial_terminal_totals
    stages: list[tuple[Any, CashflowStreamValues]] = []
    for end in ends:
        if len(ends) > 1:
            width = min(n_steps, end * record_every + 1)

            def resize(i: int, carry: StateCarry) -> StateCarry:
                if i in config.fixed_states:
                    return carry
                density = carry.density[:, :width]
                if density.shape[-1] < width:
                    density = jnp.pad(density, ((0, 0), (0, width - density.shape[-1])))
                return carry._replace(density=density)

            state = tuple(resize(i, carry) for i, carry in enumerate(state))
        if group > 1 and len(ends) == 1:

            def group_scan(carry: Any, first: jnp.ndarray) -> Any:
                # Nested rematerialization keeps only carries inside a group.
                indices = first + jnp.arange(group, dtype=jnp.int32)
                return jax.lax.scan(checkpointed, carry, indices)

            (state, final_terminal_totals), outputs = jax.lax.scan(
                _jax_checkpoint(group_scan),
                (state, final_terminal_totals),
                block_indices[::group],
            )

            def ungroup(x: jnp.ndarray) -> jnp.ndarray:
                return x.reshape((n_records, *x.shape[2:]))

            outputs = jax.tree_util.tree_map(ungroup, outputs)
        else:
            (state, final_terminal_totals), outputs = jax.lax.scan(
                checkpointed,
                (state, final_terminal_totals),
                block_indices[start:end],
                unroll=2 if pair_steps and (end - start) % 2 == 0 else 1,
            )
        stages.append(outputs)
        start = end
    probability, cashflow_streams = (
        stages[0] if len(stages) == 1
        else jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *stages)
    )

    if independent:
        cashflow_streams = tuple(
            final_terminal_totals[i] if every else cashflow_streams[i]
            for i, every in enumerate(schedules)
        )

    def prepend_initial(arr: Any, init: Any) -> Any:
        if init is None:
            return None
        return jnp.concatenate([jnp.expand_dims(init, axis=0), arr], axis=0)

    probability = jax.tree_util.tree_map(
        prepend_initial,
        probability,
        initial_probability,
    )
    if isinstance(prob_callback, OccupancySet):
        probability = prob_callback.select(probability)

    return _SolverResult(
        probability=probability,
        cashflow_streams=cashflow_streams if has_cashflows else None,
        cashflow_terminal=final_terminal_totals if has_cashflows else None,
    )


_midpoint_solver = jax.jit(
    _midpoint_impl,
    static_argnames=[
        "step_size",
        "solver_matrix",
        "prob_callback",
        "record_every",
        "cashflow_components",
        "cashflow_views",
        "duration_config",
        "field_graph",
    ],
)


def _split_scalar_and_batch_kwargs(
    kwargs: Mapping[str, jnp.ndarray],
    shared: frozenset[str] = frozenset(),
) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    scalar_kwargs: dict[str, jnp.ndarray] = {}
    batch_kwargs: dict[str, jnp.ndarray] = {}
    for name, value in kwargs.items():
        arr = jnp.asarray(value)
        if arr.ndim == 0 or name in shared:
            scalar_kwargs[name] = arr
        else:
            batch_kwargs[name] = arr
    return scalar_kwargs, batch_kwargs


def _build_initial_carries(
    canonical: _CanonicalDistribution,
    rows: tuple[StateRow, ...],
    batch_size: int,
    value_dtype: _DType,
    config: _DurationConfig,
) -> tuple[StateCarry, ...]:
    # All initial continuous densities are zero. Share their immutable buffers
    # across states of the same width, including grids elided during tracing.
    zeros: dict[int, jnp.ndarray] = {}
    state_0: list[StateCarry] = []
    windows = dict(config.windows)
    for state_index, row in enumerate(rows):
        if state_index in config.empty_density_states:
            density_width = 1
        elif state_index in config.marginal_states:
            # The entries hold continuous mass and its rounding residual.
            density_width = _MARGINAL_MASS_WIDTH
        else:
            density_width = windows.get(state_index, config.width)
        if density_width not in zeros:
            zeros[density_width] = jnp.zeros(
                (batch_size, density_width), dtype=value_dtype
            )
        density = zeros[density_width]
        point_mass = None
        if row.point_index is not None:
            initial_index = row.point_index
            point_mass = seed_point_mass(
                canonical.masses[initial_index],
                canonical.durations[initial_index],
                batch_size,
                value_dtype,
            )
        tail = None
        if (
            config.probability_limit is not None
            and state_index not in config.fixed_states
        ):
            tail = _TailProbability(
                mass=jnp.zeros((batch_size,), dtype=value_dtype),
                duration=jnp.full(
                    (batch_size,), config.probability_limit, dtype=value_dtype
                ),
            )
        state_0.append(StateCarry(density=density, point_mass=point_mass, tail=tail))
    return tuple(state_0)


def _format_cashflow_view_values(
    raw_result: _SolverResult,
    prepared_views: PreparedCashflowViews,
) -> FormattedCashflows:
    if not prepared_views:
        # An empty view mapping, or every component pruned for other outputs.
        return {}
    streams = raw_result.cashflow_streams
    terminals = raw_result.cashflow_terminal
    if streams is None or terminals is None:
        raise ValueError("Solver result does not contain cashflows.")
    formatted: FormattedCashflows = {}
    for index, view in enumerate(prepared_views):
        view_values = terminals[index] if view.terminal else streams[index]
        if view_values is None:
            raise ValueError("Solver result is missing a cashflow view.")
        if view.cumulative:
            view_values = tuple(jnp.cumsum(x, axis=0) for x in view_values)
        if view.output == "single":
            formatted[view.name] = view_values[0]
        else:
            formatted[view.name] = cast(
                FormattedCashflowValue,
                {
                    leaf_name: value
                    for leaf_name, value in zip(view.leaf_names, view_values)
                },
            )
    return formatted


def _run_midpoint_solver(
    state_0: tuple[StateCarry, ...],
    duration_mid: jnp.ndarray,
    duration_left: jnp.ndarray,
    step_size: float,
    solver_matrix: Sequence[Sequence[Intensity | None]],
    intensity_kwargs: dict[str, Any],
    prob_callback: CallbackFn,
    record_every: int,
    cashflow_components: CashflowComponentSpecs,
    cashflow_views: PreparedCashflowViews,
    devices: tuple[Any, ...],
    duration_config: _DurationConfig,
    field_graph: FieldGraph,
) -> _SolverResult:
    if len(devices) <= 1:
        # A long-lived nested jit would keep closures containing outer tracers
        # in its static argument cache. Inline into the enclosing transform.
        run = _midpoint_impl if transformed() else _midpoint_solver
        return cast(
            _SolverResult,
            run(
                state_0,
                duration_mid,
                duration_left,
                step_size,
                solver_matrix,
                intensity_kwargs,
                prob_callback,
                record_every,
                cashflow_components,
                cashflow_views,
                duration_config,
                field_graph,
            ),
        )

    sharded_state_0, batch_size = _shard_batch_tree(state_0, len(devices))
    if any(
        not isinstance(value, jax.Array)  # pyright: ignore[reportUnnecessaryIsInstance]
        for value in intensity_kwargs.values()
    ):
        sharded_leaves, covariate_axes, covariate_treedef = _shard_covariate_tree(
            intensity_kwargs, len(devices), field_graph.shared
        )
        sharded_result = _midpoint_solver_pmapped_on_devices(
            devices, covariate_axes
        )(
            sharded_state_0,
            duration_mid,
            duration_left,
            step_size,
            solver_matrix,
            sharded_leaves,
            {},
            prob_callback,
            record_every,
            cashflow_components,
            cashflow_views,
            duration_config,
            field_graph,
            covariate_treedef,
        )
        return _unshard_batch_tree(sharded_result, batch_size)
    scalar_kwargs, batch_kwargs = _split_scalar_and_batch_kwargs(
        intensity_kwargs, field_graph.shared
    )
    if batch_kwargs:
        sharded_batch_kwargs, kwargs_batch_size = _shard_batch_tree(
            batch_kwargs,
            len(devices),
        )
        if kwargs_batch_size != batch_size:
            raise ValueError("Covariate batch dimensions must match solver batch size.")
    else:
        sharded_batch_kwargs = {}

    if devices == _local_devices():
        sharded_result = _midpoint_solver_pmapped_all_devices(
            sharded_state_0,
            duration_mid,
            duration_left,
            step_size,
            solver_matrix,
            sharded_batch_kwargs,
            scalar_kwargs,
            prob_callback,
            record_every,
            cashflow_components,
            cashflow_views,
            duration_config,
            field_graph,
        )
    else:
        sharded_result = _midpoint_solver_pmapped_on_devices(devices)(
            sharded_state_0,
            duration_mid,
            duration_left,
            step_size,
            solver_matrix,
            sharded_batch_kwargs,
            scalar_kwargs,
            prob_callback,
            record_every,
            cashflow_components,
            cashflow_views,
            duration_config,
            field_graph,
            None,
        )
    return _unshard_batch_tree(sharded_result, batch_size)


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    probability: (StateProbability | DensityProbability | Density) = StateProbability(),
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
) -> ModelResult[jax.Array]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike,
    probability: PointMass,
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
) -> ModelResult[PointMassResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike,
    probability: Tail,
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
) -> ModelResult[TailResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike,
    probability: MarginalComponents | Full,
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
) -> ModelResult[ComponentsResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike,
    probability: None,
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
) -> ModelResult[None]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike,
    probability: Callable[..., _PyTreeT],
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
) -> ModelResult[_PyTreeT]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    *,
    probability: PointMass,
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    **kwargs: Any,
) -> ModelResult[PointMassResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    *,
    probability: Tail,
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    **kwargs: Any,
) -> ModelResult[TailResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    *,
    probability: MarginalComponents | Full,
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    **kwargs: Any,
) -> ModelResult[ComponentsResult]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    *,
    probability: None,
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    **kwargs: Any,
) -> ModelResult[None]: ...


@overload
def solve(
    model: Model,
    initial: str | ArrayLike | InitialDistribution,
    horizon: int,
    steps_per_unit: int,
    initial_duration: ArrayLike = 0.0,
    *,
    probability: Callable[..., _PyTreeT],
    cashflows: CashflowDeclaration | None = None,
    cashflow_views: Mapping[str, CashflowView] | None = None,
    record_every: int = 1,
    devices: int | Sequence[Any] | None = None,
    intensity_duration_limit: float | None = None,
    payment_duration_limit: float | None = None,
    probability_duration_limit: float | None = None,
    derived: Derived | None = None,
    **kwargs: Any,
) -> ModelResult[_PyTreeT]: ...


def solve(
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
) -> ModelResult[Any]:
    """Compute probabilities and cashflows, optionally limiting duration.

    The keyword-only duration limits are static numerical configuration.
    Function limits hold values constant above their cutoff. Probability
    compression retains a regular grid and a fixed-duration continuous tail;
    initial point masses remain separate. See ``docs/api_spec.md`` for details.
    """
    plan, inputs, placement = prepare_solve(
        model,
        initial,
        horizon,
        steps_per_unit,
        initial_duration,
        probability,
        cashflows,
        cashflow_views,
        record_every,
        devices,
        intensity_duration_limit=intensity_duration_limit,
        payment_duration_limit=payment_duration_limit,
        probability_duration_limit=probability_duration_limit,
        derived=derived,
        **kwargs,
    )
    return _format_result(plan, _run_jax(plan, inputs, placement))


def scan_variant(
    plan: SolverPlan,
    inputs: _SolveInputs,
    placement: Placement,
    *,
    pair: bool,
    grow: bool,
) -> ModelResult[Any]:
    trial = placement._replace(pair=pair, grow=grow)
    return _format_result(plan, _run_jax(plan, inputs, trial))


def _run_jax(
    plan: SolverPlan, inputs: _SolveInputs, placement: Placement
) -> _SolverResult:
    config = scan_config(plan, placement)
    initial_state = _build_initial_carries(
        inputs.initial,
        plan.rows,
        inputs.batch_size,
        inputs.dtype,
        config,
    )
    return _run_midpoint_solver(
        initial_state,
        inputs.duration_mid,
        inputs.duration_left,
        plan.step_size,
        plan.reduced.solver_matrix,
        inputs.covariates,
        plan.probability,
        plan.record_every,
        plan.components,
        plan.views,
        placement.devices,
        config,
        plan.fields,
    )


def _format_result(plan: SolverPlan, result: _SolverResult) -> ModelResult[Any]:
    return ModelResult(
        states=plan.reduced.reachable_states,
        probability=None if plan.probability_disabled else result.probability,
        cashflows=(
            _format_cashflow_view_values(result, plan.views)
            if plan.has_cashflows
            else None
        ),
    )

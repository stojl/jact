"""Logical sampling contexts shared by the reference scan and GPU stages."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp

Phase = Literal["mid", "left"]


class Context(NamedTuple):
    """Identity of a field evaluation within a step.

    Grid samples are common to all sources. Exact points belong to one
    source and event targets to one bound payment task. A cell is the
    singleton expression instantiated with a concrete context by Pallas.
    """

    kind: Literal["time", "grid", "point", "arrival", "chained", "target", "cell"]
    phase: Phase
    limit: float | None = None
    state: int | None = None
    task: int | None = None

    def fixed_duration(self, step_size: float) -> float:
        if self.kind == "arrival":
            return 0.5 * step_size
        if self.kind == "chained":
            return 0.0
        raise ValueError(f"{self.kind} has no fixed duration.")

    def clamp(self, duration: jnp.ndarray) -> jnp.ndarray:
        return duration if self.limit is None else jnp.minimum(duration, self.limit)

    def clock(self, left: jnp.ndarray, step_size: float) -> jnp.ndarray:
        return left if self.phase == "left" else left + 0.5 * step_size


class _EvaluationLayout(NamedTuple):
    """Unique callable samples and indices expanding them to probability cells."""

    indices: tuple[int, ...]
    gather: tuple[int, ...]
    threshold: float | None
    threshold_output_index: int | None


def _evaluation_layout(
    width: int,
    probability_limit: float | None,
    step_size: float,
    offset: float,
    limit: float | None,
) -> _EvaluationLayout | None:
    if limit is None:
        return None
    sample_durations = [
        (cell_index + offset) * step_size for cell_index in range(width)
    ]
    if probability_limit is not None:
        sample_durations.append(probability_limit)

    # A tail duration can coincide with a regular cell on the left grid.
    output_slot_by_duration: dict[float, int] = {}
    retained_sample_indices: list[int] = []
    for sample_index, duration in enumerate(sample_durations):
        if duration <= limit and duration not in output_slot_by_duration:
            output_slot_by_duration[duration] = len(retained_sample_indices)
            retained_sample_indices.append(sample_index)
    if len(retained_sample_indices) == len(sample_durations):
        return None

    # Sample the cutoff separately only when a cell needs it and the grid
    # does not already supply it.
    threshold = None
    if any(duration > limit for duration in sample_durations):
        if limit not in output_slot_by_duration:
            output_slot_by_duration[limit] = len(retained_sample_indices)
            threshold = limit

    gather = tuple(
        output_slot_by_duration[min(duration, limit)] for duration in sample_durations
    )
    threshold_slot = output_slot_by_duration.get(limit)
    return _EvaluationLayout(
        indices=tuple(retained_sample_indices),
        gather=gather,
        threshold=threshold,
        threshold_output_index=(
            gather.index(threshold_slot) if threshold_slot is not None else None
        ),
    )


def _sampled_grid(d: jnp.ndarray, layout: _EvaluationLayout | None) -> jnp.ndarray:
    if layout is None:
        return d
    compact = d[:, jnp.asarray(layout.indices, dtype=jnp.int32)]
    if layout.threshold is not None:
        compact = jnp.concatenate(
            (compact, jnp.full((1, 1), layout.threshold, dtype=d.dtype)), axis=-1
        )
    return compact


class GridSamples(NamedTuple):
    context: Context
    durations: jnp.ndarray
    layout: _EvaluationLayout | None

    def point(self, state: int) -> Context:
        return Context("point", self.context.phase, self.context.limit, state)

    def expand(self, values: jnp.ndarray) -> jnp.ndarray:
        if self.layout is None:
            return values
        return values[:, jnp.asarray(self.layout.gather, dtype=jnp.int32)]

    @property
    def threshold_index(self) -> int | None:
        return None if self.layout is None else self.layout.threshold_output_index

    def threshold(self, values: jnp.ndarray) -> jnp.ndarray | None:
        index = self.threshold_index
        if index is None:
            return None
        return values[:, 0 if values.shape[-1] == 1 else index]


class SamplingPlan(NamedTuple):
    """Common callback grids, point contexts and same-step sampling rules."""

    intensity: GridSamples
    payment: GridSamples
    event: GridSamples

    @classmethod
    def build(
        cls,
        mid: jnp.ndarray,
        left: jnp.ndarray,
        step_size: float,
        intensity_limit: float | None,
        payment_limit: float | None,
        probability_limit: float | None,
    ) -> SamplingPlan:
        width = mid.shape[-1] - int(probability_limit is not None)

        def grid(phase: Phase, limit: float | None) -> GridSamples:
            offset = 0.5 if phase == "mid" else 0.0
            layout = _evaluation_layout(
                width, probability_limit, step_size, offset, limit
            )
            durations = _sampled_grid(mid if phase == "mid" else left, layout)
            return GridSamples(Context("grid", phase, limit), durations, layout)

        intensity = grid("mid", intensity_limit)
        payment = (
            intensity
            if payment_limit == intensity_limit
            else grid("mid", payment_limit)
        )
        return cls(intensity, payment, grid("left", payment_limit))

    @property
    def arrival_uses_grid(self) -> bool:
        return self.payment.context.limit is not None

    def arrival(self, state: int) -> Context:
        # Limited rates use the already clamped first midpoint grid sample.
        if self.arrival_uses_grid:
            return self.payment.context
        return Context("arrival", "mid", state=state)

    def chained(self, state: int) -> Context:
        return Context("chained", "mid", self.payment.context.limit, state)

    def target(self, state: int, task: int) -> Context:
        return Context("target", "left", self.event.context.limit, state, task)

"""Opt-in execution for callbacks local to a single policy and duration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp

from ._cashflow_ir import StateRateSpec, TotalSource, TransitionLumpSpec
from .model import Model
from .solver import (
    SolverPlan,
    _format_result,
    _prepare_solve,
    _run_jax,
    _SolveInputs,
)

__all__ = ["pointwise_solver", "PointwiseSolver", "Decision"]

Engine = Literal["auto", "jax", "pallas"]


@dataclass(frozen=True)
class Decision:
    """Engine selected for a solve and the reason for the selection."""

    engine: Literal["jax", "pallas"]
    reason: str


def _unsupported(plan: SolverPlan, inputs: _SolveInputs) -> str | None:
    config = plan.config
    if not (plan.snapshots or plan.probability_disabled):
        return "Pallas requires StateProbability() or probability=None."
    if any(
        limit is not None
        for limit in (
            config.intensity_limit,
            config.payment_limit,
            config.probability_limit,
        )
    ):
        return "Pallas does not support duration limits."
    if any(
        not isinstance(c, (StateRateSpec, TransitionLumpSpec)) for c in plan.components
    ):
        return "Pallas supports only StateRate and TransitionLump."
    if plan.has_cashflows and (
        not plan.views
        or any(
            not view.terminal
            or len(view.sources) != 1
            or not isinstance(view.sources[0], TotalSource)
            for view in plan.views
        )
    ):
        return "Pallas requires terminal Total views."
    if plan.probability_disabled and not plan.views:
        return "Pallas requires at least one output."
    if (
        jax.config.x64_enabled
        or inputs.dtype != jnp.float32
        or inputs.duration_mid.dtype != jnp.float32
    ):
        return "Pallas requires float32 with JAX_ENABLE_X64=0."
    if not inputs.batch_size or config.n_steps > 4095 or plan.reduced.n_states > 8:
        return "Pallas requires a nonempty batch, at most 4095 steps and 8 states."
    devices = jax.local_devices()
    if len(devices) != 1 or (plan.devices and plan.devices != tuple(devices)):
        return "Pallas requires a single local device without sharding."
    device = devices[0]
    if device.platform != "gpu":
        return "Pallas requires an NVIDIA CUDA GPU."
    try:
        from . import _gpu_compat
    except ImportError as exc:
        return f"Missing JAX GPU interface: {exc}."
    return _gpu_compat.stack_exclusion(device)


class PointwiseSolver:
    """Reusable solver. See pointwise_solver for the callback contract."""

    def __init__(self, model: Model, engine: Engine):
        if engine not in ("auto", "jax", "pallas"):
            raise ValueError("engine must be 'jax', 'pallas' or 'auto'.")
        self.model = model
        self.engine = engine

    def _select(self, plan, inputs, *, explain=False) -> Decision:
        if self.engine == "jax":
            return Decision("jax", "Explicit JAX request.")
        reason = _unsupported(plan, inputs)
        if reason is None:
            from . import _pallas

            if self.engine == "auto":
                reason = _pallas.auto_exclusion(plan, inputs)
            if reason is None and (explain or self.engine == "auto"):
                try:
                    _pallas.check(plan, inputs, self.engine == "auto")
                except _pallas.callbacks.Unsupported as exc:
                    reason = str(exc)
        if reason is None:
            return Decision("pallas", "Eligible single-device forward solve.")
        if self.engine == "pallas":
            raise ValueError(f"{reason} Use model.solve for this request.")
        return Decision("jax", reason)

    def explain(self, *args: Any, **kwargs: Any) -> Decision:
        """Validate solve arguments and report dispatch without running a kernel."""
        return self._select(*_prepare_solve(self.model, *args, **kwargs), explain=True)

    @property
    def solve(self):
        """Use the same arguments and result types as the bound Model.solve."""
        if TYPE_CHECKING:
            return self.model.solve
        return self._solve

    def _solve(self, *args: Any, **kwargs: Any):
        plan, inputs = _prepare_solve(self.model, *args, **kwargs)
        decision = self._select(plan, inputs)
        if decision.engine == "jax":
            result = _run_jax(plan, inputs)
        else:
            from . import _pallas

            result = _pallas.run(plan, inputs, self.engine == "auto")
        return _format_result(plan, result)


def pointwise_solver(model: Model, *, engine: Engine = "auto") -> PointwiseSolver:
    """Opt in to policy- and duration-local evaluation.

    All rates, derived fields, weights and payments must be independent of
    other policies and duration cells, padding, order and batch/grid size.
    Feature axes within one policy may be reduced. Pallas is forward-only.
    Use model.solve for general callbacks and differentiation.
    """
    return PointwiseSolver(model, engine)

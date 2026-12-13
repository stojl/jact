"""Opt-in execution for callbacks local to a single policy and duration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp

from ._physical import Placement, scan_config, state_storage
from ._planning import SolverPlan, _SolveInputs, prepare_solve
from .model import Model
from .solver import (
    _format_result,
    _run_jax,
)

__all__ = ["pointwise_solver", "PointwiseSolver", "Decision"]

Engine = Literal["auto", "jax", "pallas"]


@dataclass(frozen=True)
class Decision:
    """Engine selected for a solve and the reason for the selection."""

    engine: Literal["jax", "pallas"]
    reason: str
    devices: tuple[Any, ...] = ()
    storage: tuple[str, ...] = ()
    stage_widths: tuple[int, ...] = ()
    output_bytes: int | None = None
    checkpoint_bytes: int = 0


def _unsupported(
    plan: SolverPlan, inputs: _SolveInputs, placement: Placement
) -> str | None:
    config = plan.config
    if plan.probability_leaves() is None:
        return "Custom probability reducers require JAX."
    if (
        jax.config.x64_enabled
        or inputs.dtype != jnp.float32
        or inputs.duration_mid.dtype != jnp.float32
    ):
        return "Pallas requires float32 with JAX_ENABLE_X64=0."
    if not inputs.batch_size or config.n_steps > 4095 or plan.reduced.n_states > 8:
        return "Pallas requires a nonempty batch, at most 4095 steps and 8 states."
    devices = jax.local_devices()
    if len(devices) != 1 or (placement.devices and placement.devices != tuple(devices)):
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

    def _select(self, plan, inputs, placement) -> Decision:
        if self.engine == "jax":
            return Decision("jax", "Explicit JAX request.")
        reason = _unsupported(plan, inputs, placement)
        if reason is None:
            from . import _pallas

            if self.engine == "auto":
                reason = _pallas.auto_exclusion(plan, inputs)
            if reason is None:
                try:
                    layout = _pallas.check(plan, inputs, self.engine == "auto")
                    return Decision(
                        "pallas",
                        "Eligible single-device forward solve.",
                        storage=layout.storage,
                        stage_widths=tuple(stage.width for stage in layout.stages),
                    )
                except _pallas.callbacks.Unsupported as exc:
                    reason = str(exc)
        if self.engine == "pallas":
            raise ValueError(f"{reason} Use model.solve for this request.")
        return Decision("jax", reason)

    def explain(self, *args: Any, **kwargs: Any) -> Decision:
        """Validate solve arguments and report dispatch without running a kernel."""
        plan, inputs, placement = prepare_solve(self.model, *args, **kwargs)
        decision = self._select(plan, inputs, placement)
        storage = decision.storage
        if decision.engine == "jax":
            config = scan_config(plan, placement)
            storage = state_storage(
                plan, config.empty_density_states, config.marginal_states
            )

        probability = plan.probability_leaves()
        cashflows = plan.cashflow_leaves()
        n = inputs.batch_size
        itemsize = inputs.dtype.itemsize
        output_bytes = (
            None
            if probability is None
            else itemsize
            * sum(prod(leaf.shape(plan.records, n)) for leaf in probability + cashflows)
        )
        # Largest single checkpoint between stages. Excludes compiler temporaries.
        checkpoint_bytes = 0
        if len(decision.stage_widths) > 1:
            width = decision.stage_widths[-2]
            checkpoint_bytes = (
                itemsize
                * n
                * (
                    width * (storage.count("grid") + storage.count("grid+tail"))
                    + 2 * storage.count("marginal")
                    + len(plan.reduced.initial_states)
                    + len(cashflows)
                )
            )
        return replace(
            decision,
            devices=placement.devices or (jax.local_devices()[0],),
            storage=storage,
            output_bytes=output_bytes,
            checkpoint_bytes=checkpoint_bytes,
        )

    @property
    def solve(self):
        """Use the same arguments and result types as the bound Model.solve."""
        if TYPE_CHECKING:
            return self.model.solve
        return self._solve

    def _solve(self, *args: Any, **kwargs: Any):
        plan, inputs, placement = prepare_solve(self.model, *args, **kwargs)
        decision = self._select(plan, inputs, placement)
        if decision.engine == "jax":
            result = _run_jax(plan, inputs, placement)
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

"""Opt-in execution for callbacks local to a single policy and duration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, overload

import jax
import jax.numpy as jnp

from ._compiled import CompiledPlan, PortfolioResult, compile_plan
from ._local import Pointwise, Shared
from ._physical import Placement, scan_config, state_storage
from ._planning import SolverPlan, _SolveInputs, prepare_solve
from ._schema import InputSchema, InputSpec
from .cashflows import CashflowDeclaration
from .model import Model
from .queries import (
    Exposure,
    Occupancy,
    Payments,
    QueryCoordinates,
    QueryResult,
    TransitionCount,
    _lower_requests,
    _query_result,
    _stream_aliases,
)
from .solver import (
    _format_result,
    _run_jax,
)

__all__ = [
    "pointwise",
    "Pointwise",
    "Shared",
    "InputSchema",
    "InputSpec",
    "pointwise_solver",
    "PointwiseSolver",
    "compile_plan",
    "Occupancy",
    "Payments",
    "TransitionCount",
    "Exposure",
    "QueryResult",
    "QueryCoordinates",
    "CompiledPlan",
    "PortfolioResult",
    "Decision",
]


@overload
def pointwise(fn: Mapping[str, Callable[..., Any]]) -> dict[str, Pointwise]: ...
@overload
def pointwise(fn: Callable[..., Any]) -> Pointwise: ...
def pointwise(
    fn: Callable[..., Any] | Mapping[str, Callable[..., Any]],
) -> Pointwise | dict[str, Pointwise]:
    """Declare a function for one policy at one time and duration.

    The solver passes scalar ``t`` and ``d``, each policy input without its
    policy axis and each ``Shared`` input whole. Feature axes of a policy
    input are kept. Return a scalar for intensities, payments and weights,
    a vector with one entry per transition for grouped and ``exits``
    intensities, and any numeric PyTree for derived fields. A mapping of
    derived fields marks every value.
    """
    if isinstance(fn, Mapping):
        return {name: Pointwise(f) for name, f in fn.items()}
    return Pointwise(fn)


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
    carry_bytes_per_policy: int = 0
    callback_bytes_per_cell: int = 0
    scalar_operations: int = 0
    register_words_per_thread: int = 0
    spill_bytes_per_thread: int = 0
    preparation: tuple[Mapping[str, Any], ...] = ()
    preparation_bytes: int = 0
    outputs: tuple[Mapping[str, Any], ...] = ()


def _output_records(
    plan: SolverPlan,
    measures: frozenset[str] = frozenset(),
    aliases: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Each requested output as bound, with the work it shares.

    Occupancy requests with equal minimum and weight share one snapshot
    history. Flows that read a common bound component share its
    contributions. A flow equal to an earlier one in everything but its
    name is a duplicate and still keeps its own accumulator.
    """
    from ._cashflow_ir import ComponentSource, ComponentSumSource
    from ._planning import DurationOccupancy, OccupancySet

    records: list[dict[str, Any]] = []
    probability = plan.probability
    if plan.parts:
        for path, part in plan.parts:
            records.append(
                dict(name=path[0] if path else "", kind="occupancy", part=part)
            )
    elif isinstance(probability, OccupancySet):
        histories: dict[tuple[int, bool], list[str]] = {}
        for r in probability.requests:
            histories.setdefault(r.key, []).append(r.path[0] if r.path else "")
        for r in probability.requests:
            name = r.path[0] if r.path else ""
            records.append(
                dict(
                    name=name,
                    kind="occupancy",
                    part="state",
                    minimum_duration=r.minimum / probability.steps_per_unit,
                    weight="duration" if r.duration_weighted else None,
                    every=r.stride * plan.record_every,
                    shares_history_with=tuple(n for n in histories[r.key] if n != name),
                )
            )
    elif plan.output is not None:
        minimum = (
            probability.minimum / probability.steps_per_unit
            if isinstance(probability, DurationOccupancy)
            else 0.0
        )
        custom = plan.probability_requirements() is None
        records.append(
            dict(
                name="",
                kind="occupancy",
                part="custom" if custom else "state",
                minimum_duration=minimum,
                weight=None,
                every=plan.record_every,
            )
        )
    every_component = frozenset(range(len(plan.components)))

    def components(view: Any) -> frozenset[int]:
        found: set[int] = set()
        for source in view.sources:
            if isinstance(source, ComponentSource):
                found.add(source.component_index)
            elif isinstance(source, ComponentSumSource):
                found.update(source.component_indices)
            else:
                # Totals, states and kinds sum every bound component.
                return every_component
        return frozenset(found)

    read = {view.name: components(view) for view in plan.views}
    seen: dict[Any, str] = {}
    for view in plan.views:
        key = (view.sources, view.weight, view.terminal, view.every, view.cumulative)
        records.append(
            dict(
                name=view.name,
                kind="measure" if view.name in measures else "payment",
                emission="terminal"
                if view.terminal
                else "cumulative"
                if view.cumulative
                else "interval",
                every=None if view.terminal else view.every or plan.record_every,
                groups=tuple(view.leaf_names) if view.output == "mapping" else (),
                weighted=view.weight is not None,
                shares_contributions_with=tuple(
                    other.name
                    for other in plan.views
                    if other.name != view.name and read[view.name] & read[other.name]
                ),
                duplicate_of=seen.get(key),
            )
        )
        seen.setdefault(key, view.name)
    # Equal query requests were bound once; each alias shares that stream.
    bound = {r["name"]: r for r in records if r["kind"] != "occupancy"}
    for alias, name in (aliases or {}).items():
        records.append({**bound[name], "name": alias, "duplicate_of": name})
    return tuple(records)


def _unsupported(
    plan: SolverPlan, inputs: _SolveInputs, placement: Placement
) -> str | None:
    if plan.probability_leaves() is None:
        return "Custom probability reducers require JAX."
    if inputs.dtype != inputs.duration_mid.dtype or inputs.dtype not in (
        jnp.float32,
        jnp.float64,
    ):
        return "Pallas requires matching float32 or float64 solver and grid dtypes."
    if not inputs.batch_size:
        return "Pallas requires a nonempty batch."
    local = jax.local_devices()
    devices = placement.devices or (local[0],)
    if any(d not in local for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("Pallas devices must be distinct local devices.")
    if any(d.platform != "gpu" for d in devices):
        return "Pallas requires an NVIDIA CUDA GPU."
    try:
        from . import _gpu_compat
    except ImportError as exc:
        return f"Missing JAX GPU interface: {exc}."
    for device in devices:
        if reason := _gpu_compat.stack_exclusion(device):
            return reason
    return None


def _preparation(model: Model, cashflows: Any) -> tuple[Mapping[str, Any], ...]:
    """Placement records of automatically prepared rates bound in a solve."""
    from ._pointwise import placement_records

    callables: list[Any] = [info.callable for info in model._transition_info.values()]
    if isinstance(cashflows, CashflowDeclaration):
        callables.extend(cashflows.cores.values())
        for _, component in cashflows.components:
            callables.extend(getattr(component, "payments", {}).values())
    return placement_records(callables)


class PointwiseSolver:
    """Reusable solver. See pointwise_solver for the callback contract."""

    def __init__(
        self,
        model: Model,
        engine: Engine,
        schema: InputSchema | None = None,
        prepare: bool = False,
        reassociate: bool = True,
    ):
        if engine not in ("auto", "jax", "pallas"):
            raise ValueError("engine must be 'jax', 'pallas' or 'auto'.")
        if schema is not None and not isinstance(schema, InputSchema):
            raise TypeError("schema must be an InputSchema or None.")
        self.model = model
        self.engine = engine
        self.schema = schema
        self.prepare = bool(prepare)
        self.reassociate = bool(reassociate)

    def _automatic(self, plan: SolverPlan, inputs: _SolveInputs, records=None):
        """Prepare pointwise functions in one graph when requested."""
        if not self.prepare:
            return plan
        from ._pointwise import prepare_plan
        from ._rewrite import FloatPolicy

        rule = getattr(self, "_rule", "jax" if self.engine == "jax" else None)
        numerics = FloatPolicy(reassociate=self.reassociate)
        return prepare_plan(
            plan, inputs, rule, records, numerics, vectors=self.engine == "jax"
        )

    def _prepare(self, args: tuple[Any, ...], kwargs: dict[str, Any]):
        if self.schema is not None:
            names = set(self.schema.names)
            inputs = {k: kwargs.pop(k) for k in list(kwargs) if k in names}
            bound, _ = self.schema.bind(inputs)
            kwargs.update(bound)
        plan, inputs, placement = prepare_solve(self.model, *args, **kwargs)
        plan = self._automatic(plan, inputs)
        states = self.schema.initial_states if self.schema is not None else None
        if states is not None and inputs.initial.states != states:
            raise ValueError(
                f"Initial states {inputs.initial.states} differ from the schema's "
                f"{states}."
            )
        return plan, inputs, placement

    def _select(self, plan, inputs, placement) -> Decision:
        if self.engine == "jax":
            return Decision("jax", "Explicit JAX request.")
        reason = _unsupported(plan, inputs, placement)
        if reason is None:
            from . import _pallas

            local = jax.local_devices()
            devices = placement.devices
            if self.engine == "auto":
                if len(local) > 1:
                    return Decision("jax", "Automatic Pallas requires one visible GPU.")
                devices = ()
                reason = _pallas.auto_exclusion(plan, inputs)
            elif len(local) > 1 and not devices:
                devices = (local[0],)
            if reason is None:
                try:
                    layout = _pallas.check(plan, inputs, self.engine == "auto", devices)
                    return Decision(
                        "pallas",
                        "Eligible forward solve.",
                        devices=devices,
                        carry_bytes_per_policy=layout.carry_bytes_per_policy,
                        callback_bytes_per_cell=layout.callback_bytes_per_cell,
                        scalar_operations=layout.scalar_operations,
                        register_words_per_thread=layout.register_words_per_thread,
                        spill_bytes_per_thread=layout.spill_bytes_per_thread,
                        checkpoint_bytes=layout.checkpoint_bytes,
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
        preparation = _preparation(self.model, kwargs.get("cashflows"))
        return self._explain(preparation, *self._prepare(args, kwargs))

    def explain_query(
        self,
        *,
        occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
        payments: Mapping[str, Payments] | None = None,
        measures: Mapping[str, TransitionCount | Exposure] | None = None,
        checkpoint_every: int | None = None,
        **kwargs: Any,
    ) -> Decision:
        """Report dispatch, output size and preparation for a query without solving."""
        preparation = _preparation(self.model, kwargs.get("cashflows"))
        return self._explain(
            preparation,
            *_prepare_query(
                self, kwargs, occupancy, payments, measures, checkpoint_every
            ),
            measures=frozenset(measures or ()),
            aliases=_stream_aliases(payments, measures),
        )

    def _explain(
        self,
        preparation,
        plan,
        inputs,
        placement,
        measures=frozenset(),
        aliases: Mapping[str, str] | None = None,
    ) -> Decision:
        if self.prepare:
            from ._pointwise import placement_records

            preparation += placement_records(plan.consumers())
        decision = self._select(plan, inputs, placement)
        storage = decision.storage
        if decision.engine == "jax":
            config = scan_config(plan, placement)
            storage = state_storage(
                plan,
                config.empty_density_states,
                config.marginal_states,
                config.windows,
            )

        sizes = plan.output_sizes(inputs.batch_size)
        output_bytes = None if sizes is None else inputs.dtype.itemsize * sum(sizes)
        return replace(
            decision,
            devices=placement.devices or (jax.local_devices()[0],),
            storage=storage,
            output_bytes=output_bytes,
            preparation=preparation,
            preparation_bytes=sum(int(r["bytes"]) for r in preparation),
            outputs=_output_records(plan, measures, aliases or {}),
        )

    @property
    def solve(self):
        """Use the same arguments and result types as the bound Model.solve."""
        if TYPE_CHECKING:
            return self.model.solve
        return self._solve

    def _solve(self, *args: Any, **kwargs: Any):
        plan, inputs, placement = self._prepare(args, kwargs)
        return self._execute(plan, inputs, placement)

    def query(
        self,
        *,
        occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
        payments: Mapping[str, Payments] | None = None,
        measures: Mapping[str, TransitionCount | Exposure] | None = None,
        checkpoint_every: int | None = None,
        **kwargs: Any,
    ) -> QueryResult:
        """Compute only the requested measures in one fused solve.

        Takes the solve arguments except ``probability`` and
        ``cashflow_views``. ``checkpoint_every`` sets the reverse-mode
        checkpoint interval in steps for several occupancy schedules.
        """
        plan, inputs, placement = _prepare_query(
            self, kwargs, occupancy, payments, measures, checkpoint_every
        )
        result = self._execute(plan, inputs, placement)
        return _query_result(
            plan, result, kwargs["steps_per_unit"], occupancy, payments, measures
        )

    def _execute(self, plan: SolverPlan, inputs: _SolveInputs, placement: Placement):
        decision = self._select(plan, inputs, placement)
        if decision.engine == "jax":
            result = _run_jax(plan, inputs, placement)
        else:
            from . import _pallas

            result = _pallas.run(plan, inputs, self.engine == "auto", decision.devices)
        return _format_result(plan, result)


def pointwise_solver(
    model: Model,
    *,
    engine: Engine = "auto",
    schema: InputSchema | None = None,
    prepare: bool = False,
    reassociate: bool = True,
) -> PointwiseSolver:
    """Opt in to policy- and duration-local evaluation.

    All rates, derived fields, weights and payments must be independent of
    other policies and duration cells, padding, order and batch/grid size.
    Feature axes within one policy may be reduced. Pallas supports forward
    jit and vmap. Explicit devices select policy shards.
    Use model.solve for general callbacks and differentiation. A schema
    checks every call's inputs and supplies their shared bindings.
    ``prepare=True`` traces the pointwise intensities and payments into one
    graph and prepares their reusable values inside the solve; run it under
    ``jax.jit`` or a compiled plan, since prepared values are runtime operands.
    ``reassociate=False`` preserves written arithmetic in prepared programs,
    disabling dependency grouping, factoring and exponential combination.
    """
    return PointwiseSolver(model, engine, schema, prepare, reassociate)


# --- Public occupancy and contribution queries ------------------------------


def _prepare_query(
    solver: PointwiseSolver,
    kwargs: dict[str, Any],
    occupancy: Occupancy | Mapping[str, Occupancy] | None,
    payments: Mapping[str, Payments] | None,
    measures: Mapping[str, TransitionCount | Exposure] | None,
    checkpoint_every: int | None,
) -> tuple[SolverPlan, _SolveInputs, Placement]:
    from . import _queries

    private = _lower_requests(kwargs, occupancy, payments, measures)
    if solver.schema is not None:
        names = set(solver.schema.names)
        inputs = {k: kwargs.pop(k) for k in list(kwargs) if k in names}
        kwargs.update(solver.schema.bind(inputs)[0])
    plan, inputs, placement = _queries.prepare_queries(
        solver.model,
        occupancy=private[0],
        payments=private[1],
        measures=private[2],
        checkpoint_every=checkpoint_every,
        **kwargs,
    )
    return solver._automatic(plan, inputs), inputs, placement

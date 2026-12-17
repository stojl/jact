"""Opt-in execution for callbacks local to a single policy and duration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import jax
import jax.numpy as jnp

from ._compiled import CompiledPlan, PortfolioResult, compile_plan
from ._local import Pointwise, Shared
from ._physical import Placement, scan_config, state_storage
from ._planning import SolverPlan, _SolveInputs, prepare_solve
from ._query_ir import Grouping
from ._schema import InputSchema, InputSpec
from .cashflows import CashflowDeclaration
from .model import Model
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
        )

    def _explain(self, preparation, plan, inputs, placement) -> Decision:
        if self.prepare:
            from ._pointwise import placement_records

            preparation += placement_records(plan.consumers())
        decision = self._select(plan, inputs, placement)
        storage = decision.storage
        if decision.engine == "jax":
            config = scan_config(plan, placement)
            storage = state_storage(
                plan, config.empty_density_states, config.marginal_states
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


@dataclass(frozen=True)
class Occupancy:
    """Probability of occupying each reachable state at each snapshot.

    Includes initial point masses and compressed tail mass. With
    ``minimum_duration`` only mass that has stayed in its state at least
    that long counts. It is in time units and must lie on the duration
    grid. ``weight="duration"`` weights mass by elapsed duration in time units.
    ``every`` overrides ``record_every`` for this snapshot schedule.
    """

    minimum_duration: float = 0.0
    every: int | None = None
    weight: Literal["duration"] | None = None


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
    """Expected number of transitions along one edge."""

    edge: tuple[str, str]
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | None = None


@dataclass(frozen=True)
class Exposure:
    """Expected time spent in one state, optionally weighted by duration."""

    state: str
    terminal: bool = False
    every: int | None = None
    cumulative: bool = False
    weight: Literal["duration"] | None = None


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
        states = ("state",) if grid.states else ()
        policy = ("policy",) if value.ndim > len(time) + len(states) else ()
        return time + policy + states

    def rows(self, name: str):
        """Iterate host records for one output outside JIT, in coordinate order."""
        import numpy as np

        grid = self.coordinates(name)
        dims = self.dimensions(name)
        axes = (grid.group_by,) if isinstance(grid.group_by, str) else grid.group_by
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
    return Private(
        minimum_steps=steps,
        every=query.every,
        duration_weighted=query.weight == "duration",
    )


def _prepare_query(
    solver: PointwiseSolver,
    kwargs: dict[str, Any],
    occupancy: Occupancy | Mapping[str, Occupancy] | None,
    payments: Mapping[str, Payments] | None,
    measures: Mapping[str, TransitionCount | Exposure] | None,
    checkpoint_every: int | None,
) -> tuple[SolverPlan, _SolveInputs, Placement]:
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
    private_payments = None
    if payments is not None:
        private_payments = {}
        for name, q in payments.items():
            if not isinstance(q, Payments):
                raise TypeError(f"Payment query {name!r} must be a Payments.")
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
    if solver.schema is not None:
        names = set(solver.schema.names)
        inputs = {k: kwargs.pop(k) for k in list(kwargs) if k in names}
        kwargs.update(solver.schema.bind(inputs)[0])
    plan, inputs, placement = _queries.prepare_queries(
        solver.model,
        occupancy=private_occupancy,
        payments=private_payments,
        measures=private_measures,
        checkpoint_every=checkpoint_every,
        **kwargs,
    )
    return solver._automatic(plan, inputs), inputs, placement


def _query_result(
    plan: SolverPlan, result, steps_per_unit: int, occupancy, payments, measures
) -> QueryResult:
    flows = dict(result.cashflows or {})
    coordinates: list[tuple[str, QueryCoordinates]] = []
    for requirement in plan.probability_requirements() or ():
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
    return QueryResult(
        _coordinates=tuple(sorted(coordinates, key=lambda pair: pair[0])),
        states=result.states,
        occupancy=result.probability if occupancy is not None else None,
        payments={name: flows[name] for name in payments or {}},
        measures={name: flows[name] for name in measures or {}},
    )

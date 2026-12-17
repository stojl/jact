"""Trace scalar callback expressions independently of backend validation."""

import jax
import jax.numpy as jnp

from ._cashflow_ir import (
    DurationEventSpec,
    IdentityCallable,
    ScheduledEventSpec,
    StateRateSpec,
    TransitionLumpSpec,
)
from ._derived import FieldRuntime
from ._local import shared_leaf_mask
from ._physical import storage
from ._planning import payment_samples
from ._pointwise import PreparedRate
from ._sampling import Context
from .solver import (
    _KIND_DURATION_EVENT,
    _KIND_SCHEDULED_EVENT,
    _KIND_STATE_RATE,
    _KIND_TRANSITION_LUMP,
    _broadcast_grid_output,
    _broadcast_point_output,
    _evaluate_weight,
    _uniform_grid_outputs,
)


def trace_cell(plan, inputs, calls, weights, labels):
    scalar = jax.ShapeDtypeStruct((), inputs.dtype)
    leaves, structure = jax.tree.flatten(inputs.covariates)
    whole = shared_leaf_mask(inputs.covariates, plan.fields.shared)
    singleton = [
        jax.ShapeDtypeStruct(
            (1, *x.shape[1:]) if x.ndim and not w else x.shape,
            x.dtype,
            weak_type=x.weak_type,
        )
        for x, w in zip(leaves, whole, strict=True)
    ]

    # Payment cores carry an identity wrapper in the logical solver plan.
    calls = [
        (s, fn.fn if isinstance(fn, IdentityCallable) else fn, kind, task)
        for s, fn, kind, task in calls
    ]
    rates = [fn for _, fn, _, _ in calls if isinstance(fn, PreparedRate)]
    rates.extend(w for w in weights if isinstance(w, PreparedRate))
    indices = {}
    groups = {}
    arrays = []
    layouts = []
    bindings = []
    for rate in rates:
        slots = []
        for factor in rate.factors:
            key = factor.kind, tuple(map(id, factor.arrays))
            if key not in indices:
                indices[key] = len(arrays)
                values = factor.arrays
                if factor.kind in ("duration", "regions"):
                    grid = rate.domain.grid
                    values = (grid.expand(factor.values[None])[0], *values[1:])
                arrays.append(values)
                if factor.regions is not None:
                    # Name the shared threshold array, so the kernel counts
                    # once per point for every cut that uses it.
                    group = groups.setdefault(id(factor.regions[0]), len(groups))
                    layouts.append(f"regions {group}")
                else:
                    layouts.append(factor.kind)
            slots.append(indices[key])
        bindings.append(slots)

    def cell(t, d, prepared, *args):
        # All outputs of this expression are functions of the same (t, d).
        # The kernel selects only the outputs belonging to each invocation.
        fields = FieldRuntime(
            plan.fields, plan.fields.input_only(structure.unflatten(args))
        )
        context = Context("cell", "mid")
        operands = iter(bindings)
        results = tuple(
            fn.residual(
                t,
                d[0, 0],
                jax.tree.map(lambda a: a[0], fn.row(fields.inputs)),
                *(prepared[k] for k in next(operands)),
            )
            if isinstance(fn, PreparedRate)
            else fields.evaluate(fn, context, t, d)
            for _, fn, _, _ in calls
        )
        for value, label in zip(results, labels, strict=True):
            _broadcast_grid_output(value, (1, 1), label)
        template = jnp.zeros(1, inputs.dtype)
        return results + tuple(
            jnp.asarray(
                w.residual(
                    t,
                    None,
                    jax.tree.map(lambda a: a[0], w.row(fields.inputs)),
                    *(prepared[k] for k in next(operands)),
                ),
                dtype=inputs.dtype,
            )
            if isinstance(w, PreparedRate)
            else _evaluate_weight(w, t, fields, template, "mid")
            for w in weights
        )

    expr = jax.make_jaxpr(cell)(
        scalar,
        jax.ShapeDtypeStruct((1, 1), inputs.dtype),
        tuple(jax.ShapeDtypeStruct((), group[0].dtype) for group in arrays),
        *singleton,
    )
    return expr, (tuple(layouts), tuple(arrays))


_KINDS = {
    StateRateSpec: _KIND_STATE_RATE,
    TransitionLumpSpec: _KIND_TRANSITION_LUMP,
    ScheduledEventSpec: _KIND_SCHEDULED_EVENT,
    DurationEventSpec: _KIND_DURATION_EVENT,
}


def trace_callbacks(plan, inputs, sampling):
    """Trace the logical grid for validation, then lower one policy and cell."""
    matrix = plan.reduced.solver_matrix
    config = storage(plan)
    empty, marginal = config.empty_density_states, config.marginal_states
    rows = []
    calls = []
    labels = []
    names = plan.reduced.reachable_states
    for i, row in enumerate(plan.rows):
        edges = []
        for target in row.targets:
            edges.append((target, len(calls)))
            calls.append((i, matrix[i][target], None, None))
            labels.append(f"Intensity {names[i]!r} -> {names[target]!r}")
        rows.append(tuple(edges))

    # A task identifies a payment core at one state or transition. Components
    # sharing a task differ only by their duration-independent weights.
    domains = payment_samples(plan.components, sampling)
    tasks = {}
    weights = []
    phases = []
    components = []
    for component in plan.components:
        terms = []
        kind = _KINDS[type(component)]
        attachments = (
            component.targets
            if isinstance(component, DurationEventSpec)
            else component.payments
        )
        for a in attachments:
            if a.task_id not in tasks:
                source, edge, _ = domains[a.task_id]
                tasks[a.task_id] = (source, edge, len(calls))
                calls.append((source, a.payment, kind, a.task_id))
                labels.append(a.label)
            terms.append((a.task_id, len(weights)))
            weights.append(a.weight)
            phases.append("left" if kind >= _KIND_SCHEDULED_EVENT else "mid")
        components.append((kind, terms))
    weights.extend(view.weight for view in plan.views)

    scalar = jax.ShapeDtypeStruct((), inputs.dtype)

    @jax.jit
    def grid(t):
        # Trace the shapes visible to ordinary solve before specializing to
        # singleton cells. A target payment sees (batch, 1), never (1, D).
        fields = FieldRuntime(plan.fields, plan.fields.input_only(inputs.covariates))
        contexts = plan.contexts()
        grids = {
            g.context: g for g in (sampling.intensity, sampling.payment, sampling.event)
        }
        batch = inputs.batch_size
        template = jnp.zeros(batch, inputs.dtype)
        results = []
        for (source, fn, kind, task), label in zip(calls, labels, strict=True):

            def check_point(context):
                clock = context.clock(t, plan.step_size)
                d = context.clamp(template[:, None])
                value = fields.evaluate(fn, context, clock, d)
                return _broadcast_point_output(value, batch, label)

            found = (
                contexts.intensities[source] if task is None else contexts.tasks[task]
            )
            for context in sorted(found, key=repr):
                if context.kind != "grid":
                    check_point(context)
                    continue
                samples = grids[context]
                clock = context.clock(t, plan.step_size)
                d = samples.durations
                value = fields.evaluate(fn, context, clock, d)
                _broadcast_grid_output(value, (batch, d.shape[-1]), label)
                results.append(value)
            if kind == _KIND_DURATION_EVENT:
                # Duration targets already force retained cells.
                results.append(t)

        mid = sampling.payment.context.clock(t, plan.step_size)
        for w, phase in zip(weights, phases):
            _evaluate_weight(w, t if phase == "left" else mid, fields, template, phase)
        for view in plan.views:
            _evaluate_weight(view.weight, mid, fields, template, "mid")
            _evaluate_weight(view.weight, t, fields, template, "left")
        return tuple(results)

    uniform = _uniform_grid_outputs(grid, scalar)
    varying = {call[0] for call, flag in zip(calls, uniform, strict=True) if not flag}
    if config.allow_uniform_states:
        marginal |= frozenset(
            i
            for i, row in enumerate(plan.rows)
            if not row.duration_targets and i not in varying and i not in empty
        )
    expr, prepared = trace_cell(plan, inputs, calls, weights, labels)
    labels.extend(
        f"Weight for task {task}" for _, terms in components for task, _ in terms
    )
    labels.extend(f"View {view.name!r} weight" for view in plan.views)
    return rows, empty, marginal, expr, tasks, components, len(calls), prepared, labels

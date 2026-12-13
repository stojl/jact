"""Persistent single-device forward solver for the validated CUDA stack."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from . import _gpu_callbacks as callbacks
from . import _gpu_compat as compat
from ._cashflow_ir import (
    DurationEventSpec,
    ScheduledEventSpec,
    StateRateSpec,
    TotalSource,
    TransitionLumpSpec,
    TransitionPayment,
)
from ._derived import FieldRuntime
from ._physical import Stage, gpu_stages, state_storage, storage
from ._planning import OutputLeaf, SolverPlan, _SolveInputs, seed_point_mass
from ._tracing import transformed
from .initial_distribution import _CanonicalDistribution
from .probability import (
    Density,
    DensityProbability,
    Full,
    MarginalComponents,
    PointMass,
    Tail,
)
from .solver import (
    _KIND_DURATION_EVENT,
    _KIND_SCHEDULED_EVENT,
    _KIND_STATE_RATE,
    _KIND_TRANSITION_LUMP,
    _add_cashflow_contribution,
    _add_inflow,
    _broadcast_grid_output,
    _broadcast_vector_output,
    _compute_duration_events,
    _compute_scheduled_events,
    _evaluate_weight,
    _evaluation_layout,
    _point_event_index,
    _sampled_grid,
    _SolverResult,
    _source_value,
    _split_midpoint_inflow,
    _survive_density,
    _survive_marginal,
    _transfer_factor,
    _uniform_grid_outputs,
)

_KINDS = {
    StateRateSpec: _KIND_STATE_RATE,
    TransitionLumpSpec: _KIND_TRANSITION_LUMP,
    ScheduledEventSpec: _KIND_SCHEDULED_EVENT,
    DurationEventSpec: _KIND_DURATION_EVENT,
}


def _event_operands(plan, inputs, points):
    """Resolve input-only clocks once. Invalid indices never match a step or cell."""
    fields = plan.fields.input_only(inputs.covariates)
    dt, steps = plan.step_size, plan.config.n_steps
    scheduled = _compute_scheduled_events(plan.components, dt, fields)
    targets = _compute_duration_events(plan.components, dt, fields)
    result = {}

    def vector(value, label):
        return _broadcast_vector_output(value, (inputs.batch_size,), label)

    for component, clock, event in zip(plan.components, scheduled, targets):
        if clock is not None:
            time = vector(clock.event_time, "Scheduled event time")
            index = vector(clock.event_index, "Scheduled event index")
            trigger = jnp.where((time >= 0) & (index < steps), index, -1)
            for payment in component.payments:
                result[payment.task_id] = trigger
        if event is not None:
            for target in event.targets:
                index = vector(target.at_duration_index, "Duration event index")
                duration = vector(
                    target.effective_at_duration, "Effective duration event target"
                )
                valid = (vector(target.at_duration, "Duration event target") >= 0) & (
                    index < steps
                )
                trigger = None
                if target.state_index in points:
                    initial = points[target.state_index][1]
                    trigger = jnp.where(
                        valid, _point_event_index(duration, initial, dt), -1
                    )
                cell = jnp.where(valid & (index < plan.config.width), index, -1)
                result[target.task_id] = cell, duration, trigger
    return result


def _specialize(plan, inputs):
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
            calls.append((i, matrix[i][target]))
            labels.append(f"Intensity {names[i]!r} -> {names[target]!r}")
        rows.append(tuple(edges))

    # A task identifies a payment core at one state or transition. Components
    # sharing a task differ only by their duration-independent weights.
    tasks = {}
    weights = []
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
                if not isinstance(a, TransitionPayment):
                    source, edge = a.state_index, None
                else:
                    source, edge = a.source_index, a.hazard_slot
                tasks[a.task_id] = (source, edge, len(calls))
                calls.append((source, a.payment))
                labels.append(a.label)
            terms.append((a.task_id, len(weights)))
            weights.append(a.weight)
        components.append((kind, terms))
    weights.extend(view.weight for view in plan.views)

    def samples(t, d, values, batch=1):
        fields = FieldRuntime(plan.fields, plan.fields.input_only(values))
        results = tuple(
            fields.evaluate(fn, ("grid", "mid"), t, d) for _, fn in calls
        )
        for value in results:
            _broadcast_grid_output(value, (batch, d.shape[-1]), "Grid callable output")
        template = jnp.zeros(batch, jnp.float32)
        return results + tuple(
            _evaluate_weight(w, t, fields, template, "mid") for w in weights
        )

    scalar = jax.ShapeDtypeStruct((), jnp.float32)

    @jax.jit
    def grid(t):
        return samples(t, inputs.duration_mid, inputs.covariates, inputs.batch_size)

    uniform = _uniform_grid_outputs(grid, scalar)
    varying = {i for (i, _), flag in zip(calls, uniform) if not flag}
    if config.allow_uniform_states:
        marginal |= frozenset(
            i
            for i, row in enumerate(plan.rows)
            if not row.duration_targets and i not in varying and i not in empty
        )
    leaves, structure = jax.tree.flatten(inputs.covariates)
    singleton = [
        jax.ShapeDtypeStruct((1, *x.shape[1:]) if x.ndim else (), x.dtype)
        for x in leaves
    ]

    def cell(t, d, *args):
        return samples(t, d, structure.unflatten(args))

    expr = jax.make_jaxpr(cell)(
        scalar, jax.ShapeDtypeStruct((1, 1), jnp.float32), *singleton
    )
    labels.extend(
        f"Weight for task {task}" for _, terms in components for task, _ in terms
    )
    labels.extend(f"View {view.name!r} weight" for view in plan.views)
    callbacks.validate(expr.jaxpr, labels)
    return rows, empty, marginal, expr, tasks, components, len(calls)


def _assemble_probability(plan, buffers):
    if plan.output in (Density, DensityProbability) or plan.snapshots:
        return buffers[()]
    if plan.probability_disabled:
        return None
    result = {}
    for path, values in buffers.items():
        if len(path) == 1:
            result[path[0]] = values
        else:
            result.setdefault(path[0], {})[path[1]] = values
    return result


@jax.tree_util.register_static
@dataclass(frozen=True)
class _Layout:
    storage: tuple[str, ...]
    stages: tuple[Stage, ...]


def solve(
    plan: SolverPlan, inputs: _SolveInputs, *, automatic=False, record_logs=False
) -> tuple[_SolverResult, _Layout]:
    rows, empty, marginal, expr, tasks, components, weight_start = _specialize(
        plan, inputs
    )
    pl, params = compat.pallas_api()
    program = expr.jaxpr
    steps, record = plan.config.n_steps, plan.record_every
    dt = plan.step_size
    n = inputs.batch_size
    states = plan.reduced.reachable_states
    intensity_limit = plan.config.intensity_limit
    payment_limit = plan.config.payment_limit
    n_hazards = sum(len(row) for row in rows)
    split = bool(tasks) and intensity_limit != payment_limit
    cells = plan.config.width
    compressed = cells < steps
    write_grid = plan.output in (Density, Full)
    write_tail = plan.output is Tail or (
        plan.output is Full and plan.config.probability_limit is not None
    )
    density_key = ("density",) if plan.output in (Full, MarginalComponents) else ()
    tail_key = ("tail", "mass") if plan.output is Full else ("mass",)
    initial = inputs.initial
    points = {}
    for i, row in enumerate(plan.rows):
        index = row.point_index
        if index is not None:
            point = seed_point_mass(
                initial.masses[index], initial.durations[index], n, inputs.dtype
            )
            points[i] = (point.initial_value, point.d_0)
    point_keys = {
        i: (states[i],) if plan.output is PointMass else ("point_mass", states[i])
        for i in points
        if plan.output in (PointMass, Full, MarginalComponents)
    }
    moving = tuple(i for i in range(len(rows)) if i not in empty | marginal)

    if automatic:
        _check_envelope(plan, inputs, rows, moving, tasks, expr)
    event_kinds = {
        task: kind
        for kind, terms in components
        if kind >= _KIND_SCHEDULED_EVENT
        for task, _ in terms
    }
    events = _event_operands(plan, inputs, points) if event_kinds else {}
    fields, constants, points, events = compat.forward(
        (jax.tree.leaves(inputs.covariates), expr.consts, points, events)
    )

    def kernel(
        fields,
        constants,
        seeds,
        grid,
        payment_grid,
        left_grid,
        event_refs,
        previous,
        out,
        streams,
        checkpoint,
        pv,
        *,
        start,
        end,
        width,
    ):
        p = pl.program_id(0)
        sample = callbacks.bind(program, p, fields, constants)
        slot = jnp.arange(width, dtype=jnp.int32)
        zero = jnp.float32(0)
        seeds = {i: (a[p], d[p]) for i, (a, d) in seeds.items()}

        timings = jax.tree.map(lambda ref: ref[p], event_refs)

        def initialize(shape):
            if shape.ndim == 1:
                return zero
            return jnp.zeros(width, jnp.float32)

        def restore(ref):
            if ref.ndim == 1:
                return ref[p]
            return jnp.where(slot <= start, ref[p, jnp.minimum(slot, start)], zero)

        init = (
            jax.tree.map(restore, previous)
            if start
            else jax.tree.map(initialize, layout)
        )

        def step(local, carry):
            i = local + start
            cohorts, totals, logs, amounts = carry
            t = jax.lax.div(i, record) * (record * dt) + jax.lax.rem(i, record) * dt
            tm = t + 0.5 * dt
            # Gather the reference linspace midpoints, including at jumps.
            # Slots for future arrivals have zero mass and a valid duration.
            age = ((i - slot) & (width - 1)) if compressed else i - slot
            grid_index = jnp.minimum(age, cells) if compressed else jnp.maximum(age, 0)

            def at_grid(index):
                values = sample(tm, grid[index])
                if split:
                    payments = sample(tm, payment_grid[index])
                    return values[:n_hazards] + payments[n_hazards:]
                return values

            def limited(d, limit):
                return d if limit is None else jnp.minimum(d, limit)

            # A cutoff already present in linspace can differ by one ulp
            # from float32(limit). Reuse the grid result for older points,
            # including when the callback jumps exactly at this duration.
            def threshold(t, samples, index):
                return None if index is None else sample(t, samples[index])

            hazard_cut = threshold(tm, grid, hazard_index)
            payment_cut = (
                threshold(tm, payment_grid, payment_index) if split else hazard_cut
            )
            left_cut = threshold(t, left_grid, left_index)

            def point_sample(t, d, limit, cutoff):
                values = sample(t, limited(d, limit))
                if cutoff is None:
                    return values
                return tuple(
                    jnp.where(d >= limit, at_limit, value)
                    for at_limit, value in zip(cutoff, values)
                )

            grid_values = jax.vmap(at_grid)(grid_index) if moving else ()
            first = at_grid(0)
            raw = [zero] * len(rows)
            chained = [zero] * len(rows)
            next_logs = {}
            survivors = {}
            remaining = {}
            density_flows = {}
            point_flows = {}
            inflow_flows = {}

            def hazards(row, values):
                h = tuple(jnp.maximum(dt * values[k], 0.0) for _, k in row)
                total = sum(h, zero)
                return h, total, _transfer_factor(total)

            # Accumulate all raw arrivals before computing any chained exit.
            for s, row in enumerate(rows):
                if s not in empty:
                    compact = s in marginal
                    values = first if compact else grid_values
                    h, total, factor = hazards(row, values)
                    mass = totals[s][0] + totals[s][1] if compact else cohorts[s]
                    density_flows[s] = mass, values, h, total, factor
                    for (target, _), rate in zip(row, h):
                        raw[target] += jnp.sum(mass * (rate * factor))
                    if compact:
                        remaining[s] = (
                            _survive_marginal(totals[s][0], totals[s][1], total)
                            if row
                            else totals[s]
                        )
                    else:
                        survivors[s] = _survive_density(mass, total)
                if s in seeds:
                    initial_mass, duration = seeds[s]
                    d = duration + t + 0.5 * dt
                    values = point_sample(tm, d, intensity_limit, hazard_cut)
                    if tasks:
                        payments = point_sample(
                            tm, duration + tm, payment_limit, payment_cut
                        )
                        values = values[:n_hazards] + payments[n_hazards:]
                    h, total, factor = hazards(row, values)
                    point = initial_mass * jnp.exp(logs[s])
                    for (target, _), rate in zip(row, h):
                        raw[target] += point * rate * factor
                    next_logs[s] = logs[s] - total
                    point_flows[s] = point, values, h, total, factor

            arrivals = {}
            for s, row in enumerate(rows):
                if s in empty:
                    continue
                h, total, _ = hazards(row, first)
                half = 0.5 * total
                factor = _transfer_factor(half)
                inflow_flows[s] = h, factor
                arrivals[s] = raw[s] * jnp.exp(-half)
                for (target, _), rate in zip(row, h):
                    chained[target] += raw[s] * (0.5 * rate) * factor

            contributions = {}
            left_values = left_cells = ()
            if event_kinds:
                left_values = sample(t, left_grid[0])
                left_cells = (
                    jax.vmap(lambda d: sample(t, d))(left_grid[grid_index])
                    if moving and _KIND_SCHEDULED_EVENT in event_kinds.values()
                    else ()
                )
            if tasks:
                # Chained exits pay at duration zero. Surviving new arrivals
                # earn only the second half of a state rate.
                entry = (
                    first
                    if payment_limit is not None
                    else sample(tm, grid[grid.shape[0] - 2])
                )
                exit_values = sample(tm, grid[grid.shape[0] - 1])
                for task, (s, edge, k) in tasks.items():
                    value = zero
                    if event_kinds.get(task) == _KIND_SCHEDULED_EVENT:
                        if s in density_flows:
                            values = left_values if s in marginal else left_cells
                            value = jnp.sum(density_flows[s][0] * values[k])
                        if s in point_flows:
                            value += (
                                point_flows[s][0]
                                * point_sample(
                                    t, seeds[s][1] + t, payment_limit, left_cut
                                )[k]
                            )
                        contributions[task] = jnp.where(timings[task] == i, value, zero)
                        continue
                    if event_kinds.get(task) == _KIND_DURATION_EVENT:
                        cell, target, trigger = timings[task]
                        if s in moving:
                            value = jnp.sum(
                                jnp.where((cell >= 0) & (age == cell), cohorts[s], zero)
                            )
                        if s in point_flows:
                            value += jnp.where(trigger == i, point_flows[s][0], zero)
                        contributions[task] = (
                            value * sample(t, limited(target, payment_limit))[k]
                        )
                        continue
                    if s in density_flows:
                        mass, values, rates, total, factor = density_flows[s]
                        if edge is None:
                            value = dt * jnp.sum(
                                mass * jnp.exp(-0.5 * total) * values[k]
                            )
                        else:
                            value = jnp.sum(mass * rates[edge] * factor * values[k])
                    if s in point_flows:
                        point, values, rates, total, factor = point_flows[s]
                        if edge is None:
                            mid = seeds[s][0] * jnp.exp(logs[s] - 0.5 * total)
                            value += dt * mid * values[k]
                        else:
                            value += point * rates[edge] * factor * values[k]
                    if s in inflow_flows:
                        rates, factor = inflow_flows[s]
                        if edge is None:
                            value += 0.5 * dt * arrivals[s] * entry[k]
                        else:
                            value += (
                                raw[s] * (0.5 * rates[edge]) * factor * exit_values[k]
                            )
                    contributions[task] = value
            if plan.views:

                def aggregate(event, values):
                    weights = values[weight_start:]
                    by_state = (zero,) * len(rows)
                    by_kind = (zero,) * 4
                    by_component = []
                    for kind, terms in components:
                        subtotal = zero
                        if (kind >= _KIND_SCHEDULED_EVENT) == event:
                            for task, w in terms:
                                subtotal, by_state, by_kind = (
                                    _add_cashflow_contribution(
                                        subtotal,
                                        by_state,
                                        by_kind,
                                        state_index=tasks[task][0],
                                        kind=kind,
                                        contribution=contributions[task] * weights[w],
                                    )
                                )
                        by_component.append(subtotal)
                    return tuple(
                        tuple(
                            _source_value(
                                source, tuple(by_component), by_state, by_kind
                            )
                            * weight
                            for source in view.sources
                        )
                        for view, weight in zip(plan.views, weights[-len(plan.views) :])
                    )

                step_values = aggregate(False, first)
                if event_kinds:
                    step_values = jax.tree.map(
                        jnp.add, step_values, aggregate(True, left_values)
                    )
                amounts = jax.tree.map(jnp.add, amounts, step_values)

            for s in moving:
                left, right = _split_midpoint_inflow(arrivals[s])
                alive = survivors[s]
                if compressed:
                    # Keep age K as the tail. Its survivors join the next
                    # oldest cohort before the ring advances to the next step.
                    old_tail = jnp.sum(jnp.where(age == cells, alive, zero))
                    alive = jnp.where(age < cells, alive, zero)
                    alive += jnp.where(age == cells - 1, old_tail, zero)
                survivors[s] = jnp.where(
                    slot == ((i + 1) & (width - 1)),
                    left + chained[s],
                    jnp.where(age == 0, alive + right, alive),
                )
            for s in marginal:
                remaining[s] = _add_inflow(
                    remaining[s][0], remaining[s][1], arrivals[s] + chained[s]
                )

            emit = jax.lax.rem(i + 1, record) == 0
            if streams:

                @pl.when(emit)
                def save_cashflows():
                    k = jax.lax.div(i, record) - start // record
                    for idx, refs in streams.items():
                        for ref, amount in zip(refs, amounts[idx]):
                            ref[k, p] = amount

                amounts = tuple(
                    leaves
                    if view.terminal
                    else tuple(jnp.where(emit, zero, amount) for amount in leaves)
                    for leaves, view in zip(amounts, plan.views)
                )
            if out:

                @pl.when(emit)
                def save():
                    k = jax.lax.div(i, record) - start // record
                    duration = (i + 1 - slot) & (width - 1)
                    for s in range(len(rows)):
                        point = zero
                        if s in seeds:
                            point = seeds[s][0] * jnp.exp(next_logs[s])
                            if s in point_keys:
                                out[point_keys[s]][k, p] = point
                                if record_logs:
                                    out[("logs", states[s])][k, p] = next_logs[s]
                        if write_grid:
                            values = survivors[s]
                            if not compressed:
                                # The last step can leave an extra cohort at
                                # age n_steps. Merge it into the final cell.
                                overflow = jnp.sum(
                                    jnp.where(duration == cells, values, zero)
                                )
                                values += jnp.where(
                                    duration == cells - 1, overflow, zero
                                )
                            compat.masked_store(
                                out[density_key],
                                (k, p, s, duration),
                                values,
                                mask=duration < cells,
                            )
                        elif plan.snapshots or plan.output in (
                            DensityProbability,
                            MarginalComponents,
                        ):
                            mass = zero
                            if s in marginal:
                                mass = remaining[s][0] + remaining[s][1]
                            elif s in moving:
                                mass = jnp.sum(survivors[s])
                            out[density_key][k, p, s] = (
                                mass + point if plan.snapshots else mass
                            )
                        if write_tail:
                            out[tail_key][k, p, s] = (
                                jnp.sum(
                                    jnp.where(duration == cells, survivors[s], zero)
                                )
                                if compressed
                                else zero
                            )

            return survivors, remaining, next_logs, amounts

        final = jax.lax.fori_loop(0, end - start, step, init)
        for idx, refs in pv.items():
            for ref, amount in zip(refs, final[-1][idx]):
                ref[p] = amount
        if checkpoint is not None:

            def store(ref, value):
                if ref.ndim == 1:
                    ref[p] = value
                else:
                    ref[p, slot] = value

            jax.tree.map(store, checkpoint, final)

    def durations(d, offset, limit):
        layout = _evaluation_layout(storage(plan), dt, offset, limit)
        if layout is None:
            return d.reshape(-1), None
        compact = _sampled_grid(d, layout)
        samples = compact[0, jnp.asarray(layout.gather, jnp.int32)]
        return samples, layout.threshold_output_index

    grid_samples, hazard_index = durations(inputs.duration_mid, 0.5, intensity_limit)
    payment_samples, payment_index = (
        durations(inputs.duration_mid, 0.5, payment_limit) if split else (None, None)
    )
    left_samples, left_index = (
        durations(inputs.duration_left, 0.0, payment_limit)
        if events else (None, None)
    )
    if tasks:
        grid_samples = jnp.concatenate((grid_samples, jnp.array([0.5 * dt, 0.0])))
    leaves = plan.probability_leaves()
    assert leaves is not None
    if record_logs:
        # The snapshot experiment needs actual logs even for zero initial
        # mass and survival probabilities that have underflowed to zero.
        assert plan.output is Full
        leaves += tuple(OutputLeaf(("logs", states[s]), "snapshot") for s in points)
    history = {
        leaf.path: [jnp.zeros((1, n, *leaf.dimensions), jnp.float32)] for leaf in leaves
    }
    if plan.snapshots:
        zero = jnp.zeros(n, jnp.float32)
        history[()] = [
            jnp.stack(
                [points[i][0] if i in points else zero for i in range(len(rows))],
                axis=-1,
            )[None]
        ]
    for s, path in point_keys.items():
        history[path] = [points[s][0][None]]
    duration_key = ("tail", "duration") if plan.output is Full else ("duration",)
    if write_tail:
        history[duration_key] = [
            jnp.full(
                (plan.records + 1, n, len(rows)),
                plan.config.probability_limit or 0.0,
                jnp.float32,
            )
        ]
    scalar = jax.ShapeDtypeStruct((n,), jnp.float32)
    previous = None
    pv = {}
    streamed = {i: [] for i, v in enumerate(plan.views) if not v.terminal}
    accumulators = tuple((scalar,) * len(v.sources) for v in plan.views)
    physical = _Layout(
        state_storage(plan, empty, marginal), gpu_stages(plan, bool(moving))
    )
    for start, end, width, count, warps in physical.stages:
        output = {
            leaf.path: jax.ShapeDtypeStruct((count, n, *leaf.dimensions), jnp.float32)
            for leaf in leaves
            if count and not (write_tail and leaf.path == duration_key)
        }
        layout = (
            {s: jax.ShapeDtypeStruct((n, width), jnp.float32) for s in moving},
            {s: (scalar, scalar) for s in marginal},
            {s: scalar for s in points},
            accumulators,
        )
        stream_shape = {
            i: (jax.ShapeDtypeStruct((count, n), jnp.float32),)
            * len(plan.views[i].sources)
            for i in streamed
            if count
        }
        terminal_shape = {
            i: accumulators[i]
            for i, v in enumerate(plan.views)
            if v.terminal and end == steps
        }
        prob, streams, previous, pv = pl.pallas_call(
            partial(kernel, start=start, end=end, width=width),
            grid=(n,),
            out_shape=(
                output,
                stream_shape,
                layout if end < steps else None,
                terminal_shape,
            ),
            compiler_params=params(num_warps=warps),
        )(
            fields,
            constants,
            points,
            grid_samples,
            payment_samples,
            left_samples,
            events,
            previous,
        )
        for idx, stream_values in streams.items():
            streamed[idx].append(stream_values)
        for path, values in prob.items():
            history[path].append(values)
    result = _SolverResult(
        _assemble_probability(
            plan, {k: jnp.concatenate(v) for k, v in history.items()}
        ),
        tuple(
            None
            if view.terminal
            else jax.tree.map(lambda *xs: jnp.concatenate(xs), *streamed[i])
            for i, view in enumerate(plan.views)
        )
        if plan.has_cashflows
        else None,
        tuple(pv.get(i, ()) for i in range(len(plan.views)))
        if plan.has_cashflows
        else None,
    )
    return result, physical


def auto_exclusion(plan: SolverPlan, inputs: _SolveInputs) -> str | None:
    config = plan.config
    if any(
        limit is not None
        for limit in (
            config.intensity_limit,
            config.payment_limit,
            config.probability_limit,
        )
    ):
        return "Duration limits require explicit Pallas selection."
    if not (plan.snapshots or (plan.probability_disabled and plan.views)):
        return "Probability output outside the automatic selection criteria."
    if plan.has_cashflows and not (
        all(isinstance(c, (StateRateSpec, TransitionLumpSpec)) for c in plan.components)
        and len(plan.views) == 1
        and plan.views[0].terminal
        and plan.views[0].sources == (TotalSource(),)
    ):
        return "Automatic cashflow selection requires a terminal Total."
    reason = compat.auto_exclusion()
    if reason:
        return reason
    if jax.local_devices()[0].device_kind != "NVIDIA RTX A4000":
        return "GPU performance has only been measured on the RTX A4000."
    if (inputs.batch_size, plan.config.n_steps, plan.step_size) != (8192, 360, 1 / 12):
        return "Batch size or time grid outside the automatic selection criteria."
    if plan.record_every != (12 if plan.has_cashflows else 1):
        return "Recording interval outside the automatic selection criteria."
    return None


def _check_envelope(plan, inputs, rows, moving, tasks, expr):
    """Bound auto selection to the recurring two-row, one-sink measurements."""
    features = jax.tree.leaves(inputs.covariates)
    active = set(moving)
    expected = set(range(len(rows)))
    if not (
        len(rows) == 3
        and len(active) == 2
        and all({t for t, _ in rows[s]} == expected - {s} for s in active)
        and all(not rows[s] for s in expected - active)
        and active
        == {plan.reduced.reachable_states.index(s) for s in inputs.initial.states}
        and len(features) == 1
        and features[0].shape == (inputs.batch_size,)
        and features[0].dtype == jnp.float32
        and not plan.fields.nodes
        and not expr.consts
        and callbacks.measured_operations(expr.jaxpr, bool(tasks))
    ):
        raise callbacks.Unsupported("Unmeasured graph or callback workload.")
    if plan.has_cashflows and not (
        len(plan.views) == 1
        and len(plan.components) == 2
        and len(tasks) == 3
        and sum(edge is None for _, edge, _ in tasks.values()) == 1
        and all(
            s in active and (edge is None or rows[s][edge][0] not in active)
            for s, edge, _ in tasks.values()
        )
    ):
        raise callbacks.Unsupported("Unmeasured terminal payment workload.")


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _compiled(plan, states, n, automatic, masses, durations, grid, left, values):
    initial = _CanonicalDistribution(states, masses, durations, n)
    inputs = _SolveInputs(initial, n, grid.dtype, grid, left, values)
    return solve(plan, inputs, automatic=automatic)


def _arguments(plan, inputs, automatic):
    initial = inputs.initial
    return (
        plan,
        initial.states,
        inputs.batch_size,
        automatic,
        initial.masses,
        initial.durations,
        inputs.duration_mid,
        inputs.duration_left,
        inputs.covariates,
    )


def check(plan, inputs, automatic=False):
    if transformed():
        return jax.eval_shape(lambda: solve(plan, inputs, automatic=automatic)[1])
    return _compiled.eval_shape(*_arguments(plan, inputs, automatic))[1]


def run(plan, inputs, automatic=False):
    if transformed():
        return solve(plan, inputs, automatic=automatic)[0]
    return _compiled(*_arguments(plan, inputs, automatic))[0]

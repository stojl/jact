"""Persistent single-device forward solver for the validated CUDA stack."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import _gpu_callbacks as callbacks
from . import _gpu_compat as compat
from ._cashflow_ir import StatePayment
from ._derived import FieldRuntime
from .initial_distribution import _CanonicalDistribution
from .solver import (
    SolverPlan,
    _add_inflow,
    _broadcast_grid_output,
    _compact_density_states,
    _evaluate_weight,
    _seed_point_mass,
    _SolveInputs,
    _SolverResult,
    _split_midpoint_inflow,
    _survive_density,
    _survive_marginal,
    _transfer_factor,
    _uniform_grid_outputs,
)


def _specialize(plan, inputs):
    """Trace the logical grid for validation, then lower one policy and cell."""
    matrix = plan.reduced.solver_matrix
    empty, marginal = _compact_density_states(matrix, plan.components)
    rows = []
    calls = []
    for i, row in enumerate(matrix):
        edges = []
        for target, fn in enumerate(row):
            if fn is not None:
                edges.append((target, len(calls)))
                calls.append((i, fn))
        rows.append(tuple(edges))

    # A task identifies a payment core at one state or transition. Components
    # sharing a task differ only by their duration-independent weights.
    tasks = {}
    weights = []
    components = []
    for component in plan.components:
        terms = []
        for a in component.payments:
            if a.task_id not in tasks:
                if isinstance(a, StatePayment):
                    source, edge = a.state_index, None
                else:
                    source, edge = a.source_index, a.hazard_slot
                tasks[a.task_id] = (source, edge, len(calls))
                calls.append((source, a.payment))
            terms.append((a.task_id, len(weights)))
            weights.append(a.weight)
        components.append(terms)
    weights.extend(view.weight for view in plan.views)

    def samples(t, d, values, batch=1):
        fields = FieldRuntime(plan.fields, plan.fields.input_only(values))
        kwargs = fields.resolve(("grid", "mid"), t, d)
        results = tuple(jnp.asarray(fn(t, d, **kwargs)) for _, fn in calls)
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
    marginal |= frozenset(range(len(matrix))) - varying - empty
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
    callbacks.validate(expr.jaxpr)
    return rows, empty, marginal, expr, tasks, components, len(calls)


def solve(plan: SolverPlan, inputs: _SolveInputs, *, automatic=False) -> _SolverResult:
    rows, empty, marginal, expr, tasks, components, weight_start = _specialize(
        plan, inputs
    )
    pl, params = compat.pallas_api()
    program = expr.jaxpr
    steps, record = plan.config.n_steps, plan.record_every
    dt = plan.step_size
    n = inputs.batch_size
    states = plan.reduced.reachable_states
    initial = inputs.initial
    points = {}
    for state, mass, duration in zip(initial.states, initial.masses, initial.durations):
        point = _seed_point_mass(mass, duration, n, inputs.dtype)
        points[states.index(state)] = (point.initial_value, point.d_0)
    moving = tuple(i for i in range(len(rows)) if i not in empty | marginal)

    if automatic:
        _check_envelope(plan, inputs, rows, moving, tasks, expr)
    fields, constants, points = compat.forward(
        (jax.tree.leaves(inputs.covariates), expr.consts, points)
    )

    def kernel(
        fields,
        constants,
        seeds,
        grid,
        previous,
        out,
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
            grid_values = (
                jax.vmap(lambda d: sample(tm, d))(grid[jnp.maximum(i - slot, 0)])
                if moving
                else ()
            )
            first = sample(tm, grid[0])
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
                    values = sample(tm, duration + t + 0.5 * dt)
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

            if tasks:
                # Chained exits pay at duration zero. Surviving new arrivals
                # earn only the second half of a state rate.
                entry = sample(tm, grid[steps])
                exit_values = sample(tm, grid[steps + 1])
                contributions = {}
                for task, (s, edge, k) in tasks.items():
                    value = zero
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
                weights = first[weight_start:]
                total_pay = sum(
                    (
                        sum((contributions[k] * weights[w] for k, w in terms), zero)
                        for terms in components
                    ),
                    zero,
                )
                amounts = tuple(
                    amount + total_pay * weight
                    for amount, weight in zip(amounts, weights[-len(amounts) :])
                )

            for s in moving:
                left, right = _split_midpoint_inflow(arrivals[s])
                alive = survivors[s]
                survivors[s] = jnp.where(
                    slot == i + 1,
                    left + chained[s],
                    jnp.where(slot == i, alive + right, alive),
                )
            for s in marginal:
                remaining[s] = _add_inflow(
                    remaining[s][0], remaining[s][1], arrivals[s] + chained[s]
                )

            if out is not None:

                @pl.when(jax.lax.rem(i + 1, record) == 0)
                def save():
                    k = jax.lax.div(i, record) - start // record
                    for s in range(len(rows)):
                        mass = zero
                        if s in marginal:
                            mass = remaining[s][0] + remaining[s][1]
                        elif s in moving:
                            mass = jnp.sum(survivors[s])
                        if s in seeds:
                            mass += seeds[s][0] * jnp.exp(next_logs[s])
                        out[k, p, s] = mass

            return survivors, remaining, next_logs, amounts

        final = jax.lax.fori_loop(0, end - start, step, init)
        if pv is not None:
            for ref, amount in zip(pv, final[-1]):
                ref[p] = amount
        if checkpoint is not None:

            def store(ref, value):
                if ref.ndim == 1:
                    ref[p] = value
                else:
                    ref[p, slot] = value

            jax.tree.map(store, checkpoint, final)

    grid_samples = inputs.duration_mid.reshape(-1)
    if tasks:
        grid_samples = jnp.concatenate((grid_samples, jnp.array([0.5 * dt, 0.0])))
    history = []
    if plan.snapshots:
        zero = jnp.zeros(n, jnp.float32)
        history.append(
            jnp.stack(
                [points[i][0] if i in points else zero for i in range(len(rows))],
                axis=-1,
            )[None]
        )
    scalar = jax.ShapeDtypeStruct((n,), jnp.float32)
    start, width = 0, 64
    previous = None
    pv = ()
    while start < steps:
        end = min(width - 1, steps) if moving else steps
        count = end // record - start // record
        output = (
            jax.ShapeDtypeStruct((count, n, len(rows)), jnp.float32)
            if plan.snapshots and count
            else None
        )
        layout = (
            {s: jax.ShapeDtypeStruct((n, width), jnp.float32) for s in moving},
            {s: (scalar, scalar) for s in marginal},
            {s: scalar for s in points},
            (scalar,) * len(plan.views),
        )
        prob, previous, pv = pl.pallas_call(
            partial(kernel, start=start, end=end, width=width),
            grid=(n,),
            out_shape=(
                output,
                layout if end < steps else None,
                layout[-1] if end == steps and plan.views else None,
            ),
            compiler_params=params(num_warps=min(8, max(1, width // 512))),
        )(fields, constants, points, grid_samples, previous)
        if prob is not None:
            history.append(prob)
        start = end
        width *= 2
    return _SolverResult(
        jnp.concatenate(history) if history else None,
        (None,) * len(plan.views) if plan.views else None,
        tuple((amount,) for amount in pv) if plan.views else None,
    )


def auto_exclusion(plan: SolverPlan, inputs: _SolveInputs) -> str | None:
    reason = compat.auto_exclusion()
    if reason:
        return reason
    if jax.local_devices()[0].device_kind != "NVIDIA RTX A4000":
        return "GPU performance has only been measured on the RTX A4000."
    if (inputs.batch_size, plan.config.n_steps, plan.step_size) != (8192, 360, 1 / 12):
        return "Unmeasured batch size or time grid."
    if plan.record_every != (12 if plan.has_cashflows else 1):
        return "Unmeasured recording interval."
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
    _compiled.eval_shape(*_arguments(plan, inputs, automatic))


def run(plan, inputs, automatic=False):
    return _compiled(*_arguments(plan, inputs, automatic))

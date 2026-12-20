"""Persistent single-device forward solver for the validated CUDA stack."""

from __future__ import annotations

import math
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp

from . import _gpu_callbacks as callbacks
from . import _gpu_compat as compat
from . import _projection
from ._callback_trace import trace_callbacks
from ._cashflow_ir import (
    StateRateSpec,
    TotalSource,
    TransitionLumpSpec,
)
from ._gpu_resources import Layout, plan_resources
from ._local import shared_leaf_mask
from ._planning import (
    DurationOccupancy,
    OccupancySet,
    OutputLeaf,
    PointSource,
    SolverPlan,
    _SolveInputs,
    seed_point_mass,
)
from ._sampling import Context, SamplingPlan
from ._tracing import transformed
from .initial_distribution import _CanonicalDistribution
from .probability import (
    Full,
)
from .solver import (
    _KIND_DURATION_EVENT,
    _KIND_SCHEDULED_EVENT,
    _add_cashflow_contribution,
    _add_inflow,
    _broadcast_vector_output,
    _compute_duration_events,
    _compute_scheduled_events,
    _point_event_index,
    _SolverResult,
    _source_value,
    _split_midpoint_inflow,
    _survive_density,
    _survive_marginal,
    _transfer_factor,
)

# Grid payment tasks from which each step evaluates their rates by chunks.
CHUNKED_TASKS = 16
# Hazards on duration grids from which the cohorts are kept in memory and
# each step evaluates every grid output by chunks of lanes ...
CHUNKED_HAZARDS = 16
# ... in stages holding at least this many cohort elements per thread. A
# stage that fits in one chunk would only add memory traffic.
CHUNKED_ELEMENTS = 2
# Projected rates from which an exposure row pays in a sweep with the
# cohorts in memory (see ``_projection``).
PROJECTED_TASKS = 8


def _where(condition, yes, no):
    # JAX 0.7.2 also includes the one-argument tuple in the return type.
    return cast(jax.Array, jnp.where(condition, yes, no))


def _event_operands(plan, inputs, points):
    """Resolve input-only clocks once. Invalid indices never match a step or cell."""
    fields = plan.fields.input_only(inputs.covariates)
    dt, steps = plan.step_size, plan.config.n_steps
    scheduled = _compute_scheduled_events(plan.components, dt, fields, plan.fields)
    targets = _compute_duration_events(plan.components, dt, fields, plan.fields)
    result = {}

    def vector(value, label):
        return _broadcast_vector_output(value, (inputs.batch_size,), label)

    for component, clock, event in zip(plan.components, scheduled, targets):
        if clock is not None:
            time = vector(clock.event_time, "Scheduled event time")
            index = vector(clock.event_index, "Scheduled event index")
            trigger = _where((time >= 0) & (index < steps), index, -1)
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
                    trigger = _where(
                        valid, _point_event_index(duration, initial, dt), -1
                    )
                cell = _where(valid & (index < plan.config.width), index, -1)
                result[target.task_id] = cell, duration, trigger
    return result


def _assemble_probability(plan, buffers):
    if isinstance(plan.probability, OccupancySet):
        # Each buffer already follows its own schedule.
        values = {r.path: buffers[r.path] for r in plan.probability.requests}
        if values.keys() == {()}:
            return values[()]
        return {path[0]: value for path, value in values.items()}
    if plan.snapshots or set(buffers) == {()}:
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


def solve(
    plan: SolverPlan,
    inputs: _SolveInputs,
    *,
    automatic=False,
    record_logs=False,
    devices=(),
    reassociate=False,
    diagnostics=None,
    chunk_payments=None,
    chunk_hazards=None,
    steps_per_pass=None,
) -> tuple[_SolverResult, Layout]:
    """Run the persistent kernel stages.

    ``reassociate`` permits summing eligible state rates and transition
    lumps over steps before applying their rates (``_projection``). With the
    cohorts in memory only exposure rows serving ``PROJECTED_TASKS`` rates
    are kept. ``diagnostics`` receives the chosen ``Projection``.
    ``chunk_payments`` evaluates grid payment rates one chunk of lanes at a
    time inside each step; ``None`` chooses it from the number of grid
    payment tasks. ``chunk_hazards`` keeps the cohorts
    in memory and evaluates hazards, grid payments and event masses one
    chunk of lanes at a time; in those stages it replaces
    ``chunk_payments``. ``True`` applies it to every stage. ``None``
    chooses it from the number of grid hazards and grid payment tasks,
    unless ``chunk_payments`` is given, and then only in stages holding
    ``CHUNKED_ELEMENTS`` cohort elements per thread. ``steps_per_pass``
    advances the cohorts in memory that many steps between one load and one
    store; it is reduced to divide every recording interval, and applies
    only without events or projection and, on a ring, below its cells. One
    step per pass measures the overhead of that path. All five are private
    benchmark hooks.
    """
    sampling = SamplingPlan.build(
        inputs.duration_mid,
        inputs.duration_left,
        plan.step_size,
        plan.config.intensity_limit,
        plan.config.payment_limit,
        plan.config.probability_limit,
    )
    rows, empty, marginal, expr, tasks, components, weight_start, prepared, labels = (
        trace_callbacks(plan, inputs, sampling)
    )
    kinds, prepared = prepared
    callbacks.validate(expr.jaxpr, labels)
    pl, params = compat.pallas_api()
    program = expr.jaxpr
    steps, record = plan.config.n_steps, plan.record_every
    dt = plan.step_size
    n = inputs.batch_size
    states = plan.reduced.reachable_states
    n_hazards = sum(len(row) for row in rows)
    split = bool(tasks) and sampling.intensity.context != sampling.payment.context
    cells = plan.config.width
    compressed = cells < steps
    restriction = (
        plan.probability if isinstance(plan.probability, DurationOccupancy) else None
    )
    occupancy = plan.probability if isinstance(plan.probability, OccupancySet) else None
    schedules = (
        None
        if occupancy is None
        else tuple(
            (r.path, r.minimum, r.stride * record, r.duration_weighted)
            for r in occupancy.requests
        )
    )
    per_unit = 1 if occupancy is None else occupancy.steps_per_unit
    # Leaves and their result paths come from the bound output requirements.
    paths = plan.probability_paths()
    write_grid = "density" in paths
    write_tail = "tail_mass" in paths
    continuous = "continuous_mass" in paths
    density_key = paths.get("density", paths.get("continuous_mass", ()))
    tail_key = paths.get("tail_mass", ("mass",))
    duration_key = paths.get("tail_duration", ("duration",))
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
        r.source.state_index: r.leaf.path
        for r in plan.probability_requirements() or ()
        if isinstance(r.source, PointSource)
    }
    interval = plan.streamed()
    periods = tuple(view.every or record for view in plan.views)
    moving = tuple(i for i in range(len(rows)) if i not in empty | marginal)

    if automatic:
        _check_envelope(plan, inputs, rows, moving, tasks, expr)
    physical = plan_resources(plan, inputs, empty, marginal, program, devices)
    event_kinds = {
        task: kind
        for kind, terms in components
        if kind >= _KIND_SCHEDULED_EVENT
        for task, _ in terms
    }
    projection = None
    if reassociate and tasks and not devices:
        projection = _projection.plan(
            program,
            kinds,
            tasks,
            components,
            weight_start,
            plan.views,
            moving,
            frozenset(event_kinds),
            labels,
        )

    def grid_payments(projected):
        return [
            task
            for task, (s, _, _) in tasks.items()
            if s in moving and task not in event_kinds and task not in projected
        ]

    # Grid payment weights staged per (state, edge), so that rates can be
    # evaluated over a few lanes at a time instead of the whole width.
    grid_tasks = grid_payments(projection.tasks if projection else frozenset())
    # ``True`` keeps every stage's cohorts in memory, ``None`` only stages
    # wider than one chunk (``stage_in_memory``) and ``False`` none.
    forced = chunk_hazards is True
    if chunk_hazards is None:
        # Measured on the RTX A4000 ring: from 16 grid hazards chunking saved
        # 16-83%. With four or eight it saved 6-8% but doubled scratch, since
        # the cohorts otherwise stay in registers. From 16 grid payment tasks
        # the cohort rows replace the staging rows at the same scratch and
        # saved 6-41%. An explicit ``chunk_payments`` keeps the registers.
        chunk_hazards = chunk_payments is None and (
            sum(len(rows[s]) for s in moving) >= CHUNKED_HAZARDS
            or len(grid_tasks) >= CHUNKED_TASKS
        )
    chunk_hazards = bool(chunk_hazards) and bool(moving)
    if projection is not None and chunk_hazards:
        # With the cohorts in memory the sweep is bound by their traffic,
        # and each exposure row adds one more load and store per cell and
        # step. Measured on the RTX A4000 ring, a row pays only from
        # ``PROJECTED_TASKS`` rates; fewer stay in the sweep.
        projection = projection.prune(
            lambda row, served: len(served) >= PROJECTED_TASKS,
            "Too few rates share the exposure row to pay for its traffic.",
        )
        grid_tasks = grid_payments(projection.tasks)
    if projection is not None:
        if diagnostics is not None:
            diagnostics.append(projection)
        if not projection.tasks:
            projection = None
    projected = projection.tasks if projection else frozenset()
    # Exposure rows per state or edge, indexed by duration cell (every cell
    # and the tail if any).
    exposure_rows = projection.rows if projection else ()
    # The exposure row of each projected task.
    task_rows = {task: projection.row(task) for task in projected} if projection else {}
    # The rows of states with an exact initial point, whose exposure is
    # summed one chunk of steps at a time inside the loop.
    series = tuple(r for r, (s, _) in enumerate(exposure_rows) if s in points)

    def stage_in_memory(width, warps):
        # Measured with every stage of 64-512 lanes at one warp: chunking
        # narrow stages too was fastest without a ring and within 5% on rings.
        return chunk_hazards and (
            forced or width // (32 * warps) >= CHUNKED_ELEMENTS
        )

    if chunk_payments is None:
        # Measured on the RTX A4000: from 16 tasks the full-width rates
        # dominate compilation and spill; below 8 staging costs more.
        chunk_payments = len(grid_tasks) >= CHUNKED_TASKS
    # Tasks on duration grids whose cohort sums the hazard sweep accumulates.
    swept_tasks = (
        [task for task in tasks if tasks[task][0] in moving and task not in projected]
        if chunk_hazards
        else []
    )
    staged = {}
    for task in grid_tasks if chunk_payments else ():
        s, edge, _ = tasks[task]
        staged.setdefault((s, edge), len(staged))
    chunked = {
        task: (staged[tasks[task][0], tasks[task][1]], tasks[task][2])
        for task in grid_tasks
        if chunk_payments
    }
    exposure_size = cells + int(compressed)
    block_steps = 0
    if steps_per_pass and chunk_hazards and projection is None and not event_kinds:
        # Records and interval cashflows are written only at block ends.
        block_steps = math.gcd(
            steps_per_pass,
            record,
            *periods,
            *(period for _, _, period, _ in schedules or ()),
        )
        if compressed and block_steps >= cells:
            # Cohorts born in a block must not reach the tail cell.
            block_steps = 0
    events = _event_operands(plan, inputs, points) if event_kinds else {}
    whole = shared_leaf_mask(inputs.covariates, plan.fields.shared)
    fields, constants, points, events = compat.forward(
        (
            jax.tree.leaves(inputs.covariates),
            tuple(callbacks.constants(expr)),
            points,
            events,
        )
    )

    def kernel(
        exposure_in,
        fields,
        constants,
        tables,
        seeds,
        grid,
        payment_grid,
        left_grid,
        event_refs,
        previous,
        exposure,
        staging,
        cohort,
        out,
        streams,
        checkpoint,
        pv,
        *,
        start,
        end,
        width,
        chunk,
        in_memory,
        block,
    ):
        p = pl.program_id(0)
        evaluate = callbacks.bind(program, p, fields, constants, whole)
        slot = jnp.arange(width, dtype=jnp.int32)
        zero = jnp.zeros((), inputs.dtype)
        seeds = {i: (a[p], d[p]) for i, (a, d) in seeds.items()}

        timings = jax.tree.map(lambda ref: ref[p], event_refs)

        def initialize(shape):
            if shape.ndim == 1:
                return zero
            return jnp.zeros(width, inputs.dtype)

        def restore(ref):
            if ref.ndim == 1:
                return ref[p]
            return _where(slot <= start, ref[p, jnp.minimum(slot, start)], zero)

        init = (
            jax.tree.map(restore, previous)
            if start
            else jax.tree.map(initialize, layout)
        )
        # With chunked hazards the cohorts live in memory, one row per state.
        row_of = {s: r for r, s in enumerate(moving)} if in_memory else {}
        if in_memory:
            for s, r in row_of.items():
                cohort[p, r, slot] = init[0][s]
            init = ({}, *init[1:])
            compat.barrier()

        def hazards(row, values):
            h = tuple(jnp.maximum(dt * values[k], 0.0) for _, k in row)
            total = sum(h, zero)
            return h, total, _transfer_factor(total)

        def aggregate(event, values, contributions, scaled=True):
            weights = values[weight_start:]
            by_state = (zero,) * len(rows)
            by_kind = (zero,) * 4
            by_component = []
            for kind, terms in components:
                subtotal = zero
                if (kind >= _KIND_SCHEDULED_EVENT) == event:
                    for task, w in terms:
                        if task not in contributions:
                            continue
                        subtotal, by_state, by_kind = _add_cashflow_contribution(
                            subtotal,
                            by_state,
                            by_kind,
                            state_index=tasks[task][0],
                            kind=kind,
                            contribution=contributions[task] * weights[w],
                        )
                by_component.append(subtotal)
            return tuple(
                tuple(
                    _source_value(source, tuple(by_component), by_state, by_kind)
                    * (weight if scaled else 1)
                    for source in view.sources
                )
                for view, weight in zip(plan.views, weights[-len(plan.views) :])
            )

        def clock(i):
            t = jax.lax.div(i, record) * (record * dt) + jax.lax.rem(i, record) * dt
            # A weak float64 clock lets Triton choose float32 intrinsics.
            # Match the strong scalar used to trace the callback.
            return jnp.asarray(t, dtype=inputs.dtype)

        def samplers(i, t):
            # Sample at step ``i`` with left clock ``t``. The exposure
            # projection also calls these after the loop.
            tm = sampling.intensity.context.clock(t, dt)

            def sample(t, d, index=0, point=False, fixed=None, left=False):
                counts = {}  # Threshold counts per shared threshold array.

                def load(kind, refs):
                    if kind == "global":
                        return refs[0][()]
                    if kind == "policy":
                        return refs[0][p]
                    if kind in ("time", "time_clocks"):
                        return refs[int(left and kind == "time_clocks")][i]
                    if kind == "clocks":
                        return refs[int(left)][p, i]
                    if kind == "policy_time":
                        return refs[0][p, i]
                    if point and kind.startswith("regions"):
                        # Count thresholds below the duration once per shared
                        # array; at a threshold use its own value.
                        breaks, below, at = refs[1], refs[2], refs[3]
                        count = breaks.shape[0]
                        if kind not in counts:
                            less = jnp.zeros_like(d, dtype=jnp.int32)
                            equal = jnp.zeros_like(d, dtype=jnp.bool_)
                            for j in range(count):
                                less += (breaks[j] < d).astype(jnp.int32)
                                equal |= breaks[j] == d
                            counts[kind] = less, equal
                        less, equal = counts[kind]
                        return jnp.where(
                            equal, at[jnp.minimum(less, count - 1)], below[less]
                        )
                    if point:
                        return refs[1][p, i]
                    regional = kind.startswith("regions")
                    if regional and fixed is not None and len(refs) == 5:
                        return refs[4][fixed]
                    if fixed is not None and len(refs) == 3:
                        return refs[2][fixed]
                    return refs[0][index]

                operands = tuple(
                    load(kind, refs) for kind, refs in zip(kinds, tables, strict=True)
                )
                return evaluate(t, d, operands)

            def at_grid(index):
                values = sample(tm, grid[index], index)
                if split:
                    payments = sample(tm, payment_grid[index], index)
                    return values[:n_hazards] + payments[n_hazards:]
                return values

            # A cutoff already present in linspace can differ by one ulp
            # from the cast cutoff. Reuse the grid result for older points,
            # including when the callback jumps exactly at this duration.
            def threshold(t, samples, index):
                return None if index is None else sample(t, samples[index], index)

            hazard_cut = threshold(tm, grid, hazard_index)
            payment_cut = (
                threshold(tm, payment_grid, payment_index) if split else hazard_cut
            )
            left_cut = threshold(t, left_grid, left_index)

            def point_sample(t, d, context, cutoff):
                values = sample(t, context.clamp(d), point=True)
                if cutoff is None:
                    return values
                return tuple(
                    _where(d >= context.limit, at_limit, value)
                    for at_limit, value in zip(cutoff, values)
                )

            def point_values(s, d):
                values = point_sample(tm, d, sampling.intensity.point(s), hazard_cut)
                if split:
                    payments = point_sample(
                        tm, d, sampling.payment.point(s), payment_cut
                    )
                    values = values[:n_hazards] + payments[n_hazards:]
                return values

            return sample, at_grid, point_sample, point_values, left_cut

        def exposed(row, weight, mass, h, total, factor):
            """Exposure of ``mass`` in one step, with view weight ``weight``."""
            if row[1] is None:
                # A state rate earns the midpoint survivors over the step.
                return (dt * weight) * (mass * jnp.exp(-0.5 * total))
            return weight * (mass * (h[row[1]] * factor))

        def sweep(i, t, sample, at_grid, hazards, raw, first):
            """Advance every grid cohort in memory, one chunk of lanes at a time.

            Each lane loads its cohorts, evaluates every callback output once
            for all states and stores its survivors. Raw arrivals are added
            to ``raw``. Return the cohort sums of the swept tasks and, on a
            ring, the survivors leaving the tail cell.
            """
            span = min(chunk, width)
            lanes = jnp.arange(span, dtype=jnp.asarray(i).dtype)
            # Without a ring, slots above the step hold no mass yet.
            count = (
                width // span
                if compressed
                else jnp.minimum(i // span + 1, width // span)
            )
            targets = sorted({target for s in moving for target, _ in rows[s]})
            weight = first[len(first) - len(plan.views)] if projection else None
            scheduled = any(
                event_kinds.get(task) == _KIND_SCHEDULED_EVENT for task in swept_tasks
            )
            keys = (
                [("raw", target) for target in targets]
                + [("task", task) for task in swept_tasks]
                + [("tail", s) for s in moving if compressed]
            )

            def body(c, acc):
                acc = dict(acc)
                j = c * span + lanes
                ages = ((i - j) & (width - 1)) if compressed else i - j
                cell = jnp.minimum(ages, cells) if compressed else jnp.maximum(ages, 0)
                values = jax.vmap(at_grid)(cell)
                lefts = (
                    jax.vmap(lambda q: sample(t, left_grid[q], q))(cell)
                    if scheduled
                    else ()
                )
                flows = {}
                # Issue every load before the first store. The exposure index
                # is not affine in the lane, so the compiler cannot tell the
                # rows apart and would order each load after earlier stores.
                index = jnp.clip(ages, 0, exposure_size - 1)
                masses = {s: cohort[p, r, j] for r, s in enumerate(moving)}
                held = [exposure[p, r, index] for r in range(len(exposure_rows))]
                stores = []
                for r, s in enumerate(moving):
                    mass = masses[s]
                    h, total, factor = hazards(rows[s], values)
                    flows[s] = mass, h, total, factor
                    for (target, _), rate in zip(rows[s], h):
                        acc["raw", target] = acc["raw", target] + mass * (rate * factor)
                    alive = _survive_density(mass, total)
                    if compressed:
                        # Survivors at age K join the next oldest cohort.
                        acc["tail", s] = acc["tail", s] + _where(
                            ages == cells, alive, zero
                        )
                        alive = _where(ages < cells, alive, zero)
                    stores.append((r, alive))
                for r, alive in stores:
                    cohort[p, r, j] = alive
                for r, row in enumerate(exposure_rows):
                    compat.masked_store(
                        exposure,
                        (p, r, index),
                        held[r] + exposed(row, weight, *flows[row[0]]),
                        mask=(ages >= 0) & (ages < exposure_size),
                    )
                for task in swept_tasks:
                    s, edge, k = tasks[task]
                    mass, h, total, factor = flows[s]
                    kind = event_kinds.get(task)
                    if kind == _KIND_SCHEDULED_EVENT:
                        term = mass * lefts[k]
                    elif kind == _KIND_DURATION_EVENT:
                        at = timings[task][0]
                        term = _where((at >= 0) & (ages == at), mass, zero)
                    elif edge is None:
                        term = dt * (mass * jnp.exp(-0.5 * total)) * values[k]
                    else:
                        term = mass * (h[edge] * factor) * values[k]
                    acc["task", task] = acc["task", task] + term
                return acc

            acc = jax.lax.fori_loop(
                0, count, body, {key: jnp.zeros(span, inputs.dtype) for key in keys}
            )
            for target in targets:
                raw[target] += jnp.sum(acc["raw", target])
            swept = {task: jnp.sum(acc["task", task]) for task in swept_tasks}
            tails = {s: jnp.sum(acc["tail", s]) for s in moving if compressed}
            return swept, tails

        def settle(i, arrivals, chained, tails):
            """Add arrivals and the tail to the cohorts the sweep stored."""
            # Other lanes wrote these slots during the sweep.
            compat.barrier()
            current = i & (width - 1)
            for s, r in row_of.items():
                left, right = _split_midpoint_inflow(arrivals[s])
                young = right
                if compressed:
                    oldest = (i - (cells - 1)) & (width - 1)
                    if cells == 1:
                        young = tails[s] + right
                    else:
                        cohort[p, r, oldest] = cohort[p, r, oldest] + tails[s]
                cohort[p, r, current] = cohort[p, r, current] + young
                cohort[p, r, (i + 1) & (width - 1)] = left + chained[s]
            # The next sweep and the outputs read slots from other lanes.
            compat.barrier()

        def at_point(s, j):
            # Every output at the exact point of state ``s`` in step ``j``.
            t = clock(j)
            d = seeds[s][1] + sampling.intensity.context.clock(t, dt)
            return samplers(j, t)[3](s, d)

        def contract_series(i, position, amounts, buffers):
            """Contract the point exposure of the steps up to ``i``."""
            lanes = jnp.arange(chunk, dtype=jnp.asarray(i).dtype)
            j = jnp.minimum(i - position + lanes, i)
            contributions = {}
            for q, r in enumerate(series):
                values = jax.vmap(partial(at_point, exposure_rows[r][0]))(j)
                for task in projected:
                    if task_rows[task] == r:
                        k = tasks[task][2]
                        contributions[task] = jnp.sum(buffers[q] * values[k])
            # Component weights read neither the clock nor the step.
            first = samplers(i, clock(i))[1](0)
            amounts = jax.tree.map(
                jnp.add,
                amounts,
                aggregate(False, first, contributions, scaled=False),
            )
            return amounts, tuple(jnp.zeros(chunk, inputs.dtype) for _ in buffers)

        def record_outputs(i, amounts, next_logs, remaining, survivors):
            """Write the records and interval cashflows due after step ``i``."""

            def density(s):
                # Survivors of a grid state after this step's arrivals.
                return cohort[p, row_of[s], slot] if in_memory else survivors[s]

            emit = jax.lax.rem(i + 1, record) == 0
            if streams:

                def save_interval(idx, refs):
                    period = periods[idx]
                    due = emit if period == record else jax.lax.rem(i + 1, period) == 0

                    @pl.when(due)
                    def save_cashflows():
                        k = jax.lax.div(i, period) - start // period
                        for ref, amount in zip(refs, amounts[idx]):
                            ref[k, p] = amount

                    return tuple(_where(due, zero, amount) for amount in amounts[idx])

                amounts = tuple(
                    save_interval(idx, streams[idx]) if idx in streams else leaves
                    for idx, leaves in enumerate(amounts)
                )
            if out and schedules is not None:
                # Each request writes only its own boundaries. A request
                # without a boundary in this stage has no output buffer.
                held = (i + 1 - slot) & (width - 1)
                held = held if compressed else jnp.minimum(held, cells - 1)
                for path, minimum, period, weighted in schedules:
                    if path not in out:
                        continue

                    @pl.when(jax.lax.rem(i + 1, period) == 0)
                    def save_occupancy(
                        path=path, minimum=minimum, period=period, weighted=weighted
                    ):
                        k = jax.lax.div(i, period) - start // period
                        threshold = (minimum - (i + 1)).astype(inputs.dtype) / per_unit
                        for s in range(len(rows)):
                            mass = zero
                            if s in seeds:
                                mass = seeds[s][0] * jnp.exp(next_logs[s])
                                if weighted:
                                    mass *= (
                                        seeds[s][1]
                                        + (i + 1).astype(inputs.dtype) / per_unit
                                    )
                                if minimum:
                                    mass = _where(seeds[s][1] >= threshold, mass, zero)
                            if s in marginal:
                                mass += remaining[s][0] + remaining[s][1]
                            elif s in moving:
                                values = density(s)
                                if weighted:
                                    values *= held.astype(inputs.dtype) / per_unit
                                if minimum:
                                    values = _where(held >= minimum, values, zero)
                                mass += jnp.sum(values)
                            out[path][k, p, s] = mass

            elif out:

                @pl.when(emit)
                def save():
                    k = jax.lax.div(i, record) - start // record
                    duration = (i + 1 - slot) & (width - 1)
                    for s in range(len(rows)):
                        point = zero
                        if s in seeds:
                            point = seeds[s][0] * jnp.exp(next_logs[s])
                            if restriction is not None:
                                threshold = (restriction.minimum - (i + 1)).astype(
                                    inputs.dtype
                                ) / restriction.steps_per_unit
                                point = _where(seeds[s][1] >= threshold, point, zero)
                            if s in point_keys:
                                out[point_keys[s]][k, p] = point
                                if record_logs:
                                    out[("logs", states[s])][k, p] = next_logs[s]
                        if write_grid:
                            values = density(s)
                            if not compressed:
                                # The last step can leave an extra cohort at
                                # age n_steps. Merge it into the final cell.
                                overflow = jnp.sum(
                                    _where(duration == cells, values, zero)
                                )
                                values += _where(duration == cells - 1, overflow, zero)
                            compat.masked_store(
                                out[density_key],
                                (k, p, s, duration),
                                values,
                                mask=duration < cells,
                            )
                        elif plan.snapshots or continuous:
                            mass = zero
                            if s in marginal:
                                mass = remaining[s][0] + remaining[s][1]
                            elif s in moving:
                                values = density(s)
                                if restriction is not None:
                                    # Fold overflow into the last full-history cell.
                                    age = (
                                        duration
                                        if compressed
                                        else jnp.minimum(duration, cells - 1)
                                    )
                                    values = _where(
                                        age >= restriction.minimum, values, zero
                                    )
                                mass = jnp.sum(values)
                            out[density_key][k, p, s] = (
                                mass + point if plan.snapshots else mass
                            )
                        if write_tail:
                            out[tail_key][k, p, s] = (
                                jnp.sum(_where(duration == cells, density(s), zero))
                                if compressed
                                else zero
                            )
            return amounts

        def step(local, carry):
            i = local + start
            cohorts, totals, logs, amounts, entries, *buffers = carry
            entries = dict(entries)
            position = jax.lax.rem(local, chunk)
            t = clock(i)
            tm = sampling.intensity.context.clock(t, dt)
            # Gather the reference linspace midpoints, including at jumps.
            # Slots for future arrivals have zero mass and a valid duration.
            age = ((i - slot) & (width - 1)) if compressed else i - slot
            grid_index = jnp.minimum(age, cells) if compressed else jnp.maximum(age, 0)

            sample, at_grid, point_sample, point_values, left_cut = samplers(i, t)

            grid_values = (
                jax.vmap(at_grid)(grid_index) if moving and not in_memory else ()
            )
            first = at_grid(0)
            raw = [zero] * len(rows)
            chained = [zero] * len(rows)
            next_logs = {}
            survivors = {}
            remaining = {}
            density_flows = {}
            point_flows = {}
            inflow_flows = {}

            swept, tails = {}, {}
            if in_memory:
                swept, tails = sweep(i, t, sample, at_grid, hazards, raw, first)

            # Accumulate all raw arrivals before computing any chained exit.
            for s, row in enumerate(rows):
                if s not in empty and s not in row_of:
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
                    values = point_values(s, duration + tm)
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
                left_values = sample(t, left_grid[0], left=True)
                left_cells = (
                    jax.vmap(lambda j: sample(t, left_grid[j], j))(grid_index)
                    if moving
                    and not in_memory
                    and _KIND_SCHEDULED_EVENT in event_kinds.values()
                    else ()
                )
            if tasks:
                # Chained exits pay at duration zero. Surviving new arrivals
                # earn only the second half of a state rate.
                entry = (
                    first
                    if sampling.arrival_uses_grid
                    else sample(tm, grid[grid.shape[0] - 2], fixed=0)
                )
                exit_values = sample(tm, grid[grid.shape[0] - 1], fixed=1)
                if projection is not None:
                    # One exposure row per state or edge, indexed by duration
                    # cell. The previous step wrote these slots from other lanes.
                    weight = first[len(first) - len(plan.views)]
                    index = jnp.clip(age, 0, exposure_size - 1)
                    valid = (age >= 0) & (age < exposure_size)
                    if not in_memory:
                        compat.barrier()
                    for r, row in enumerate(exposure_rows):
                        s, edge = row
                        if not in_memory:
                            # The hazard sweep adds grid exposure itself.
                            mass, _, h, total, factor = density_flows[s]
                            held = exposure[p, r, index]
                            compat.masked_store(
                                exposure,
                                (p, r, index),
                                held + exposed(row, weight, mass, h, total, factor),
                                mask=valid,
                            )
                        if edge is None:
                            # Surviving arrivals earn half a step at entry.
                            entries[r] += 0.5 * (dt * weight) * arrivals[s]
                        else:
                            # Chained exits pay at duration zero.
                            h, factor = inflow_flows[s]
                            entries[r] += weight * (raw[s] * (0.5 * h[edge]) * factor)
                    chunk_lanes = jnp.arange(chunk, dtype=jnp.asarray(local).dtype)
                    for q, r in enumerate(series):
                        s, edge = exposure_rows[r]
                        point, _, h, total, factor = point_flows[s]
                        if edge is None:
                            mid = seeds[s][0] * jnp.exp(logs[s] - 0.5 * total)
                            value = (dt * weight) * mid
                        else:
                            value = exposed(
                                exposure_rows[r], weight, point, h, total, factor
                            )
                        buffers[q] = _where(chunk_lanes == position, value, buffers[q])
                chunk_values = {}
                if chunked and not in_memory:
                    # Each lane writes its own weight, then reads other lanes'.
                    compat.barrier()
                    for (s, edge), r in staged.items():
                        mass, _, rates, total, factor = density_flows[s]
                        staging[p, r, slot] = (
                            dt * (mass * jnp.exp(-0.5 * total))
                            if edge is None
                            else mass * (rates[edge] * factor)
                        )
                    compat.barrier()
                    span = min(chunk, width)
                    lanes = jnp.arange(span, dtype=jnp.asarray(i).dtype)
                    # Without a ring, slots above the step hold no mass yet.
                    count = (
                        width // span
                        if compressed
                        else jnp.minimum(i // span + 1, width // span)
                    )

                    def accumulate(c, totals):
                        j = c * span + lanes
                        cell = ((i - j) & (width - 1)) if compressed else i - j
                        cell = (
                            jnp.minimum(cell, cells)
                            if compressed
                            else jnp.maximum(cell, 0)
                        )
                        values = jax.vmap(at_grid)(cell)
                        weights = {r: staging[p, r, j] for r in staged.values()}
                        return {
                            task: totals[task] + weights[r] * values[k]
                            for task, (r, k) in chunked.items()
                        }

                    totals = jax.lax.fori_loop(
                        0,
                        count,
                        accumulate,
                        {task: jnp.zeros(span, inputs.dtype) for task in chunked},
                    )
                    chunk_values = {task: jnp.sum(v) for task, v in totals.items()}
                for task, (s, edge, k) in tasks.items():
                    value = zero
                    if event_kinds.get(task) == _KIND_SCHEDULED_EVENT:
                        if task in swept:
                            value = swept[task]
                        elif s in density_flows:
                            values = left_values if s in marginal else left_cells
                            value = jnp.sum(density_flows[s][0] * values[k])
                        if s in point_flows:
                            value += (
                                point_flows[s][0]
                                * point_sample(
                                    t,
                                    seeds[s][1] + t,
                                    sampling.event.point(s),
                                    left_cut,
                                )[k]
                            )
                        contributions[task] = _where(timings[task] == i, value, zero)
                        continue
                    if event_kinds.get(task) == _KIND_DURATION_EVENT:
                        cell, target, trigger = timings[task]
                        if task in swept:
                            value = swept[task]
                        elif s in moving:
                            value = jnp.sum(
                                _where((cell >= 0) & (age == cell), cohorts[s], zero)
                            )
                        if s in point_flows:
                            value += _where(trigger == i, point_flows[s][0], zero)
                        context = sampling.target(s, task)
                        contributions[task] = (
                            value * sample(t, context.clamp(target))[k]
                        )
                        continue
                    if task in swept:
                        value = swept[task]
                    elif task in chunk_values:
                        value = chunk_values[task]
                    elif s in density_flows and task not in projected:
                        mass, values, rates, total, factor = density_flows[s]
                        if edge is None:
                            value = dt * jnp.sum(
                                mass * jnp.exp(-0.5 * total) * values[k]
                            )
                        else:
                            value = jnp.sum(mass * rates[edge] * factor * values[k])
                    if s in point_flows and task not in projected:
                        point, values, rates, total, factor = point_flows[s]
                        if edge is None:
                            mid = seeds[s][0] * jnp.exp(logs[s] - 0.5 * total)
                            value += dt * mid * values[k]
                        else:
                            value += point * rates[edge] * factor * values[k]
                    if s in inflow_flows and task not in projected:
                        rates, factor = inflow_flows[s]
                        if edge is None:
                            value += 0.5 * dt * arrivals[s] * entry[k]
                        else:
                            value += (
                                raw[s] * (0.5 * rates[edge]) * factor * exit_values[k]
                            )
                    contributions[task] = value
            if plan.views:
                step_values = aggregate(False, first, contributions)
                if event_kinds:
                    step_values = jax.tree.map(
                        jnp.add,
                        step_values,
                        aggregate(True, left_values, contributions),
                    )
                amounts = jax.tree.map(jnp.add, amounts, step_values)

            if in_memory:
                settle(i, arrivals, chained, tails)
            for s in moving if not in_memory else ():
                left, right = _split_midpoint_inflow(arrivals[s])
                alive = survivors[s]
                if compressed:
                    # Keep age K as the tail. Its survivors join the next
                    # oldest cohort before the ring advances to the next step.
                    old_tail = jnp.sum(_where(age == cells, alive, zero))
                    alive = _where(age < cells, alive, zero)
                    alive += _where(age == cells - 1, old_tail, zero)
                survivors[s] = _where(
                    slot == ((i + 1) & (width - 1)),
                    left + chained[s],
                    _where(age == 0, alive + right, alive),
                )
            for s in marginal:
                remaining[s] = _add_inflow(
                    remaining[s][0], remaining[s][1], arrivals[s] + chained[s]
                )

            amounts = record_outputs(i, amounts, next_logs, remaining, survivors)
            if series:
                # Every chunk of steps and at the end of the stage, evaluate
                # the rates at those steps' exact durations, one step per lane.
                # A branch keeps the step loop flat; nesting it in a loop over
                # chunks slowed kernels that keep the cohorts in registers.
                amounts, buffers = jax.lax.cond(
                    (position == chunk - 1) | (i == end - 1),
                    partial(contract_series, i, position),
                    lambda amounts, buffers: (amounts, buffers),
                    amounts,
                    tuple(buffers),
                )
            return survivors, remaining, next_logs, amounts, entries, *buffers

        # Several steps per pass over the cohorts in memory (``block`` > 0).
        # Within a block a stored cohort changes only through its own
        # hazards, so each chunk advances it ``block`` steps between one
        # load and one store. The few cohorts born in the block, and on a
        # ring the survivors moved into the tail, are advanced one step at
        # a time afterwards in a short vector of lanes.
        young_lanes = 1 << block.bit_length()
        targets = sorted({target for s in moving for target, _ in rows[s]} - empty)
        tasks_of = {
            s: [task for task in swept_tasks if tasks[task][0] == s] for s in moving
        }

        def cohort_flows(s, mass, values, raw, paid, reduce, keep=None):
            """Add the step's transfers and payments of ``mass``; return survivors.

            ``reduce`` sums transfers over lanes and ``keep`` payments
            (by default the same).
            """
            keep = keep or reduce
            h, total, factor = hazards(rows[s], values)
            for (target, _), rate in zip(rows[s], h):
                if target in raw:
                    raw[target] = raw[target] + reduce(mass * (rate * factor))
            for task in tasks_of[s]:
                _, edge, k = tasks[task]
                if edge is None:
                    term = dt * (mass * jnp.exp(-0.5 * total)) * values[k]
                else:
                    term = mass * (h[edge] * factor) * values[k]
                paid[task] = paid[task] + keep(term)
            return _survive_density(mass, total)

        def sweep_block(i0, size):
            """Advance the stored cohorts ``size`` steps from step ``i0``.

            Return each target's raw arrivals and each state's survivors
            leaving the ring's tail cell by step of the block, and the
            aggregated payments of the whole block.
            """
            span = min(chunk, width)
            lanes = jnp.arange(span, dtype=jnp.asarray(i0).dtype)
            within = jnp.arange(young_lanes, dtype=lanes.dtype)
            # Without a ring, slots above the first step hold no mass yet.
            count = (
                width // span
                if compressed
                else jnp.minimum(i0 // span + 1, width // span)
            )
            by_step = jnp.zeros(young_lanes, inputs.dtype)

            def body(c, acc):
                j = c * span + lanes
                masses = tuple(cohort[p, r, j] for r in range(len(moving)))

                def advance_chunk(m, inner):
                    masses, raw_steps, tail_steps, amounts = inner
                    i = i0 + m
                    sample, at_grid, *_ = samplers(i, clock(i))
                    ages = ((i - j) & (width - 1)) if compressed else i - j
                    cell = (
                        jnp.minimum(ages, cells) if compressed else jnp.maximum(ages, 0)
                    )
                    values = jax.vmap(at_grid)(cell)
                    raw = {target: zero for target in targets}
                    paid = {task: jnp.zeros(span, inputs.dtype) for task in swept_tasks}
                    tail_steps = dict(tail_steps)
                    alive = []
                    for r, s in enumerate(moving):
                        mass = cohort_flows(
                            s, masses[r], values, raw, paid, jnp.sum, lambda x: x
                        )
                        if compressed:
                            # Survivors at age K leave for the next oldest cohort.
                            tail = jnp.sum(_where(ages == cells, mass, zero))
                            tail_steps[s] = _where(
                                within == m, tail_steps[s] + tail, tail_steps[s]
                            )
                            mass = _where(ages < cells, mass, zero)
                        alive.append(mass)
                    raw_steps = {
                        target: _where(within == m, raw_steps[target] + v, before)
                        for target, before in raw_steps.items()
                        for v in (raw[target],)
                    }
                    if paid:
                        amounts = jax.tree.map(
                            jnp.add, amounts, aggregate(False, at_grid(0), paid)
                        )
                    return tuple(alive), raw_steps, tail_steps, amounts

                masses, *acc = jax.lax.fori_loop(0, size, advance_chunk, (masses, *acc))
                for r, mass in enumerate(masses):
                    cohort[p, r, j] = mass
                return tuple(acc)

            amounts = tuple(
                tuple(jnp.zeros(span, inputs.dtype) for _ in view.sources)
                for view in plan.views
            )
            raw_steps, tail_steps, amounts = jax.lax.fori_loop(
                0,
                count,
                body,
                (
                    {target: by_step for target in targets},
                    {s: by_step for s in moving if compressed},
                    amounts,
                ),
            )
            return raw_steps, tail_steps, jax.tree.map(jnp.sum, amounts)

        def advance(first_block, b, carry):
            """Advance one block of steps and write the records due at its end."""
            _, totals, logs, amounts, entries = carry
            i0 = jnp.maximum((first_block + b) * block, start)
            size = jnp.minimum((first_block + b + 1) * block, end) - i0
            raw_steps, tail_steps, paid = sweep_block(i0, size)
            amounts = jax.tree.map(jnp.add, amounts, paid)
            q = jnp.arange(young_lanes, dtype=jnp.asarray(i0).dtype)

            def substep(m, inner):
                totals, logs, amounts, young, extra = inner
                i = i0 + m
                t = clock(i)
                tm = sampling.intensity.context.clock(t, dt)
                sample, at_grid, _, point_values, _ = samplers(i, t)
                first = at_grid(0)
                due = q == m
                raw = [zero] * len(rows)
                for target, values in raw_steps.items():
                    raw[target] = jnp.sum(_where(due, values, zero))
                chained = [zero] * len(rows)
                swept = {task: zero for task in swept_tasks}
                gathered = dict(enumerate(raw))
                # Cohorts born in this block, at age m - q.
                values = jax.vmap(at_grid)(jnp.maximum(m - q, 0))
                young = {
                    s: cohort_flows(s, young[s], values, gathered, swept, jnp.sum)
                    for s in moving
                }
                if compressed:
                    # Tail survivors moved during this block, at age K.
                    values = at_grid(cells)
                    extra = {
                        s: cohort_flows(
                            s, extra[s], values, gathered, swept, lambda x: x
                        )
                        + jnp.sum(_where(due, tail_steps[s], zero))
                        for s in moving
                    }
                raw = [gathered[s] for s in range(len(rows))]
                remaining = {}
                next_logs = {}
                density_flows = {}
                point_flows = {}
                for s, row in enumerate(rows):
                    if s in marginal:
                        h, total, factor = hazards(row, first)
                        mass = totals[s][0] + totals[s][1]
                        density_flows[s] = mass, first, h, total, factor
                        for (target, _), rate in zip(row, h):
                            raw[target] += mass * (rate * factor)
                        remaining[s] = (
                            _survive_marginal(totals[s][0], totals[s][1], total)
                            if row
                            else totals[s]
                        )
                    if s in seeds:
                        initial_mass, duration = seeds[s]
                        values = point_values(s, duration + tm)
                        h, total, factor = hazards(row, values)
                        point = initial_mass * jnp.exp(logs[s])
                        for (target, _), rate in zip(row, h):
                            raw[target] += point * rate * factor
                        next_logs[s] = logs[s] - total
                        point_flows[s] = point, values, h, total, factor
                arrivals = {}
                inflow_flows = {}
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
                    entry = (
                        first
                        if sampling.arrival_uses_grid
                        else sample(tm, grid[grid.shape[0] - 2], fixed=0)
                    )
                    exit_values = sample(tm, grid[grid.shape[0] - 1], fixed=1)
                    contributions = {}
                    for task, (s, edge, k) in tasks.items():
                        value = swept.get(task, zero)
                        if s in density_flows:
                            mass, values, rates, total, factor = density_flows[s]
                            if edge is None:
                                value = dt * (mass * jnp.exp(-0.5 * total) * values[k])
                            else:
                                value = mass * rates[edge] * factor * values[k]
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
                                    raw[s] * (0.5 * rates[edge]) * factor
                                ) * exit_values[k]
                        contributions[task] = value
                    amounts = jax.tree.map(
                        jnp.add, amounts, aggregate(False, first, contributions)
                    )
                for s in moving:
                    left, right = _split_midpoint_inflow(arrivals[s])
                    young[s] = (
                        young[s]
                        + _where(due, right, zero)
                        + _where(q == m + 1, left + chained[s], zero)
                    )
                for s in marginal:
                    remaining[s] = _add_inflow(
                        remaining[s][0], remaining[s][1], arrivals[s] + chained[s]
                    )
                return remaining, next_logs, amounts, young, extra

            young = {s: jnp.zeros(young_lanes, inputs.dtype) for s in moving}
            extra = {s: zero for s in moving} if compressed else {}
            totals, logs, amounts, young, extra = jax.lax.fori_loop(
                0, size, substep, (totals, logs, amounts, young, extra)
            )
            # Other lanes stored these slots during the sweep.
            compat.barrier()
            slots = (i0 + q) & (width - 1)
            oldest = (i0 + size - cells) & (width - 1)
            for s, r in row_of.items():
                held = cohort[p, r, slots]
                tail = cohort[p, r, oldest] if compressed else zero
                compat.masked_store(
                    cohort, (p, r, slots), held + young[s], mask=q <= size
                )
                if compressed:
                    cohort[p, r, oldest] = tail + extra[s]
            # The next sweep and the outputs read slots from other lanes.
            compat.barrier()
            amounts = record_outputs(i0 + size - 1, amounts, logs, totals, {})
            return {}, totals, logs, amounts, entries

        if block:
            first_block = start // block
            final = jax.lax.fori_loop(
                0, -(-end // block) - first_block, partial(advance, first_block), init
            )
        else:
            final = jax.lax.fori_loop(
                0,
                end - start,
                step,
                (*init, *(jnp.zeros(chunk, inputs.dtype) for _ in series)),
            )[:5]
        amounts = final[3]
        if projection is not None and end == steps:
            compat.barrier()
            # Rates and component weights read neither the clock nor the
            # step. Emit each program once and contract one chunk of lanes
            # at a time.
            sample, at_grid, *_ = samplers(0, zero)
            first = at_grid(0)
            entry = (
                first
                if sampling.arrival_uses_grid
                else sample(zero, grid[grid.shape[0] - 2], fixed=0)
            )
            exit_values = sample(zero, grid[grid.shape[0] - 1], fixed=1)
            entries = final[4]

            def contract(c, totals):
                # Match the loop counter, which is int64 with JAX_ENABLE_X64.
                j = c * chunk + jnp.arange(chunk, dtype=c.dtype)
                index = jnp.minimum(j, exposure_size - 1)
                values = jax.vmap(at_grid)(index)
                by_duration = [
                    _where(j < exposure_size, exposure[p, r, index], zero)
                    for r in range(len(exposure_rows))
                ]
                totals = dict(totals)
                for task in projected:
                    k = tasks[task][2]
                    totals[task] = (
                        totals[task] + by_duration[task_rows[task]] * values[k]
                    )
                return totals

            totals = jax.lax.fori_loop(
                0,
                -(-exposure_size // chunk),
                contract,
                {task: jnp.zeros(chunk, inputs.dtype) for task in projected},
            )
            contributions = {}
            for task in projected:
                _, edge, k = tasks[task]
                at_entry = entry if edge is None else exit_values
                contributions[task] = (
                    jnp.sum(totals[task]) + entries[task_rows[task]] * at_entry[k]
                )
            # The exposure rows already carry the common view weight.
            amounts = jax.tree.map(
                jnp.add,
                amounts,
                aggregate(False, first, contributions, scaled=False),
            )
        for idx, refs in pv.items():
            for ref, amount in zip(refs, amounts[idx]):
                ref[p] = amount
        if checkpoint is not None:
            if in_memory:
                final = ({s: cohort[p, r, slot] for s, r in row_of.items()}, *final[1:])

            def store(ref, value):
                if ref.ndim == 1:
                    ref[p] = value
                else:
                    ref[p, slot] = value

            jax.tree.map(store, checkpoint, final)

    def durations(samples):
        return samples.expand(samples.durations)[0], samples.threshold_index

    grid_samples, hazard_index = durations(sampling.intensity)
    payment_samples, payment_index = (
        durations(sampling.payment) if split else (None, None)
    )
    left_samples, left_index = durations(sampling.event) if events else (None, None)
    if tasks:
        # These samples are identical for all sources.
        fixed = [
            Context(kind, "mid").fixed_duration(dt) for kind in ("arrival", "chained")
        ]
        grid_samples = jnp.concatenate((grid_samples, jnp.array(fixed)))
    leaves = plan.probability_leaves()
    assert leaves is not None
    if record_logs:
        # The snapshot experiment needs actual logs even for zero initial
        # mass and survival probabilities that have underflowed to zero.
        assert plan.output is Full
        leaves += tuple(OutputLeaf(("logs", states[s]), "snapshot") for s in points)
    history = {
        leaf.path: [jnp.zeros((1, n, *leaf.dimensions), inputs.dtype)]
        for leaf in leaves
    }
    if plan.snapshots:
        zero = jnp.zeros(n, inputs.dtype)
        source = occupancy or restriction
        requests = schedules or (
            ((), 0 if restriction is None else restriction.minimum, record, False),
        )
        for path, minimum, _, weighted in requests:
            initial_mass = []
            for i in range(len(rows)):
                value = points[i][0] if i in points else zero
                if weighted and i in points:
                    value = value * points[i][1]
                if minimum and i in points:
                    assert source is not None
                    threshold = minimum / source.steps_per_unit
                    value = jnp.where(points[i][1] >= threshold, value, zero)
                initial_mass.append(value)
            history[path] = [jnp.stack(initial_mass, axis=-1)[None]]
    for s, path in point_keys.items():
        history[path] = [points[s][0][None]]
    if write_tail:
        history[duration_key] = [
            jnp.full(
                (plan.records + 1, n, len(rows)),
                plan.config.probability_limit or 0.0,
                inputs.dtype,
            )
        ]
    scalar = jax.ShapeDtypeStruct((n,), inputs.dtype)
    previous = None
    exposure = None
    if projection is not None:
        exposure = jnp.zeros((n, len(exposure_rows), exposure_size), inputs.dtype)
    pv = {}
    streamed = {i: [] for i, stream in enumerate(interval) if stream}
    accumulators = tuple((scalar,) * len(v.sources) for v in plan.views)
    for start, end, width, count, warps in physical.stages:
        memory = stage_in_memory(width, warps)
        output = {
            leaf.path: jax.ShapeDtypeStruct((count, n, *leaf.dimensions), inputs.dtype)
            for leaf in leaves
            if count and not (write_tail and leaf.path == duration_key)
        }
        for path, _, period, _ in schedules or ():
            output.pop(path, None)
            if size := end // period - start // period:
                output[path] = jax.ShapeDtypeStruct((size, n, len(rows)), inputs.dtype)
        layout = (
            {s: jax.ShapeDtypeStruct((n, width), inputs.dtype) for s in moving},
            {s: (scalar, scalar) for s in marginal},
            {s: scalar for s in points},
            accumulators,
            {r: scalar for r in range(len(exposure_rows))},
        )
        stream_shape = {
            i: (jax.ShapeDtypeStruct((num_intervals, n), inputs.dtype),)
            * len(plan.views[i].sources)
            for i in streamed
            if (num_intervals := end // periods[i] - start // periods[i])
        }
        terminal_shape = {
            i: accumulators[i]
            for i, stream in enumerate(interval)
            if not stream and end == steps
        }
        exposure, _, _, prob, streams, previous, pv = pl.pallas_call(
            partial(
                kernel,
                start=start,
                end=end,
                width=width,
                chunk=32 * warps,
                in_memory=memory,
                block=block_steps if memory else 0,
            ),
            grid=(n,),
            out_shape=(
                jax.ShapeDtypeStruct(exposure.shape, exposure.dtype)
                if exposure is not None
                else None,
                jax.ShapeDtypeStruct((n, len(staged), width), inputs.dtype)
                if staged and not memory
                else None,
                jax.ShapeDtypeStruct((n, len(moving), width), inputs.dtype)
                if memory
                else None,
                output,
                stream_shape,
                layout if end < steps else None,
                terminal_shape,
            ),
            compiler_params=params(num_warps=warps),
            # Each stage adds to the exposure rows of the previous one.
            input_output_aliases={} if exposure is None else {0: 0},
        )(
            exposure,
            fields,
            constants,
            compat.forward(prepared),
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
    if jax.config.read("jax_enable_x64"):
        return "Automatic Pallas selection requires JAX_ENABLE_X64=0."
    if any(
        limit is not None
        for limit in (
            config.intensity_limit,
            config.payment_limit,
            config.probability_limit,
        )
    ):
        return "Duration limits require explicit Pallas selection."
    if isinstance(plan.probability, OccupancySet):
        return "Multiple occupancy schedules require explicit Pallas selection."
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
        and not tuple(callbacks.constants(expr))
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


def check(plan, inputs, automatic=False, devices=()):
    if devices:
        from . import _gpu_sharding

        return jax.eval_shape(lambda: _gpu_sharding.run(plan, inputs, devices)[1])
    if transformed():
        return jax.eval_shape(lambda: solve(plan, inputs, automatic=automatic)[1])
    return _compiled.eval_shape(*_arguments(plan, inputs, automatic))[1]


def run(plan, inputs, automatic=False, devices=()):
    if devices:
        from . import _gpu_sharding

        return _gpu_sharding.run(plan, inputs, devices)[0]
    if transformed():
        return solve(plan, inputs, automatic=automatic)[0]
    return _compiled(*_arguments(plan, inputs, automatic))[0]

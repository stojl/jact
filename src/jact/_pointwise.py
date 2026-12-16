"""Private scalar callback compiler. All numerical bindings live inside a solve."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TypeGuard

import jax
import jax.numpy as jnp
from jax.extend import core

from ._analysis import Analysis, Constant, analyze, dependencies
from ._local import Pointwise
from ._physical import place
from ._rewrite import (
    REASSOCIATE,
    STRICT,
    fold_constants,
    group_associative,
    intern,
    open_jit,
    simplify_layout,
)
from ._sampling import Context, GridSamples


def scalar_callback(fn) -> Callable[..., Any]:
    """Adapt a public pointwise function to the private ``(t, d, x, tables)`` form.

    The policy row binds to ``features`` and shared parameters to ``tables``.
    """
    if not isinstance(fn, Pointwise):
        return fn

    def call(t, d, features, tables):
        return fn.fn(t, d, **fn.select({"features": features, "tables": tables}, 2))

    return call


@dataclass(frozen=True)
class Domain:
    grid: GridSamples
    state: int
    prior: Any
    payment: bool = False


@dataclass(eq=False)
class Factor:
    """Prepared values of one cut.

    A ``duration`` cut stores grid values, exact-point values per policy and
    step, and fixed same-step durations. A ``regions`` cut is constant
    between duration thresholds: ``regions`` holds the sorted thresholds,
    the value in each of the K + 1 intervals and the value at each
    threshold, replacing the per-policy point array.
    """

    kind: str
    values: Any
    points: Any = None
    fixed: Any = None
    regions: tuple[Any, Any, Any] | None = None

    @property
    def arrays(self):
        found = (self.values, self.points, *(self.regions or ()), self.fixed)
        return tuple(v for v in found if v is not None)


def region_value(regions, d):
    """The value of a regional cut at durations ``d``: count thresholds below."""
    breaks, below, at = regions
    less = jnp.sum(breaks < d[..., None], axis=-1)
    equal = jnp.sum(breaks <= d[..., None], axis=-1) > less
    return jnp.where(equal, at[jnp.minimum(less, len(breaks) - 1)], below[less])


@dataclass(eq=False)
class PreparedRate:
    residual: Callable[..., Any]
    factors: tuple[Factor, ...]
    frequency: int
    domain: Domain
    # Placement records for this rate's prepared values and loop residual.
    placement: tuple[dict, ...] = ()
    # Policy inputs the residual reads as one row; None is the private
    # single ``features`` array.
    inputs: tuple[str, ...] | None = None

    def row(self, values):
        """The policy inputs this rate reads, from the solve's input values."""
        if self.inputs is None:
            return values["features"]
        return {name: values[name] for name in self.inputs}

    @property
    def operands(self):
        return tuple(x for f in self.factors for x in f.arrays)

    def evaluate(self, context, t, d, features):
        if context.phase != "mid" or context.kind not in (
            "grid",
            "point",
            "arrival",
            "chained",
        ):
            raise ValueError("Prepared rates require midpoint sampling.")
        if (
            context.kind in ("grid", "point")
            and context.limit != self.domain.grid.context.limit
        ):
            raise ValueError("Prepared duration limit differs from solver sampling.")
        if context.kind == "point" and context.state != self.domain.state:
            raise ValueError("Prepared exact durations belong to a different source.")
        i = (t * self.frequency).astype(jnp.int32)
        values = []
        axes = []
        for f in self.factors:
            if f.kind in ("duration", "regions"):
                if context.kind == "grid":
                    values.append(f.values)
                elif context.kind == "point" and f.regions is not None:
                    values.append(region_value(f.regions, context.clamp(d)))
                elif context.kind == "point":
                    values.append(f.points[:, i, None])
                else:
                    values.append(f.fixed[int(context.kind == "chained")][None])
                axes.append(0)
            else:
                values.append(f.values if f.kind == "policy" else f.values[:, i])
                axes.append(None)
        cells = jax.vmap(self.residual, (None, 0, None, *axes))
        policy_axes = tuple(
            0 if axis is None or value.ndim == 2 else None
            for value, axis in zip(values, axes, strict=True)
        )
        shared = context.kind == "grid"
        return jax.vmap(cells, (None, None if shared else 0, 0, *policy_axes))(
            t, d[0] if shared else d, features, *values
        )

    def __call__(self, t, d, features):
        # Direct use outside FieldRuntime (which supplies the exact context).
        grid = self.domain.grid
        context = grid.context if d.shape[0] == 1 else grid.point(self.domain.state)
        return self.evaluate(context, t, d, features)


def _vars(eq):
    return [v for v in eq.invars if isinstance(v, core.Var)]


def _axis(i, policy):
    """Time 0, duration 1 and policy 2 for program input ``i``, else None."""
    return i if i < 2 else 2 if i < 2 + policy else None


@dataclass
class Expressions:
    program: Any
    constants: Any
    outputs: dict[str, Any]
    dependencies: dict[Any, frozenset]
    consumers: dict[Any, set[str]]
    grouped: dict[Any, tuple] = field(default_factory=dict)
    # Number of policy-row leaves after (t, d) among the program inputs.
    policy: int = 1

    @classmethod
    def trace(cls, callbacks, x, tables, group=True, numerics=None, *, dtype=None):
        """Trace callbacks on one policy row of ``x``, an array or a PyTree.

        ``numerics`` is the floating-point policy for rewrites; by default
        ``group`` permits reassociating sums by dependency class.
        """
        if numerics is None:
            numerics = REASSOCIATE if group else STRICT
        row = jax.tree.map(lambda a: a[0], x)
        policy = len(jax.tree.leaves(row))
        scalar = jax.ShapeDtypeStruct((), dtype or jax.tree.leaves(x)[0].dtype)

        labels = [
            name
            for key in callbacks
            for name in (key if isinstance(key, tuple) else (key,))
        ]
        if len(set(labels)) != len(labels):
            raise ValueError("Pointwise output names must be distinct.")

        def together(*args):
            results = []
            for key, fn in callbacks.items():
                value = scalar_callback(fn)(*args)
                if isinstance(key, tuple):
                    if len(value) != len(key):
                        raise ValueError(f"Expected {len(key)} grouped predictions.")
                    results.extend(value)
                else:
                    results.append(value)
            return tuple(results)

        closed = jax.make_jaxpr(together)(scalar, scalar, row, tables)
        if closed.jaxpr.effects:
            raise ValueError("Only pure pointwise expressions can be shared.")
        program = fold_constants(intern(simplify_layout(closed.jaxpr)))
        grouped = {}
        if numerics.reassociate:
            program, grouped = group_associative(program, lambda i: _axis(i, policy))
        if len(program.outvars) != len(labels) or any(
            v.aval.shape for v in program.outvars
        ):
            raise ValueError("Expected one scalar per named prediction.")
        return cls.analyze(program, labels, closed.consts, grouped, policy)

    @classmethod
    def analyze(cls, program, labels, constants=(), grouped=None, policy=1):
        """Record input dependencies and all consumers, including nested validation."""
        pairs = list(zip(labels, program.outvars, strict=True))
        deps = dependencies(program)
        consumers = {v: set() for v in deps}
        for label, v in pairs:
            if isinstance(v, core.Var):
                consumers[v].add(label)
        for eq in reversed(program.eqns):
            for v in _vars(eq):
                for out in eq.outvars:
                    consumers[v].update(consumers[out])
        return cls(
            program, constants, dict(pairs), deps, consumers, grouped or {}, policy
        )

    def open_call(self, index):
        """Reanalyze after exposing the intermediates of one nested call."""
        return self.analyze(
            open_jit(self.program, index),
            self.outputs,
            self.constants,
            policy=self.policy,
        )

    def split_policy(self, label, cut):
        """Return a batch preparation and scalar residual with augmented rows.

        The caller passes the augmented rows to the solve as policy inputs.
        Preparation stays inside the differentiated function, outside the scan.
        """
        a = self.analysis()[cut]
        if not a.candidate or label not in a.consumers or a.dependencies != {"policy"}:
            raise ValueError("Expected a policy-only intermediate for this output.")
        project = self.project(cut)
        residual = self.project(self.outputs[label], (cut,))
        t, d = (jnp.zeros((), v.aval.dtype) for v in self.program.invars[:2])

        def prepare(x, tables):
            def row_value(row):
                return project(t, d, *jax.tree.leaves(row), *jax.tree.leaves(tables))

            return x, jax.vmap(row_value)(x)

        def evaluate(t, d, augmented, tables):
            row, value = augmented
            return residual(
                t, d, *jax.tree.leaves(row), *jax.tree.leaves(tables), value
            )

        return prepare, evaluate

    def at_step(self, label, *, cut=None, block=0):
        """Build a JAX evaluator for one clock with an optional local cut.

        Durations have shape (1, cells) on the shared grid or (rows, cells)
        for exact points. A cut with no duration dependence is computed once
        per row or step. A grid-only cut is shared across policy tiles.
        Joint intermediates live for at most one policy tile at this step.
        With no cut the whole expression is recomputed in each cell.
        """
        if block < 0:
            raise ValueError("Block size must be nonnegative.")
        output = self.outputs[label]
        cuts = () if cut is None else (cut,)
        residual = self.project(output, cuts)
        axes = frozenset()
        if cut is not None:
            annotation = self.analysis()[cut]
            if not annotation.candidate or label not in annotation.consumers:
                raise ValueError("Expected an intermediate used by this output.")
            axes = annotation.dependencies
        prepare = self.project(cut) if cut is not None else None
        cells = "duration" in axes

        def evaluate(t, d, x, tables):
            params = jax.tree.leaves(tables)
            shared = d.shape[0] == 1
            varying = "policy" in axes or (cells and not shared)

            def build(row, ds):
                if prepare is None:
                    return ()

                operands = (*jax.tree.leaves(row), *params)
                if cells:
                    mapped = jax.vmap(prepare, (None, 0, *([None] * len(operands))))
                    return (mapped(t, ds, *operands),)
                return (prepare(t, ds[0], *operands),)

            common = () if varying else build(jax.tree.map(lambda a: a[0], x), d[0])

            def policy(args):
                row, durations = args
                ds = d[0] if shared else durations
                values = build(row, ds) if varying else common

                def run(u, *values):
                    return residual(t, u, *jax.tree.leaves(row), *params, *values)

                value_axes = (0 if cells else None,) * len(values)
                return jax.vmap(run, (0, *value_axes))(ds, *values)

            return policies(policy, (x, None if shared else d), block)

        return evaluate

    def slice(self, output, cuts=()):
        """Extract an unchanged Jaxpr slice, making prepared values explicit inputs."""
        program = self.program
        needed = {output} if isinstance(output, core.Var) else set()
        body = []
        for eq in reversed(program.eqns):
            if (needed - set(cuts)).intersection(eq.outvars):
                body.append(eq)
                needed.difference_update(eq.outvars)
                needed.update(_vars(eq))
        info = getattr(program.debug_info, "with_unknown_names", lambda: None)()
        return program.replace(
            invars=[*program.invars, *cuts],
            outvars=[output],
            eqns=body[::-1],
            debug_info=info,
        )

    def project(self, output, cuts=()):
        part = self.slice(output, cuts)
        run = core.jaxpr_as_fun(core.ClosedJaxpr(part, self.constants))
        return lambda *args: run(*args)[0]

    def analysis(self, contexts=None) -> Analysis:
        """Annotate every value and emit candidate cuts; see ``_analysis``."""
        return analyze(
            self.program,
            self.outputs,
            self.dependencies,
            self.consumers,
            self.grouped,
            contexts,
            self.policy,
        )

    def placements(self, engine=None, contexts=None):
        """Values to prepare outside the loop for each output (``_physical.place``)."""
        return place(self.analysis(contexts), engine)


def vectorize(fn, tables):
    """Vectorize the same scalar IR used by prepared JAX and Pallas."""

    def rate(t, d, features):
        ir = Expressions.trace({"rate": fn}, features, tables)
        run = ir.project(ir.outputs["rate"])
        params = jax.tree.leaves(tables)
        cells = jax.vmap(lambda u, x: run(t, u, x, *params), (0, None))
        if d.shape[0] == 1:
            return jax.vmap(cells, (None, 0))(d[0], features)
        return jax.vmap(cells)(d, features)

    return rate


def policies(fn, x, block):
    """Map ``fn`` over policies of ``x`` (an array or PyTree), in blocks if set."""
    if block and block < len(jax.tree.leaves(x)[0]):
        return jax.lax.map(fn, x, batch_size=block)
    return jax.vmap(fn)(x)


def compile_rates(
    callbacks,
    domains,
    x,
    tables,
    times,
    frequency,
    block=None,
    diagnostics=None,
    engine=None,
    group=True,
    numerics=None,
):
    """Bind scalar or tuple-labelled predictions to a common midpoint clock.

    A block size of zero requests whole-array preparation. The default caps
    interpolation scratch space for large portfolios on the measured grid.
    ``engine`` selects the placement rule (see ``Expressions.placements``).
    ``group=False`` keeps sums in their written order, one cut per term;
    ``numerics`` (a ``FloatPolicy``) states the permitted rewrites instead.
    """
    size = len(jax.tree.leaves(x)[0])
    if block is None:
        block = 1024 if size * len(times) >= 8192 * 360 else 0
    if block < 0:
        raise ValueError("Block size must be nonnegative.")
    try:
        ir = Expressions.trace(callbacks, x, tables, group, numerics, dtype=times.dtype)
    except ValueError as exc:
        if diagnostics is not None:
            diagnostics.append(
                dict(
                    domain="rejected",
                    consumers=list(callbacks),
                    bytes=0,
                    reason=str(exc),
                )
            )
        raise
    params = jax.tree.leaves(tables)
    first = 2 + ir.policy  # Program inputs: t, d, policy leaves, parameters.
    blank = (None,) * ir.policy
    cache = {}
    rates = {}
    records = []

    def leaves(row):
        return jax.tree.leaves(row)

    def reason(context):
        if isinstance(context, Context):
            if context.kind == "grid":
                return "reuse across policies and steps"
            return "share exact durations within a source"
        if context == "policy":
            return "reuse across steps and cells"
        if context[0] == "regions":
            return "evaluate once per duration region"
        if context[0] == "policy_time":
            return "reuse across duration cells"
        return "same-step arrival and chained exit"

    def sample(v, context, build, label):
        key = v, context
        if key not in cache:
            value = build()
            entry = dict(
                domain=context._asdict() if isinstance(context, Context) else context,
                parameters=sorted(i - first for i in ir.dependencies[v] if i >= first),
                consumers=[],
                samples=value.size,
                bytes=value.nbytes,
                block=block if value.ndim == 2 and block < size else 0,
                reason=reason(context),
            )
            cache[key] = value, entry
            records.append(entry)
        value, entry = cache[key]
        entry["consumers"].append(label)
        return value

    contexts = {}
    for label, domain in domains.items():
        state = domain.state
        found = {domain.grid.context, domain.grid.point(state)}
        if domain.payment:
            limit = domain.grid.context.limit
            found |= {
                Context("arrival", "mid", state=state),
                Context("chained", "mid", limit, state),
            }
        contexts[label] = frozenset(found)
    analysis = ir.analysis(contexts)
    breaks = {}  # Sorted thresholds by threshold set, shared by regional cuts.

    def regional(v):
        """Duration thresholds of ``v`` if each is a constant or parameter-only."""
        found = analysis[v].regional.get("duration")
        if not found:
            return None
        for a in found:
            if (
                not isinstance(a, Constant)
                and min(ir.dependencies[a], default=first) < first
            ):
                return None
        return tuple(found)

    for label, cuts in place(analysis, engine).items():
        domain = domains[label]
        grid = domain.grid
        if grid.context.phase != "mid":
            raise ValueError("Prepared rates require midpoint sampling.")
        factors = []
        for v, kind in cuts.items():
            run = ir.project(v)

            def get(context, build):
                return sample(v, context, build, label)

            if kind == "policy":
                values = get(
                    kind,
                    lambda: jax.vmap(
                        lambda row: run(None, None, *leaves(row), *params)
                    )(x),
                )
                factors.append(Factor(kind, values))
            elif kind == "policy_time":

                def ages(row):
                    return jax.vmap(lambda t: run(t, None, *leaves(row), *params))(
                        times
                    )

                factors.append(
                    Factor(
                        kind,
                        get(
                            (kind, grid.context.phase), lambda: policies(ages, x, block)
                        ),
                    )
                )
            else:

                def durations(ds):
                    return jax.vmap(lambda d: run(None, d, *blank, *params))(ds)

                point = grid.point(domain.state)
                values = get(grid.context, lambda: durations(grid.durations[0]))
                thresholds = regional(v)
                points = regions = None
                if thresholds is None:
                    points = get(
                        point,
                        lambda: policies(
                            lambda p: durations(point.clamp(p + times)),
                            domain.prior,
                            block,
                        ),
                    )
                else:
                    count = len(thresholds)
                    # Cuts with the same thresholds share one sorted array,
                    # so the kernel counts thresholds once per point for all.
                    key = frozenset(thresholds)
                    if key not in breaks:
                        found = [
                            jnp.asarray(a.value, times.dtype)
                            if isinstance(a, Constant)
                            else ir.project(a)(None, None, *blank, *params)
                            for a in thresholds
                        ]
                        breaks[key] = jnp.sort(jnp.stack(found).astype(times.dtype))
                    b = breaks[key]

                    def table(b=b):
                        # Values in each interval (at a representative strictly
                        # inside it) and at each threshold; exact because the
                        # cut reads duration only through these comparisons.
                        inside = jnp.concatenate(
                            (jnp.nextafter(b[:1], -jnp.inf), jnp.nextafter(b, jnp.inf))
                        )
                        return jnp.concatenate((durations(inside), durations(b)))

                    stacked = get(("regions", point), table)
                    regions = (b, stacked[: count + 1], stacked[count + 1 :])
                fixed = None
                if domain.payment:
                    fixed = get(
                        ("fixed", grid.context.limit),
                        lambda: durations(
                            grid.context.clamp(
                                jnp.array([0.5 / frequency, 0.0], dtype=times.dtype)
                            )
                        ),
                    )
                if thresholds is None:
                    factors.append(Factor(kind, values, points, fixed))
                else:
                    factors.append(Factor("regions", values, None, fixed, regions))

        def bind(run):
            return lambda t, d, row, *values: run(t, d, *leaves(row), *params, *values)

        residual = bind(ir.project(ir.outputs[label], tuple(cuts)))
        loop = dict(
            domain="loop",
            consumers=[label],
            bytes=0,
            reason="final output and cheap or inseparable operations",
            operations=[
                eq.primitive.name
                for eq in ir.slice(ir.outputs[label], tuple(cuts)).eqns
            ],
        )
        records.append(loop)
        rates[label] = PreparedRate(residual, tuple(factors), frequency, domain)
    for label, rate in rates.items():
        rate.placement = tuple(r for r in records if label in r["consumers"])
    if diagnostics is not None:
        diagnostics.extend(records)
    return rates


def placement_records(callables):
    """Placement records of the prepared rates among ``callables``, once each."""
    seen = {}
    for fn in callables:
        if isinstance(fn, PreparedRate):
            for record in fn.placement:
                seen.setdefault(id(record), record)
    return tuple(seen.values())


def prepare_pointwise(fn, features, prior, tables, times, grid, frequency):
    domain = Domain(GridSamples(Context("grid", "mid"), grid[None], None), 0, prior)
    return compile_rates(
        {"rate": fn}, {"rate": domain}, features, tables, times, frequency
    )["rate"]


def _private(fn: Pointwise, fields=None):
    """A public pointwise function in the private ``(t, d, row, tables)`` form.

    ``fields`` maps pointwise derived field names to their graph nodes; the
    fields a function reads are computed inline, in the same program, from
    the row, the parameters, ``t`` and ``d``.
    """
    fields = fields or {}

    def call(t, d, row, tables):
        values = {"t": t, "d": d, **row, **tables}

        def field(name):
            if name not in values:
                node = fields[name]
                arguments = {dep: field(dep) for dep in node.dependencies}
                values[name] = node.fn.fn(**node.fn.select(arguments))
            return values[name]

        for name in (fn.reads() or ()) & fields.keys():
            field(name)
        return fn.fn(t, d, **fn.select(values, 2))

    return call


def _group_outputs(fn, fields, slots):
    """Trace a grouped intensity once, retaining original slots after reduction."""
    call = _private(fn, fields)

    def evaluate(t, d, row, tables):
        values = jnp.asarray(call(t, d, row, tables))
        if values.ndim != 1:
            raise ValueError(
                "Grouped intensity must return a vector with one entry per transition "
                f"for one policy and cell, got shape {values.shape}."
            )
        return tuple(slot.select(values) for slot in slots)

    return evaluate


def prepare_plan(plan, inputs, engine=None, diagnostics=None, numerics=REASSOCIATE):
    """Prepare a model's pointwise intensities and payments in one graph.

    Every pointwise intensity and every state-rate or transition-lump payment
    core that reads only solve inputs is traced into a single program, with
    the policy inputs as one row and the shared inputs as parameters. The
    placement layer then decides what to prepare, and each function is
    replaced by its prepared rate. Eligible groups and exits retain their original
    output slots. Pointwise fields are traced inline. Events and array-aware
    callables keep their ordinary evaluation. Prepared values
    are runtime operands: new tables at fixed shapes reuse the executable.
    ``numerics`` is the floating-point policy for the program's rewrites.
    """
    from dataclasses import replace

    from ._cashflow_ir import (
        IdentityCallable,
        StateRateSpec,
        TransitionLumpSpec,
        TransitionPayment,
    )
    from ._sampling import SamplingPlan
    from .model import _GroupedSlice

    batch = inputs.batch_size
    policy, shared = {}, {}
    for name, value in inputs.covariates.items():
        leaves = jax.tree.leaves(value)
        if name in plan.fields.shared or all(jnp.ndim(x) == 0 for x in leaves):
            shared[name] = value
        elif all(jnp.ndim(x) >= 1 and jnp.shape(x)[0] == batch for x in leaves):
            policy[name] = value

    # Pointwise derived fields computable from inputs, t and d, in graph order,
    # with the solve inputs each one reads transitively.
    fields, needs = {}, {}
    for node in plan.fields.nodes:
        deps = set(node.dependencies) - {"t", "d"}
        if node.pointwise and all(
            dep in policy or dep in shared or dep in fields for dep in deps
        ):
            fields[node.name] = node
            needs[node.name] = set().union(
                *({dep} if dep not in fields else needs[dep] for dep in deps)
            )

    def reads_of(fn):
        """Solve inputs ``fn`` reads directly or through fields, or None."""
        reads = fn.reads()
        if reads is None:
            return None
        # Inputs are the names after the positional time and duration.
        positional = [p.name for p in (fn._parameters or ())[:2]]
        reads = reads - set(positional)
        if not reads <= {*policy, *shared, *fields}:
            return None
        return set().union(*(needs[r] if r in fields else {r} for r in reads))

    def eligible(fn) -> TypeGuard[Pointwise]:
        return isinstance(fn, Pointwise) and reads_of(fn) is not None

    sampling = SamplingPlan.build(
        inputs.duration_mid,
        inputs.duration_left,
        plan.step_size,
        plan.config.intensity_limit,
        plan.config.payment_limit,
        plan.config.probability_limit,
    )

    def prior(state):
        index = plan.rows[state].point_index
        if index is None:
            return jnp.zeros(batch, inputs.dtype)
        value = jnp.asarray(inputs.initial.durations[index], inputs.dtype)
        return jnp.broadcast_to(value, (batch,))

    callbacks, domains, eligible_fns = {}, {}, []
    matrix = plan.reduced.solver_matrix
    groups = {}
    for i, row in enumerate(matrix):
        for j, fn in enumerate(row):
            label = f"intensity {i} {j}"
            if isinstance(fn, _GroupedSlice) and eligible(fn.group):
                groups.setdefault(fn.group, {})[label] = fn
            elif eligible(fn):
                callbacks[label] = _private(fn, fields)
                eligible_fns.append(fn)
            else:
                continue
            domains[label] = Domain(sampling.intensity, i, prior(i))
    for group, slots in groups.items():
        callbacks[tuple(slots)] = _group_outputs(group, fields, tuple(slots.values()))
        eligible_fns.append(group)
    for spec in plan.components:
        if not isinstance(spec, (StateRateSpec, TransitionLumpSpec)):
            continue
        for payment in spec.payments:
            core = getattr(payment.payment, "fn", payment.payment)
            label = f"task {payment.task_id}"
            if eligible(core) and label not in callbacks:
                state = (
                    payment.source_index
                    if isinstance(payment, TransitionPayment)
                    else payment.state_index
                )
                callbacks[label] = _private(core, fields)
                eligible_fns.append(core)
                domains[label] = Domain(sampling.payment, state, prior(state), True)
    # Only the inputs that prepared functions read enter the program.
    used = set().union(*(reads_of(fn) or set() for fn in eligible_fns))
    policy = {k: v for k, v in policy.items() if k in used}
    shared = {k: v for k, v in shared.items() if k in used}
    if not callbacks or not policy:
        return plan

    steps, frequency = plan.config.n_steps, round(1 / plan.step_size)
    i = jnp.arange(steps, dtype=inputs.dtype)
    times = (i // frequency) + (i % frequency) * (1 / frequency) + 0.5 / frequency
    rates = compile_rates(
        callbacks,
        domains,
        policy,
        shared,
        times,
        frequency,
        diagnostics=diagnostics,
        engine=engine,
        numerics=numerics,
    )
    # Without a cut, retain the original pointwise evaluator. In particular,
    # constant rates must keep singleton policy and duration axes.
    rates = {label: rate for label, rate in rates.items() if rate.factors}
    if not rates:
        return plan
    names = tuple(policy)
    for rate in rates.values():
        rate.inputs = names
    bound = replace(
        plan.reduced,
        solver_matrix=tuple(
            tuple(rates.get(f"intensity {i} {j}", fn) for j, fn in enumerate(row))
            for i, row in enumerate(matrix)
        ),
    )
    components = []
    for spec in plan.components:
        if isinstance(spec, (StateRateSpec, TransitionLumpSpec)):
            spec = spec._replace(
                payments=tuple(
                    p._replace(payment=IdentityCallable(rates[f"task {p.task_id}"]))
                    if f"task {p.task_id}" in rates
                    else p
                    for p in spec.payments
                )
            )
        components.append(spec)
    # Derived fields read only by prepared functions are no longer evaluated.
    return plan._replace(reduced=bound, components=tuple(components)).prune_fields()

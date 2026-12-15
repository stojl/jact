"""Private scalar callback compiler. All numerical bindings live inside a solve."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core

from ._local import Pointwise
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
    kind: str
    values: Any
    points: Any = None
    fixed: Any = None

    @property
    def arrays(self):
        return tuple(v for v in (self.values, self.points, self.fixed) if v is not None)


@dataclass(eq=False)
class PreparedRate:
    residual: Callable[..., Any]
    factors: tuple[Factor, ...]
    frequency: int
    domain: Domain
    # Placement records for this rate's prepared values and loop residual.
    placement: tuple[dict, ...] = ()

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
            if f.kind == "duration":
                if context.kind == "grid":
                    values.append(f.values)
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


def _key(atom):
    if isinstance(atom, core.Literal):
        return atom.aval, np.asarray(atom.val).tobytes()
    return atom


def _canonical(program):
    """Intern pure equations by operand identity, typed literals and static params."""
    aliases = {}
    seen = {}
    body = []

    def resolve(x):
        return aliases.get(x, x) if isinstance(x, core.Var) else x

    for eq in program.eqns:
        args = [resolve(x) for x in eq.invars]
        key = (eq.primitive, tuple(map(_key, args)), tuple(sorted(eq.params.items())))
        try:
            outputs = seen.setdefault(key, eq.outvars)
        except TypeError:  # Opaque unhashable parameters cannot prove equality.
            outputs = eq.outvars
        if outputs is eq.outvars:
            body.append(eq.replace(invars=args))
        else:
            aliases.update(zip(eq.outvars, outputs, strict=True))
    return program.replace(eqns=body, outvars=list(map(resolve, program.outvars)))


def _vars(eq):
    return [v for v in eq.invars if isinstance(v, core.Var)]


AXES = frozenset((0, 1, 2))  # time, duration and policy row


def _group_sums(program):
    """Add the terms of each scalar sum that share their dependencies first.

    A sum of fitted trees mixes terms that read only the policy, only the
    duration, or attained age. Reassociating it into one partial sum per
    dependency class gives placement a single expression to prepare per
    class instead of one per tree. Returns the rewritten program and the
    class sums with their terms. Rounding can differ from the written order.
    """
    deps = {v: frozenset((i,)) for i, v in enumerate(program.invars)}
    deps.update(dict.fromkeys(program.constvars, frozenset()))
    uses: dict[Any, int] = {}
    for eq in program.eqns:
        deps.update(
            dict.fromkeys(eq.outvars, frozenset().union(*(deps[v] for v in _vars(eq))))
        )
        for v in _vars(eq):
            uses[v] = uses.get(v, 0) + 1
    for v in program.outvars:
        if isinstance(v, core.Var):
            uses[v] = uses.get(v, 0) + 1

    def is_sum(eq):
        return (
            eq.primitive.name == "add"
            and len(eq.outvars) == 1
            and not eq.outvars[0].aval.shape
            and len(eq.invars) == 2
        )

    sums = {eq.outvars[0]: eq for eq in program.eqns if is_sum(eq)}
    interior = {
        v for eq in sums.values() for v in _vars(eq) if v in sums and uses.get(v) == 1
    }

    def terms(eq):
        found = []
        for x in eq.invars:
            if isinstance(x, core.Var) and x in interior:
                found.extend(terms(sums[x]))
            else:
                found.append(x)
        return found

    def key(x):
        return deps[x] & AXES if isinstance(x, core.Var) else frozenset()

    grouped = {}
    removed = set()
    replacements = {}
    for root, eq in sums.items():
        if root in interior:
            continue
        parts = terms(eq)
        classes: dict[frozenset, list] = {}
        for x in parts:
            classes.setdefault(key(x), []).append(x)
        if len(classes) == 1:
            grouped[root] = tuple(parts)
            continue
        if all(len(c) == 1 for c in classes.values()):
            continue
        body = []

        def add(a, b, out=None):
            out = core.Var(eq.outvars[0].aval) if out is None else out
            body.append(eq.replace(invars=[a, b], outvars=[out]))
            return out

        totals = []
        for members in classes.values():
            total = members[0]
            for x in members[1:]:
                total = add(total, x)
            if len(members) > 1:
                grouped[total] = tuple(members)
            totals.append(total)
        total = totals[0]
        for x in totals[1:-1]:
            total = add(total, x)
        add(total, totals[-1], root)
        replacements[root] = body
        pending = [x for x in _vars(eq) if x in interior]
        while pending:
            v = pending.pop()
            removed.add(v)
            pending.extend(x for x in _vars(sums[v]) if x in interior)
    if not replacements:
        return program, grouped
    # Emit each new addition as soon as its operands exist, which keeps
    # class sums next to their terms and the program order otherwise intact.
    defined = {*program.invars, *program.constvars}
    pending = [e for body in replacements.values() for e in body]
    roots = set(replacements)
    eqns = []

    def flush():
        while pending:
            ready = next((e for e in pending if defined.issuperset(_vars(e))), None)
            if ready is None:
                return
            pending.remove(ready)
            eqns.append(ready)
            defined.update(ready.outvars)

    for eq in program.eqns:
        out = eq.outvars[0] if eq.outvars else None
        if out in removed or out in roots:
            continue
        eqns.append(eq)
        defined.update(eq.outvars)
        flush()
    flush()
    assert not pending
    return program.replace(eqns=eqns), grouped


LOOKUPS = frozenset(
    ("gather", "dynamic_slice", "while", "scan", "dot_general", "sort", "cumsum")
)


def _primitives(eq):
    """Primitive names of an equation, including nested programs."""
    names = {eq.primitive.name}
    for param in eq.params.values():
        for inner in param if isinstance(param, (tuple, list)) else (param,):
            inner = getattr(inner, "jaxpr", inner)
            if isinstance(inner, core.Jaxpr):
                for nested in inner.eqns:
                    names |= _primitives(nested)
    return names


@dataclass
class Expressions:
    program: Any
    constants: Any
    outputs: dict[str, Any]
    dependencies: dict[Any, frozenset]
    consumers: dict[Any, set[str]]
    grouped: dict[Any, tuple] = field(default_factory=dict)

    @classmethod
    def trace(cls, callbacks, x, tables, group=True):
        scalar = jax.ShapeDtypeStruct((), x.dtype)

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

        closed = jax.make_jaxpr(together)(scalar, scalar, x[0], tables)
        if closed.jaxpr.effects:
            raise ValueError("Only pure pointwise expressions can be shared.")
        program = _canonical(closed.jaxpr)
        program, grouped = _group_sums(program) if group else (program, {})
        if len(program.outvars) != len(labels) or any(
            v.aval.shape for v in program.outvars
        ):
            raise ValueError("Expected one scalar per named prediction.")
        return cls.analyze(program, labels, closed.consts, grouped)

    @classmethod
    def analyze(cls, program, labels, constants=(), grouped=None):
        """Record input dependencies and all consumers, including nested validation."""
        pairs = list(zip(labels, program.outvars, strict=True))
        deps = {v: frozenset((i,)) for i, v in enumerate(program.invars)}
        deps.update(dict.fromkeys(program.constvars, frozenset()))
        for eq in program.eqns:
            used = frozenset().union(*(deps[v] for v in _vars(eq)))
            deps.update(dict.fromkeys(eq.outvars, used))
        consumers = {v: set() for v in deps}
        for label, v in pairs:
            if isinstance(v, core.Var):
                consumers[v].add(label)
        for eq in reversed(program.eqns):
            for v in _vars(eq):
                for out in eq.outvars:
                    consumers[v].update(consumers[out])
        return cls(program, constants, dict(pairs), deps, consumers, grouped or {})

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

    def placements(self, engine=None):
        """Choose the values to prepare outside the loop for each output.

        Keep links and cheap arithmetic in the loop. Cut at expensive scalar
        operations, at the sum of expensive terms with one dependency class,
        or at the boundary of a reused policy predictor. With
        ``engine="jax"`` time- and duration-dependent values are prepared
        only when they contain a lookup such as interpolation: measured
        tree ensembles ran faster in the loop on JAX, where prepared storage
        grew with every tree.
        """
        if engine not in (None, "jax", "pallas"):
            raise ValueError("engine must be 'jax', 'pallas' or None.")
        kinds = {}
        cost = {}
        upstream_uses = {}
        heavy = {}
        lookup = {}
        for eq in self.program.eqns:
            names = _primitives(eq)
            for v in eq.outvars:
                cost[v] = 1 + max((cost.get(a, 0) for a in _vars(eq)), default=0)
                upstream_uses[v] = max(
                    (upstream_uses.get(a, 0) for a in _vars(eq)), default=0
                )
                axes = self.dependencies[v] & AXES
                lookup[v] = bool(axes and names & LOOKUPS) or any(
                    lookup.get(a, False) for a in _vars(eq)
                )
                heavy[v] = eq.primitive.name in ("jit", "pjit", "dot_general") or (
                    v in self.grouped
                    and any(
                        heavy.get(t, False)
                        for t in self.grouped[v]
                        if isinstance(t, core.Var)
                    )
                )
                if v.aval.shape or v in self.outputs.values() or not self.consumers[v]:
                    continue
                if v.aval.dtype not in (jnp.float32, jnp.float64):
                    continue
                # Multi-result instructions stay intact. Splitting one output
                # could rebind a prepared input when another result is live.
                if len(eq.outvars) != 1:
                    continue
                expensive = heavy[v]
                if engine == "jax" and axes != {2}:
                    expensive = expensive and lookup[v]
                if axes == {2} and (cost[v] >= 5 or expensive):
                    if upstream_uses[v] <= len(self.consumers[v]):
                        kinds[v] = "policy"
                        upstream_uses[v] = len(self.consumers[v])
                elif expensive and axes == {0, 2}:
                    kinds[v] = "policy_time"
                elif expensive and axes == {1}:
                    kinds[v] = "duration"
        # Stop walking at each cut. Prefer the common predictor to cheap
        # consumer-specific transformations of that predictor.
        roots = {}
        for name, output in self.outputs.items():
            needed = {output} if isinstance(output, core.Var) else set()
            for eq in reversed(self.program.eqns):
                for v in eq.outvars:
                    if v not in needed:
                        continue
                    if v in kinds:
                        continue
                    needed.remove(v)
                    needed.update(_vars(eq))
            roots[name] = {v: kind for v, kind in kinds.items() if v in needed}
        return roots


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
    if block and block < len(x):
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
):
    """Bind scalar or tuple-labelled predictions to a common midpoint clock.

    A block size of zero requests whole-array preparation. The default caps
    interpolation scratch space for large portfolios on the measured grid.
    ``engine`` selects the placement rule (see ``Expressions.placements``).
    ``group=False`` keeps sums in their written order, one cut per term.
    """
    if block is None:
        block = 1024 if len(x) * len(times) >= 8192 * 360 else 0
    if block < 0:
        raise ValueError("Block size must be nonnegative.")
    try:
        ir = Expressions.trace(callbacks, x, tables, group)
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
    cache = {}
    rates = {}
    records = []

    def reason(context):
        if isinstance(context, Context):
            if context.kind == "grid":
                return "reuse across policies and steps"
            return "share exact durations within a source"
        if context == "policy":
            return "reuse across steps and cells"
        if context[0] == "policy_time":
            return "reuse across duration cells"
        return "same-step arrival and chained exit"

    def sample(v, context, build, label):
        key = v, context
        if key not in cache:
            value = build()
            entry = dict(
                domain=context._asdict() if isinstance(context, Context) else context,
                parameters=sorted(i - 3 for i in ir.dependencies[v] if i >= 3),
                consumers=[],
                samples=value.size,
                bytes=value.nbytes,
                block=block if value.ndim == 2 and block < len(x) else 0,
                reason=reason(context),
            )
            cache[key] = value, entry
            records.append(entry)
        value, entry = cache[key]
        entry["consumers"].append(label)
        return value

    for label, cuts in ir.placements(engine).items():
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
                    kind, lambda: jax.vmap(lambda row: run(None, None, row, *params))(x)
                )
                factors.append(Factor(kind, values))
            elif kind == "policy_time":

                def ages(row):
                    return jax.vmap(lambda t: run(t, None, row, *params))(times)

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
                    return jax.vmap(lambda d: run(None, d, None, *params))(ds)

                point = grid.point(domain.state)
                values = get(grid.context, lambda: durations(grid.durations[0]))
                points = get(
                    point,
                    lambda: policies(
                        lambda p: durations(point.clamp(p + times)), domain.prior, block
                    ),
                )
                fixed = None
                if domain.payment:
                    fixed = get(
                        ("fixed", grid.context.limit),
                        lambda: durations(
                            grid.context.clamp(
                                jnp.array([0.5 / frequency, 0.0], dtype=x.dtype)
                            )
                        ),
                    )
                factors.append(Factor(kind, values, points, fixed))

        def bind(run):
            return lambda t, d, row, *values: run(t, d, row, *params, *values)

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

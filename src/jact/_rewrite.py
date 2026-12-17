"""Graph rewrites under an explicit floating-point policy (M1 §6.3).

Every rewrite is a general rule on a traced program, independent of any
model family. ``FloatPolicy`` states which rewrites may change rounding:

* Exact rules always apply. Interning merges equations only when the
  primitive, typed constants, operands and static parameters match; never
  because runtime values agree. Constant folding evaluates equations whose
  inputs are all literals with the same primitive and dtype, as XLA's own
  folding does. Neither assumes the absence of NaN, infinity or signed
  zeros.
* Reassociation must be permitted. It regroups chains of one associative
  operation (sums, products) so that operands sharing a dependency class
  combine first, which gives placement one value per class to prepare.
  Rounding, cancellation, overflow and underflow can differ from the
  written order. Factoring and combining exponentials additionally require
  static bounds on the affected products.

Nothing here approximates a function or enables fast-math.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from jax.extend import core


@dataclass(frozen=True)
class FloatPolicy:
    """Which rewrites may change floating-point results.

    ``reassociate`` permits regrouping chains of an associative operation by
    dependency class and simplifying bounded products. The strict policy
    (the default) keeps the written arithmetic.
    """

    reassociate: bool = False


STRICT = FloatPolicy()
REASSOCIATE = FloatPolicy(reassociate=True)
ASSOCIATIVE = ("add", "mul")


def operands(eq: Any) -> list[Any]:
    return [v for v in eq.invars if isinstance(v, core.Var)]


def _key(atom: Any) -> Any:
    if isinstance(atom, core.Literal):
        return atom.aval, np.asarray(atom.val).tobytes()
    return atom


def simplify_layout(program: Any) -> Any:
    """Compose static broadcasts and recover individual stacked scalars.

    A scalar selected from a stack must not inherit the dependencies of
    its siblings. Track only unsharded scalar broadcasts, length-one slices
    and the matching squeeze. Cancel a broadcast followed by a reduction
    over just the inserted axes when it provably returns the source.
    Keep floating-point arithmetic intact, including signed zeros.
    """
    aliases: dict[Any, Any] = {}
    broadcasts: dict[Any, Any] = {}
    stacks: dict[Any, tuple[Any, ...]] = {}
    body = []

    def resolve(x: Any) -> Any:
        return aliases.get(x, x) if isinstance(x, core.Var) else x

    for eq in program.eqns:
        args = [resolve(x) for x in eq.invars]
        eq = eq.replace(invars=args)
        name = eq.primitive.name
        if not args or not isinstance(args[0], core.Var) or len(eq.outvars) != 1:
            body.append(eq)
            continue
        x, out = args[0], eq.outvars[0]
        if (
            name == "broadcast_in_dim"
            and len(args) == 1
            and eq.params.get("sharding") is None
        ):
            if x in broadcasts:
                source = broadcasts[x]
                dims = eq.params["broadcast_dimensions"]
                composed = tuple(dims[i] for i in source.params["broadcast_dimensions"])
                eq = eq.replace(
                    invars=source.invars,
                    params={**eq.params, "broadcast_dimensions": composed},
                )
            broadcasts[out] = eq
            if out.aval.shape == (1,) and eq.invars[0].aval.shape == ():
                stacks[out] = (eq.invars[0],)
        elif name == "squeeze" and x in broadcasts:
            source = broadcasts[x]
            original = source.invars[0]
            retained = tuple(
                i
                for i in range(len(source.params["shape"]))
                if i not in eq.params["dimensions"]
            )
            if (
                retained == source.params["broadcast_dimensions"]
                and original.aval == out.aval
            ):
                aliases[out] = original
                continue
        elif x in broadcasts and name in {
            "reduce_or",
            "reduce_and",
            "reduce_min",
            "reduce_max",
            "reduce_sum",
            "reduce_prod",
        }:
            source = broadcasts[x]
            original = source.invars[0]
            axes = eq.params["axes"]
            shape = source.params["shape"]
            retained = tuple(i for i in range(len(shape)) if i not in axes)
            # Identical input and output shapes alone do not prove that the
            # original dimensions survive. Empty reductions yield identities.
            if (
                retained == source.params["broadcast_dimensions"]
                and original.aval == out.aval
                and original.aval.dtype.kind in "biu"
                and all(shape[i] > 0 for i in axes)
                and (
                    name not in ("reduce_sum", "reduce_prod")
                    or all(shape[i] == 1 for i in axes)
                )
            ):
                aliases[out] = original
                continue
        elif name == "concatenate" and all(
            isinstance(v, core.Var) and v in stacks for v in args
        ):
            stacks[out] = tuple(s for v in args for s in stacks[v])
        elif name == "slice" and x in stacks and out.aval.shape == (1,):
            stacks[out] = (stacks[x][eq.params["start_indices"][0]],)
        elif name == "squeeze" and x in stacks and out.aval.shape == ():
            scalar = stacks[x][0]
            if scalar.aval == out.aval:
                aliases[out] = scalar
                continue
        body.append(eq)
    outputs = list(map(resolve, program.outvars))
    return _live(program.replace(eqns=body, outvars=outputs))


def _live(program: Any) -> Any:
    """Drop unused pure equations before counting uses or folding literals."""
    live = {x for x in program.outvars if isinstance(x, core.Var)}
    kept = []
    for eq in reversed(program.eqns):
        if eq.effects or live.intersection(eq.outvars):
            kept.append(eq)
            live.update(operands(eq))
    return program.replace(eqns=kept[::-1])


Bounds = tuple[float, float]
_UNKNOWN = (-np.inf, np.inf)


def _bounds(eq: Any, get: Callable[[Any], Bounds]) -> Bounds:
    """Enclose non-NaN results. Unknown inputs include both infinities.

    The guarded identities propagate NaNs on both sides. Only use monotone
    operations, rounding endpoints in the output dtype. Never inspect a
    parameter's current value.
    """
    op = eq.primitive
    if op is jax.lax.tanh_p:
        return -1.0, 1.0
    if op is jax.lax.select_n_p:
        choices = [get(x) for x in eq.invars[1:]]
        return min(lo for lo, _ in choices), max(hi for _, hi in choices)
    if op not in (jax.lax.min_p, jax.lax.max_p, jax.lax.add_p, jax.lax.sub_p):
        return _UNKNOWN
    (a, b), (c, d) = map(get, eq.invars)
    if op is jax.lax.min_p:
        return min(a, c), min(b, d)
    if op is jax.lax.max_p:
        return max(a, c), max(b, d)
    if op is jax.lax.sub_p:
        c, d = -d, -c
    dtype = eq.outvars[0].aval.dtype
    with np.errstate(over="ignore"):
        lo, hi = float(dtype.type(a + c)), float(dtype.type(b + d))
    if np.isnan(lo) or np.isnan(hi):
        return _UNKNOWN
    return lo, hi


def bounded_products(program: Any, grouped: dict[Any, tuple[Any, ...]]) -> Any:
    """Factor products and combine exponentials after permitted grouping.

    Only replace private producer pairs. A shared producer would still have
    to run. Use generous margins inside the normal range of each dtype for
    both evaluation orders, and exclude cancellation in the factored sum.
    """
    from collections import Counter

    uses = Counter(v for eq in program.eqns for v in operands(eq))
    uses.update(v for v in program.outvars if isinstance(v, core.Var))
    bounds: dict[Any, Bounds] = {}
    producers = {}
    removed = set()
    body = []

    def get(x: Any) -> Bounds:
        if isinstance(x, core.Literal):
            value = float(x.val)
            return (value, value) if np.isfinite(value) else _UNKNOWN
        return bounds.get(x, _UNKNOWN)

    def rewrite(eq: Any, out: Any) -> list[Any] | None:
        if eq.primitive not in (jax.lax.add_p, jax.lax.sub_p, jax.lax.mul_p):
            return None
        if not all(isinstance(v, core.Var) and v in producers for v in eq.invars):
            return None
        x, y = eq.invars
        if uses[x] != 1 or uses[y] != 1:
            return None
        left, right = producers[x], producers[y]
        if left.primitive is not right.primitive or any(
            v.aval != out.aval for v in (*left.invars, *right.invars, x, y)
        ):
            return None
        single = out.aval.dtype == np.float32
        tmp = core.Var(out.aval)
        if eq.primitive is jax.lax.mul_p:
            if left.primitive is not jax.lax.exp_p or left.params != right.params:
                return None
            args = left.invars + right.invars
            # exp(±80) and exp(±680) are normal in f32 and f64 respectively.
            limit = 40 if single else 340
            if all(-limit <= lo <= hi <= limit for lo, hi in map(get, args)):
                return [
                    eq.replace(primitive=jax.lax.add_p, invars=args, outvars=[tmp]),
                    left.replace(invars=[tmp], outvars=[out]),
                ]
            return None
        if left.primitive is not jax.lax.mul_p:
            return None
        limit = 2.0 ** (30 if single else 250)

        def sign(v: Any) -> int:
            lo, hi = get(v)
            if 1 / limit <= lo <= hi <= limit:
                return 1
            if -limit <= lo <= hi <= -1 / limit:
                return -1
            return 0

        for i, common in enumerate(left.invars):
            for j, other in enumerate(right.invars):
                if _key(common) != _key(other) or not sign(common):
                    continue
                a, b = left.invars[1 - i], right.invars[1 - j]
                direction = 1 if eq.primitive is jax.lax.add_p else -1
                if sign(a) * sign(b) == direction:
                    return [
                        eq.replace(invars=[a, b], outvars=[tmp]),
                        left.replace(invars=[common, tmp], outvars=[out]),
                    ]
        return None

    for eq in program.eqns:
        if len(eq.outvars) == 1:
            out = eq.outvars[0]
            if not out.aval.shape and out.aval.dtype in (np.float32, np.float64):
                replacement = rewrite(eq, out)
                if replacement:
                    body.extend(replacement)
                    removed.update(eq.invars)
                    grouped.pop(out, None)
                    continue
                producers[out] = eq
                bounds[out] = _bounds(eq, get)
        body.append(eq)
    if not removed:
        return program
    for v, terms in list(grouped.items()):
        if v in removed or any(isinstance(t, core.Var) and t in removed for t in terms):
            del grouped[v]
    return fold_constants(_live(program.replace(eqns=body)))


def intern(program: Any) -> Any:
    """Merge pure equations with equal primitive, operands and parameters."""
    aliases: dict[Any, Any] = {}
    seen: dict[Any, Any] = {}
    body = []

    def resolve(x: Any) -> Any:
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


def fold_constants(program: Any, limit: int = 64) -> Any:
    """Evaluate equations whose inputs are all literals into literals.

    Only effect-free equations with outputs of at most ``limit`` elements
    fold; the result is the same primitive evaluated in the same dtype.
    """
    known: dict[Any, Any] = {}
    body = []

    def value(x: Any) -> Any:
        return known.get(x, x) if isinstance(x, core.Var) else x

    for eq in program.eqns:
        args = [value(x) for x in eq.invars]
        constant = (
            not eq.effects
            and all(isinstance(x, core.Literal) for x in args)
            and all(np.prod(v.aval.shape, dtype=int) <= limit for v in eq.outvars)
        )
        if constant:
            with jax.ensure_compile_time_eval():
                results = eq.primitive.bind(*(x.val for x in args), **eq.params)
            if not eq.primitive.multiple_results:
                results = (results,)
            for v, result in zip(eq.outvars, results, strict=True):
                known[v] = core.Literal(np.asarray(result, v.aval.dtype), v.aval)
            continue
        body.append(eq.replace(invars=args))
    return program.replace(eqns=body, outvars=[value(v) for v in program.outvars])


def group_associative(
    program: Any, axis: Callable[[int], Any], operations: tuple[str, ...] = ASSOCIATIVE
) -> tuple[Any, dict[Any, tuple[Any, ...]]]:
    """Combine operands of each associative chain that share a class first.

    A chain is a tree of one scalar binary operation (``add`` or ``mul``)
    whose interior results have no other use. ``axis`` maps a program input
    index to its axis, or None for parameters; an atom's dependency class is
    the set of axes it reads. Returns the rewritten program and, for every
    partial result over one class, the operands it combines.
    """
    grouped: dict[Any, tuple[Any, ...]] = {}
    for name in operations:
        program, found = _group(program, name, axis)
        grouped.update(found)
    return program, grouped


def _group(
    program: Any, name: str, axis: Callable[[int], Any]
) -> tuple[Any, dict[Any, tuple[Any, ...]]]:
    from ._analysis import dependencies

    deps = dependencies(program)

    def classify(x: Any) -> frozenset[Any]:
        if not isinstance(x, core.Var):
            return frozenset()
        return frozenset(a for i in deps[x] if (a := axis(i)) is not None)

    uses: dict[Any, int] = {}
    for eq in program.eqns:
        for v in operands(eq):
            uses[v] = uses.get(v, 0) + 1
    for v in program.outvars:
        if isinstance(v, core.Var):
            uses[v] = uses.get(v, 0) + 1

    def is_link(eq: Any) -> bool:
        return (
            eq.primitive.name == name
            and len(eq.outvars) == 1
            and not eq.outvars[0].aval.shape
            and len(eq.invars) == 2
        )

    chain = {eq.outvars[0]: eq for eq in program.eqns if is_link(eq)}
    interior = {
        v
        for eq in chain.values()
        for v in operands(eq)
        if v in chain and uses.get(v) == 1
    }

    def terms(eq: Any) -> list[Any]:
        found: list[Any] = []
        for x in eq.invars:
            if isinstance(x, core.Var) and x in interior:
                found.extend(terms(chain[x]))
            else:
                found.append(x)
        return found

    grouped: dict[Any, tuple[Any, ...]] = {}
    removed: set[Any] = set()
    replacements: dict[Any, list[Any]] = {}
    for root, eq in chain.items():
        if root in interior:
            continue
        parts = terms(eq)
        classes: dict[frozenset[Any], list[Any]] = {}
        for x in parts:
            classes.setdefault(classify(x), []).append(x)
        if len(classes) == 1:
            grouped[root] = tuple(parts)
            continue
        if all(len(c) == 1 for c in classes.values()):
            continue
        body: list[Any] = []

        def combine(a: Any, b: Any, out: Any = None, eq: Any = eq) -> Any:
            out = core.Var(eq.outvars[0].aval) if out is None else out
            body.append(eq.replace(invars=[a, b], outvars=[out]))
            return out

        totals = []
        for members in classes.values():
            total = members[0]
            for x in members[1:]:
                total = combine(total, x)
            if len(members) > 1:
                grouped[total] = tuple(members)
            totals.append(total)
        total = totals[0]
        for x in totals[1:-1]:
            total = combine(total, x)
        combine(total, totals[-1], root)
        replacements[root] = body
        pending = [x for x in operands(eq) if x in interior]
        while pending:
            v = pending.pop()
            removed.add(v)
            pending.extend(x for x in operands(chain[v]) if x in interior)
    if not replacements:
        return program, grouped
    # Emit each new operation as soon as its operands exist, which keeps
    # partial results next to their operands and the order otherwise intact.
    defined = {*program.invars, *program.constvars}
    pending_eqns = [e for body in replacements.values() for e in body]
    roots = set(replacements)
    eqns: list[Any] = []

    def flush() -> None:
        while pending_eqns:
            ready = next(
                (e for e in pending_eqns if defined.issuperset(operands(e))), None
            )
            if ready is None:
                return
            pending_eqns.remove(ready)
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
    assert not pending_eqns
    return program.replace(eqns=eqns), grouped


def open_jit(program: Any, index: int) -> Any:
    """Expose one ordinary jit body for local cuts, preserving other calls.

    Fresh variables are essential when the same body is invoked twice.
    Keep calls with constants, effects or explicit execution constraints
    opaque. The caller must analyze the resulting graph again.
    """
    call = program.eqns[index]
    p = call.params
    if call.primitive.name not in ("jit", "pjit"):
        raise ValueError("Only ordinary jit calls can be opened.")
    body = p["jaxpr"].jaxpr
    if (
        call.effects
        or body.constvars
        or any(p.get("donated_invars", ()))
        or p.get("compiler_options_kvs")
        or any(
            x is not None for k in ("in_layouts", "out_layouts") for x in p.get(k, ())
        )
        or any(
            isinstance(x, jax.sharding.Sharding)
            for k in ("in_shardings", "out_shardings")
            for x in p.get(k, ())
        )
    ):
        raise ValueError("Cannot open a constrained or closed-over jit call.")
    names = dict(zip(body.invars, call.invars, strict=True))

    def resolve(x):
        return names.get(x, x) if isinstance(x, core.Var) else x

    eqns = list(program.eqns[:index])
    for eq in body.eqns:
        fresh = [core.Var(v.aval) for v in eq.outvars]
        eqns.append(eq.replace(invars=list(map(resolve, eq.invars)), outvars=fresh))
        names.update(zip(eq.outvars, fresh, strict=True))
    names = dict(zip(call.outvars, map(resolve, body.outvars), strict=True))
    for eq in program.eqns[index + 1 :]:
        eqns.append(eq.replace(invars=list(map(resolve, eq.invars))))
    return program.replace(eqns=eqns, outvars=list(map(resolve, program.outvars)))

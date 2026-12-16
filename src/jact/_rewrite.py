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
  Rounding, overflow and underflow can differ from the written order, so
  results agree only to rounding.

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
    dependency class. The strict policy (the default) keeps the written
    arithmetic.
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
    and the matching squeeze. Preserve conversions and all arithmetic.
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
    if aliases:
        live = {x for x in outputs if isinstance(x, core.Var)}
        kept = []
        for eq in reversed(body):
            if eq.effects or live.intersection(eq.outvars):
                kept.append(eq)
                live.update(operands(eq))
        body = kept[::-1]
    return program.replace(eqns=body, outvars=outputs)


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

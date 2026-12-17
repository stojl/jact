"""Structural analysis of traced pointwise programs.

The analysis annotates every intermediate value of a traced program with
facts about the computation graph and emits candidate cuts; it decides
nothing. Physical placement (``_physical.place``) chooses among the
candidates. Annotations describe structure only: no model family, link
function or fitted format appears here.

Program inputs are ``(t, d, *policy_leaves, *parameter_leaves)``: time,
duration, the leaves of one policy's inputs and the shared parameter leaves.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from jax.extend import core

from ._sampling import Context

Axis = Literal["time", "duration", "policy"]
AXIS_NAMES: tuple[Axis, Axis, Axis] = ("time", "duration", "policy")

# Primitives that read tables or reduce: lookups, loops and contractions.
LOOKUPS = frozenset(
    ("gather", "dynamic_slice", "while", "scan", "dot_general", "sort", "cumsum")
)
CALLS = frozenset(("jit", "pjit", "dot_general", "scan", "cond"))


def operands(eq: Any) -> list[Any]:
    return [v for v in eq.invars if isinstance(v, core.Var)]


def primitives(eq: Any) -> frozenset[str]:
    """Primitive names of an equation, including nested programs."""
    names = {eq.primitive.name}
    for param in eq.params.values():
        for inner in param if isinstance(param, (tuple, list)) else (param,):
            inner = getattr(inner, "jaxpr", inner)
            if isinstance(inner, core.Jaxpr):
                for nested in inner.eqns:
                    names |= primitives(nested)
    return frozenset(names)


# Call-like primitives and the parameter holding their body.
_BODIES = {
    "jit": "jaxpr",
    "pjit": "jaxpr",
    "closed_call": "call_jaxpr",
    "core_call": "call_jaxpr",
    "remat": "jaxpr",
    "checkpoint": "jaxpr",
}


def _body(eq: Any) -> Any:
    name = _BODIES.get(eq.primitive.name)
    inner = eq.params.get(name) if name else None
    return getattr(inner, "jaxpr", inner)


def _reads(program: Any, inputs: list[frozenset[int]]) -> list[frozenset[int]]:
    """For each output of ``program``, the union of the inputs it reads."""
    deps = dependencies(program, inputs)
    return [
        deps[v] if isinstance(v, core.Var) else frozenset() for v in program.outvars
    ]


def _scan_reads(eq: Any, args: list[frozenset[int]]) -> list[frozenset[int]]:
    """Compose the body relation by squaring, without unrolling the scan.

    Constants and whole scanned inputs keep their identities. Carry leaves
    are replaced each iteration, while stacked outputs accumulate reads of
    *all* iterations. Direction changes element order, not leaf identities.
    """
    p = eq.params
    start, count = p["num_consts"], p["num_carry"]
    end = start + count
    n = len(args)
    state = args + [frozenset()] * (len(eq.outvars) - count)
    identity = [frozenset((i,)) for i in range(len(state))]
    body = _reads(p["jaxpr"].jaxpr, identity[:n])
    step = identity.copy()
    step[start:end] = body[:count]
    for i, reads in enumerate(body[count:], n):
        step[i] |= reads

    def apply(inputs):
        return [frozenset().union(*(inputs[i] for i in row)) for row in step]

    length = p["length"]
    while length:
        if length & 1:
            state = apply(state)
        length >>= 1
        if length:
            step = apply(step)
    return state[start:end] + state[n:]


def dependencies(
    program: Any, inputs: list[frozenset[int]] | None = None
) -> dict[Any, frozenset[int]]:
    """Program inputs each value reads, looking inside nested programs.

    By default input ``i`` is ``{i}``. Each output of a call reads only what
    its body reads; a pure conditional reads its predicate and what any
    branch reads. Static fori_loop lowers to scan. Dynamic loops and calls
    with custom derivatives are opaque because primal reads alone need not
    describe the operands required for differentiation.
    """
    if inputs is None:
        inputs = [frozenset((i,)) for i in range(len(program.invars))]
    deps: dict[Any, frozenset[int]] = dict(zip(program.invars, inputs, strict=True))
    deps.update(dict.fromkeys(program.constvars, frozenset()))

    def read(x: Any) -> frozenset[int]:
        return deps[x] if isinstance(x, core.Var) else frozenset()

    for eq in program.eqns:
        args = [read(x) for x in eq.invars]
        body = _body(eq)
        branches = eq.params.get("branches") if eq.primitive.name == "cond" else None
        if body is not None and len(body.invars) == len(args):
            outs = _reads(body, args)
        elif eq.primitive.name == "scan" and not eq.effects:
            outs = _scan_reads(eq, args)
        elif branches:
            outs = [args[0]] * len(eq.outvars)
            for branch in branches:
                inner = getattr(branch, "jaxpr", branch)
                outs = [
                    a | b for a, b in zip(outs, _reads(inner, args[1:]), strict=True)
                ]
        else:
            outs = [frozenset().union(*args)] * len(eq.outvars)
        deps.update(zip(eq.outvars, outs, strict=True))
    return deps


COMPARISONS = frozenset(("lt", "le", "gt", "ge", "eq", "ne"))


@dataclass(frozen=True)
class Constant:
    """A literal threshold, by value and dtype."""

    value: float
    dtype: str


def _atom(x: Any) -> Any:
    if isinstance(x, core.Literal):
        return Constant(float(np.asarray(x.val)), str(np.asarray(x.val).dtype))
    return x


# A value's dependence on one input: absent (None), only through comparisons
# with these thresholds (a frozenset of atoms), or anything else (CONTINUOUS).
CONTINUOUS = "continuous"


def regions(program: Any, inputs: list[Any]) -> dict[Any, Any]:
    """How each value depends on one axis, given the inputs' dependence.

    ``inputs`` holds, per program input, None (independent of the axis),
    ``CONTINUOUS`` (the axis itself or any function of it) or a frozenset of
    thresholds. A comparison of the axis input itself with an operand
    independent of the axis yields a regional value with that threshold; a
    value combining only regional and independent operands stays regional.
    Such a value is constant between consecutive thresholds, so it can be
    evaluated once per region. Nested calls are analyzed with their body;
    any other nested program is continuous if an operand depends on the
    axis. Thresholds are atoms of ``program``.
    """
    axis_vars = {
        v for v, s in zip(program.invars, inputs, strict=True) if s is CONTINUOUS
    }

    return _regions(program, inputs, axis_vars)


def _regions(program: Any, inputs: list[Any], axis_vars: set[Any]) -> dict[Any, Any]:
    # Only direct bindings preserve the coordinate. A continuous expression
    # passed to a call need not cross a threshold at the same axis value.
    state: dict[Any, Any] = dict(zip(program.invars, inputs, strict=True))
    state.update(dict.fromkeys(program.constvars))

    def on_axis(x: Any) -> bool:
        return isinstance(x, core.Var) and x in axis_vars

    def of(x: Any) -> Any:
        return state.get(x) if isinstance(x, core.Var) else None

    for eq in program.eqns:
        args = [of(x) for x in eq.invars]
        body = _body(eq)
        if eq.primitive.name in COMPARISONS and len(eq.invars) == 2:
            x, y = eq.invars
            if x is y and on_axis(x):  # The sampled axis is never NaN.
                out = frozenset()
            elif (on_axis(x) and args[1] is None) or (on_axis(y) and args[0] is None):
                out = frozenset((_atom(y if on_axis(x) else x),))
            elif CONTINUOUS in args:
                out = CONTINUOUS
            else:
                found = [a for a in args if a is not None]
                out = frozenset().union(*found) if found else None
            outs = [out]
        elif body is not None and len(body.invars) == len(args):
            mapping = dict(zip(body.invars, eq.invars, strict=True))
            direct = {v for v, arg in mapping.items() if on_axis(arg)}
            inner = _regions(body, args, direct)
            outs = []
            for v in body.outvars:
                value = inner.get(v) if isinstance(v, core.Var) else None
                if isinstance(value, frozenset):
                    # Name thresholds in this program: a body input maps to
                    # its operand; atoms from outside stay; a value computed
                    # inside the body cannot be named here.
                    inside = set(body.constvars) | {
                        o for e in body.eqns for o in e.outvars
                    }
                    if any(a in inside for a in value if not isinstance(a, Constant)):
                        value = CONTINUOUS
                    else:
                        value = frozenset(
                            _atom(mapping[a]) if a in mapping else a for a in value
                        )
                outs.append(value)
        elif CONTINUOUS in args or (
            any(a is not None for a in args)
            and (_body(eq) or eq.params.get("branches"))
        ):
            outs = [CONTINUOUS] * len(eq.outvars)
        else:
            found = [a for a in args if a is not None]
            outs = [frozenset().union(*found) if found else None] * len(eq.outvars)
        state.update(zip(eq.outvars, outs, strict=True))
    return state


@dataclass(frozen=True)
class Annotation:
    """Facts about one intermediate value of the program.

    ``dependencies`` is its dependency class, any subset of time, duration
    and policy: the empty class is global. ``parameters`` lists the shared
    parameter leaves it reads. ``depth`` is the longest chain of operations
    from the inputs and ``operations`` the number of equations it needs.
    ``heavy`` marks a call or contraction, or a grouped sum of heavy terms;
    ``lookup`` a time- or duration-dependent value that reads a table or
    reduces. ``contexts`` are the sampling contexts of its consumers. A
    ``candidate`` can be cut out of the loop: a floating-point value
    needed by at least one consumer.
    """

    var: Any
    index: int
    primitive: str
    operands: tuple[Any, ...]
    dependencies: frozenset[Axis]
    parameters: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: Any
    depth: int
    operations: int
    heavy: bool
    lookup: bool
    consumers: frozenset[str]
    contexts: frozenset[Context]
    candidate: bool
    # For time and duration: the thresholds if the value depends on that
    # axis only through comparisons, so it is constant between them.
    regional: Mapping[Axis, frozenset[Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Analysis:
    """Annotations in program order, with the program's named outputs."""

    program: Any
    outputs: Mapping[str, Any]
    annotations: tuple[Annotation, ...]

    def __getitem__(self, var: Any) -> Annotation:
        return self._by_var[var]

    @property
    def _by_var(self) -> dict[Any, Annotation]:
        found = self.__dict__.get("_index")
        if found is None:
            found = {a.var: a for a in self.annotations}
            object.__setattr__(self, "_index", found)
        return found

    def candidates(self) -> tuple[Annotation, ...]:
        return tuple(a for a in self.annotations if a.candidate)

    def needed(self, output: Any, cuts: Mapping[Any, Any]) -> set[Any]:
        """Values an output reads directly, walking back but stopping at cuts."""
        needed = {output} if isinstance(output, core.Var) else set()
        for annotation in reversed(self.annotations):
            v = annotation.var
            if v in needed and v not in cuts:
                needed.remove(v)
                needed.update(annotation.operands)
        return needed


def analyze(
    program: Any,
    outputs: Mapping[str, Any],
    dependencies: Mapping[Any, frozenset[int]],
    consumers: Mapping[Any, set[str]],
    grouped: Mapping[Any, tuple[Any, ...]],
    contexts: Mapping[str, frozenset[Context]] | None = None,
    policy: int = 1,
) -> Analysis:
    """Annotate every equation output of ``program`` with ``policy`` row leaves."""
    first = 2 + policy

    def axis(i: int) -> Axis | None:
        return (
            "time"
            if i == 0
            else "duration"
            if i == 1
            else "policy"
            if i < first
            else None
        )

    contexts = contexts or {}
    finals = {v for v in outputs.values() if isinstance(v, core.Var)}
    by_axis = {}
    for i, name in ((0, "time"), (1, "duration")):
        start: list[Any] = [None] * len(program.invars)
        start[i] = CONTINUOUS
        by_axis[name] = regions(program, start)
    depth: dict[Any, int] = {}
    cone: dict[Any, frozenset[int]] = {}
    heavy: dict[Any, bool] = {}
    lookup: dict[Any, bool] = {}
    annotations = []
    for index, eq in enumerate(program.eqns):
        names = primitives(eq)
        args = operands(eq)
        for v in eq.outvars:
            depth[v] = 1 + max((depth.get(a, 0) for a in args), default=0)
            cone[v] = frozenset((index,)).union(
                *(cone.get(a, frozenset()) for a in args)
            )
            axes: frozenset[Axis] = frozenset(
                a for i in dependencies[v] if (a := axis(i)) is not None
            )
            lookup[v] = bool(axes and names & LOOKUPS) or any(
                lookup.get(a, False) for a in args
            )
            heavy[v] = eq.primitive.name in CALLS or (
                v in grouped
                and any(
                    heavy.get(t, False) for t in grouped[v] if isinstance(t, core.Var)
                )
            )
            readers = frozenset(consumers[v])
            annotations.append(
                Annotation(
                    var=v,
                    index=index,
                    primitive=eq.primitive.name,
                    operands=tuple(args),
                    dependencies=axes,
                    parameters=tuple(
                        sorted(i - first for i in dependencies[v] if i >= first)
                    ),
                    shape=tuple(v.aval.shape),
                    dtype=v.aval.dtype,
                    depth=depth[v],
                    operations=len(cone[v]),
                    heavy=heavy[v],
                    lookup=lookup[v],
                    consumers=readers,
                    contexts=frozenset().union(
                        *(contexts.get(name, frozenset()) for name in readers)
                    ),
                    regional={
                        name: found
                        for name, axis_state in by_axis.items()
                        if isinstance(found := axis_state.get(v), frozenset)
                    },
                    candidate=(
                        # A final lookup may require preparation for a scalar
                        # kernel. A global result can be shared across calls.
                        (v not in finals or not axes or (lookup[v] and heavy[v]))
                        and bool(readers)
                        and v.aval.dtype in (jnp.float32, jnp.float64)
                    ),
                )
            )
    return Analysis(program, dict(outputs), tuple(annotations))

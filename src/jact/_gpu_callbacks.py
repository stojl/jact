"""Lower a single policy/cell expression to scalar operations for Triton.

JAX 0.4.38's Pallas Triton backend lacks slice and concatenate (including
stack used by grouped intensities). Resolve small static feature axes during
tracing. The object arrays below contain scalar tracers, never policy data.
The caller explicitly promises locality. This is not a test of independence.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import _gpu_compat as compat
from ._pointwise import Expressions


class Unsupported(ValueError):
    """Known limitation detected before generating the kernel."""


_ELEMENTWISE = frozenset(
    """
    abs add and ceil clamp convert_element_type cos div eq exp expm1 floor ge gt
    integer_pow le log log1p logistic lt max min mul ne neg not or
    rsqrt select_n sin sqrt square stop_gradient sub tanh xor
""".split()
)
_REDUCTIONS = {
    "reduce_sum": jax.lax.add,
    "reduce_max": jax.lax.max,
    "reduce_min": jax.lax.min,
    "reduce_prod": jax.lax.mul,
    "reduce_or": jax.lax.bitwise_or,
    "reduce_and": jax.lax.bitwise_and,
}
_LAYOUT = {
    "broadcast_in_dim",
    "concatenate",
    "reshape",
    "slice",
    "squeeze",
    "transpose",
    "dynamic_slice",
    *_REDUCTIONS,
    "dot_general",
}


def validate(program: Any, labels: list[str] | None = None) -> None:
    # Use the same dependency and consumer trace as scalar vectorization.
    ir = Expressions.analyze(
        program, labels if labels is not None else ["Callback"] * len(program.outvars)
    )

    def context(var):
        return ", ".join(sorted(ir.consumers.get(var, ()))) or "Callback"

    if program.effects:
        raise Unsupported("Pallas callbacks must be pure.")
    for var in (
        *program.invars,
        *program.constvars,
        *(v for eq in program.eqns for v in eq.outvars),
    ):
        if not math.prod(var.aval.shape):
            raise Unsupported(f"{context(var)}: Empty Pallas callback array.")
        if var.aval.dtype not in (
            jnp.float32,
            jnp.float64,
            jnp.int32,
            jnp.int64,
            jnp.bool_,
        ):
            raise Unsupported(
                f"{context(var)}: Unsupported Pallas callback dtype {var.aval.dtype}."
            )
    for eq in program.eqns:
        name = compat.operation(eq)
        label = context(eq.outvars[0]) if eq.outvars else "Callback"
        if name == "dot_general":
            (lhs, rhs), _ = eq.params["dimension_numbers"]
            if (
                len(lhs) != 1
                or len(rhs) != 1
                or eq.outvars[0].aval.dtype not in (jnp.float32, jnp.float64)
                or any(v.aval.dtype != eq.outvars[0].aval.dtype for v in eq.invars)
                or eq.params.get("precision") != (jax.lax.Precision.HIGHEST,) * 2
            ):
                raise Unsupported(
                    f"{label}: expected a same-dtype floating dot with one contracting "
                    "axis and precision='highest'."
                )
        if nested := compat.subprograms(eq):
            for branch in nested:
                validate(branch.jaxpr, [context(v) for v in eq.outvars])
            continue
        if name == "select_n" and (
            len(eq.invars) != 3 or eq.invars[0].aval.dtype != jnp.bool_
        ):
            raise Unsupported(f"{label}: Pallas only supports boolean select_n.")
        if name not in _ELEMENTWISE | _LAYOUT:
            raise Unsupported(
                f"{label}: Unsupported Pallas callback operation {name!r}."
            )


def resources(program):
    """Estimate logical live bytes and scalar expansion for a single cell.

    Count inputs until their last consumer and charge each equation for its
    outputs before releasing operands. Nested programs borrow their arguments.
    Layout changes can alias values, so this is deliberately conservative.
    """

    def elements(v):
        return math.prod(v.aval.shape)

    def size(v):
        return elements(v) * v.aval.dtype.itemsize

    uses = Counter(id(v) for eq in program.eqns for v in eq.invars)
    uses.update(id(v) for v in program.outvars)
    live = {id(v): size(v) for v in (*program.invars, *program.constvars)}
    peak = sum(live.values())
    cost = sum(elements(v) for v in (*program.invars, *program.constvars))
    for eq in program.eqns:
        name = compat.operation(eq)
        count = sum(elements(v) for v in eq.outvars)
        if name == "dot_general":
            (lhs, _), _ = eq.params["dimension_numbers"]
            count *= 2 * eq.invars[0].aval.shape[lhs[0]]
        elif name in _REDUCTIONS:
            count = elements(eq.invars[0])
        elif name == "dynamic_slice":
            shape = list(eq.invars[0].aval.shape)
            for i, width in enumerate(eq.params["slice_sizes"]):
                offsets = shape[i] - width
                shape[i] = width
                count += offsets * math.prod(shape)
        cost += count
        live.update((id(v), size(v)) for v in eq.outvars)
        peak = max(peak, sum(live.values()))
        for branch in compat.subprograms(eq):
            nested_peak, nested_cost = resources(branch.jaxpr)
            borrowed = sum(size(v) for v in branch.jaxpr.invars)
            peak = max(peak, sum(live.values()) + nested_peak - borrowed)
            cost += nested_cost
        for v in eq.invars:
            uses[id(v)] -= 1
            if not uses[id(v)]:
                live.pop(id(v), None)
    return peak, cost


def measured_operations(program, payments):
    """Bound callback work by the two measured scalar profiles, including JITs."""
    counts = Counter()

    def count(body):
        for eq in body.eqns:
            name = compat.operation(eq)
            if name == "jit":
                count(compat.subprograms(eq)[0].jaxpr)
            else:
                counts[name] += 1

    count(program)
    limits = Counter(
        mul=29 if payments else 16,
        add=18 if payments else 12,
        sub=3,
        div=1,
        neg=4,
        exp=8 if payments else 5,
        sin=1,
        ge=3 if payments else 0,
        select_n=3 if payments else 0,
        broadcast_in_dim=15 if payments else 5,
        convert_element_type=3 if payments else 0,
    )
    return counts <= limits


def constants(closed):
    """Pass nested captures as kernel operands in evaluation order."""
    yield from closed.consts
    for eq in closed.jaxpr.eqns:
        for branch in compat.subprograms(eq):
            yield from constants(branch)


def _scalar(value):
    arr = np.empty((), dtype=object)
    arr[()] = value
    return arr


def load(ref, policy=None):
    """Restore a singleton policy axis. Shared parameters have no policy axis."""
    shape = ref.shape if policy is None else (1, *ref.shape[1:])
    values = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        key = index if policy is None else (policy, *index[1:])
        values[index] = ref[key]
    return values


def _select(predicate, yes, no):
    result = np.empty(yes.shape, dtype=object)
    for index in np.ndindex(yes.shape):
        result[index] = jax.lax.select(predicate, yes[index], no[index])
    return result


def _dynamic_slice(array, starts, sizes):
    # JAX has already normalized negative Python indices. Dynamic slice
    # clamps each start to the last position that fits the full window.
    for axis, (start, width) in enumerate(zip(starts, sizes, strict=True)):
        selected = array.take(range(width), axis=axis)
        for offset in range(1, array.shape[axis] - width + 1):
            window = array.take(range(offset, offset + width), axis=axis)
            selected = _select(start.item() >= offset, window, selected)
        array = selected
    return array


def _reduce(array, axes, combine, shape):
    # Move the reduced axes to the end and fold scalar tracers, including
    # comparisons for which NumPy would try to concretize a tracer.
    axes = tuple(axes)
    keep = tuple(i for i in range(array.ndim) if i not in axes)
    rows = array.transpose(keep + axes).reshape((*shape, -1))
    result = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        row = rows[index]
        value = row[0]
        for x in row[1:]:
            value = combine(value, x)
        result[index] = value
    return result


def _dot(left, right, dimensions, shape):
    (lhs, rhs), (lhs_batch, rhs_batch) = dimensions

    def prepare(x, batch, contraction):
        remaining = tuple(i for i in range(x.ndim) if i not in batch)
        return x.transpose(tuple(batch) + remaining), remaining.index(contraction[0])

    a, i = prepare(left, lhs_batch, lhs)
    b, j = prepare(right, rhs_batch, rhs)
    result = np.empty(shape, dtype=object)
    for index in np.ndindex(shape[: len(lhs_batch)]):
        product = np.tensordot(a[index], b[index], axes=((i,), (j,)))
        result[index] = product.item() if not product.ndim else product
    return result


def _apply(eq, args):
    name = compat.operation(eq)
    params = eq.params
    shape = eq.outvars[0].aval.shape
    if name == "broadcast_in_dim":
        dims = [1] * len(shape)
        for i, size in zip(params["broadcast_dimensions"], args[0].shape):
            dims[i] = size
        return np.broadcast_to(args[0].reshape(dims), shape)
    if name == "concatenate":
        return np.concatenate(args, axis=params["dimension"])
    if name == "dynamic_slice":
        return _dynamic_slice(args[0], args[1:], params["slice_sizes"])
    if name == "slice":
        strides = params["strides"] or (1,) * len(shape)
        return args[0][
            tuple(map(slice, params["start_indices"], params["limit_indices"], strides))
        ]
    if name in ("squeeze", "reshape"):
        x = args[0]
        if name == "reshape" and params["dimensions"] is not None:
            x = x.transpose(params["dimensions"])
        return x.reshape(shape)
    if name == "transpose":
        return args[0].transpose(params["permutation"])
    if name == "dot_general":
        return _dot(args[0], args[1], params["dimension_numbers"], shape)
    if name in _REDUCTIONS:
        return _reduce(args[0], params["axes"], _REDUCTIONS[name], shape)

    # Promotion is already explicit in the traced program. Keep scalar
    # intermediates strong so Triton uses the specified math precision:
    # Pallas matches a weak float64 operand to the float32 libdevice
    # overload of functions such as exp, which then returns float32.
    if name == "convert_element_type" and params.get("weak_type"):
        params = dict(params, weak_type=False)
    result = np.empty(shape, dtype=object)
    arrays = [np.broadcast_to(x, shape) for x in args]
    for index in np.ndindex(shape):
        operands = (_strong(x[index]) for x in arrays)
        result[index] = eq.primitive.bind(*operands, **params)
    return result


def _strong(x):
    aval = getattr(x, "aval", None)
    if aval is None or not getattr(aval, "weak_type", False):
        return x
    return jax.lax.convert_element_type(x, aval.dtype)


def _live(program, outputs):
    """Equations that the selected outputs need."""
    needed = {id(program.outvars[k]) for k in outputs}
    live = set()
    for i, eq in reversed(tuple(enumerate(program.eqns))):
        if any(id(v) in needed for v in eq.outvars):
            live.add(i)
            needed.update(id(v) for v in eq.invars)
    return live


def _evaluate(program, inputs, captured, outputs=None):
    outputs = range(len(program.outvars)) if outputs is None else outputs
    live = _live(program, outputs)
    env = dict(zip(program.invars, inputs, strict=True))
    for var in program.constvars:
        env[var] = next(captured)

    def read(v):
        value = compat.literal(v)
        return env[v] if value is None else _scalar(value)

    for i, eq in enumerate(program.eqns):
        nested = compat.subprograms(eq)
        if i not in live:
            for branch in nested:
                for _ in constants(branch):
                    next(captured)
            continue
        args = [read(x) for x in eq.invars]
        if not nested:
            env[eq.outvars[0]] = _apply(eq, args)
            continue
        if compat.operation(eq) == "cond":
            # Pure branches can be selected independently per policy and
            # duration, even inside the vectorized cohort expression.
            values = _evaluate(nested[0].jaxpr, args[1:], captured)
            for index, branch in enumerate(nested[1:], 1):
                other = _evaluate(branch.jaxpr, args[1:], captured)
                values = tuple(
                    _select(args[0].item() == index, yes, no)
                    for yes, no in zip(other, values, strict=True)
                )
        else:
            values = _evaluate(nested[0].jaxpr, args, captured)
        env.update(zip(eq.outvars, values, strict=True))
    return tuple(
        read(v) if k in outputs else None for k, v in enumerate(program.outvars)
    )


def bind(program, policy, inputs, constants, whole=()):
    whole = tuple(whole) or (False,) * len(inputs)
    covariates = tuple(
        load(ref, policy if ref.ndim and not w else None)
        for ref, w in zip(inputs, whole, strict=True)
    )
    shared = tuple(load(ref) for ref in constants)

    def evaluate(t, d, prepared=(), outputs=None) -> tuple[Any, ...]:
        """Evaluate the program's outputs, or only those in ``outputs``."""
        operands = tuple(_scalar(x) for x in prepared)
        args = (_scalar(t), _scalar(d).reshape(1, 1), *operands, *covariates)
        values = _evaluate(program, args, iter(shared), outputs)
        return tuple(None if v is None else v.item() for v in values)

    return evaluate

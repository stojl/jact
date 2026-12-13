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


class Unsupported(ValueError):
    """Known limitation detected before generating the kernel."""


_ELEMENTWISE = frozenset(
    """
    abs add and clamp convert_element_type cos div eq exp expm1 ge gt
    integer_pow le log log1p logistic lt max min mul ne neg not or
    rsqrt select_n sin sqrt stop_gradient sub tanh xor
""".split()
)
_LAYOUT = {
    "broadcast_in_dim",
    "concatenate",
    "reshape",
    "slice",
    "squeeze",
    "transpose",
    "reduce_sum",
    "dot_general",
}


def validate(program: Any, labels: list[str] | None = None) -> None:
    # Track consumers through shared fields so diagnostics identify a public
    # callback even when the offending operation sits inside a nested jit.
    consumers: dict[int, str] = {}
    if labels is not None:
        for var, label in zip(program.outvars, labels, strict=True):
            consumers[id(var)] = label
        for equation in reversed(program.eqns):
            for out in equation.outvars:
                if id(out) in consumers:
                    for var in equation.invars:
                        consumers[id(var)] = consumers[id(out)]

    def context(var):
        return consumers.get(id(var), "Callback")

    if program.effects:
        raise Unsupported("Pallas callbacks must be pure.")
    for var in (
        *program.invars,
        *program.constvars,
        *(v for eq in program.eqns for v in eq.outvars),
    ):
        if math.prod(var.aval.shape) > 64:
            raise Unsupported(
                f"{context(var)}: Pallas supports at most 64 values per cell array."
            )
        if var.aval.dtype not in (jnp.float32, jnp.int32, jnp.bool_):
            raise Unsupported(
                f"{context(var)}: Unsupported Pallas callback dtype {var.aval.dtype}."
            )
    for eq in program.eqns:
        name = compat.operation(eq)
        label = context(eq.outvars[0]) if eq.outvars else "Callback"
        if name == "dot_general":
            (lhs, rhs), batch = eq.params["dimension_numbers"]
            if (
                any(batch)
                or len(lhs) != 1
                or len(rhs) != 1
                or any(v.aval.dtype != jnp.float32 for v in (*eq.invars, *eq.outvars))
                or eq.params.get("precision") != (jax.lax.Precision.HIGHEST,) * 2
            ):
                raise Unsupported(
                    f"{label}: expected a float32 dot with one contracting "
                    "axis, no batch axes and precision='highest'."
                )
        if (nested := compat.nested_jit(eq)) is not None:
            if nested.consts:
                raise Unsupported("Nested JIT constants are unsupported by Pallas.")
            validate(nested.jaxpr, [context(v) for v in eq.outvars])
            continue
        if name == "select_n" and (
            len(eq.invars) != 3 or eq.invars[0].aval.dtype != jnp.bool_
        ):
            raise Unsupported("Pallas only supports boolean selections.")
        if name not in _ELEMENTWISE | _LAYOUT:
            raise Unsupported(
                f"{label}: Unsupported Pallas callback operation {name!r}."
            )


def measured_operations(program, payments):
    """Bound callback work by the two measured scalar profiles, including JITs."""
    counts = Counter()

    def count(body):
        for eq in body.eqns:
            if (nested := compat.nested_jit(eq)) is not None:
                count(nested.jaxpr)
            else:
                counts[compat.operation(eq)] += 1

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
        (lhs, rhs), _ = params["dimension_numbers"]
        # Object arrays keep these contractions as bounded scalar operations
        # on the feature axes inside a single policy and cell.
        return np.asarray(
            np.tensordot(args[0], args[1], axes=(lhs, rhs)), dtype=object
        ).reshape(shape)
    if name == "reduce_sum":
        return args[0].sum(axis=params["axes"], keepdims=True).reshape(shape)

    result = np.empty(shape, dtype=object)
    arrays = [np.broadcast_to(x, shape) for x in args]
    for index in np.ndindex(shape):
        result[index] = eq.primitive.bind(*(x[index] for x in arrays), **params)
    return result


def _evaluate(program, inputs, constants):
    env = dict(zip(program.invars, inputs, strict=True))
    env.update(zip(program.constvars, constants, strict=True))

    def read(v):
        value = compat.literal(v)
        return env[v] if value is None else _scalar(value)

    for eq in program.eqns:
        args = [read(x) for x in eq.invars]
        if (nested := compat.nested_jit(eq)) is not None:
            values = _evaluate(nested.jaxpr, args, ())
            env.update(zip(eq.outvars, values, strict=True))
        else:
            env[eq.outvars[0]] = _apply(eq, args)
    return tuple(read(v) for v in program.outvars)


def bind(program, policy, inputs, constants):
    covariates = tuple(load(ref, policy if ref.ndim else None) for ref in inputs)
    shared = tuple(load(ref) for ref in constants)

    def evaluate(t, d):
        args = (_scalar(t), _scalar(d).reshape(1, 1), *covariates)
        return tuple(v.item() for v in _evaluate(program, args, shared))

    return evaluate

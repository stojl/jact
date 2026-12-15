"""Evaluate pointwise functions on the solver's array layouts.

A pointwise function sees one policy at one time and duration. Jact owns the
policy and duration axes. Inside the solver every pointwise derived field is
kept in *execution form*: two leading axes ``(policy, duration)`` of full
size or one, followed by the field's intrinsic shape. Solve inputs keep their
ordinary layout, a leading policy axis for policy inputs and no axis for
shared inputs and scalars.

Evaluation traces the function once on a single cell, finds which arguments
reach its outputs and maps only over the axes those arguments vary along.
A rate that ignores duration therefore stays narrow along the duration grid.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax.extend import core

Mode = Literal["field", "grid", "group", "vector"]
Role = Literal["policy", "shared", "exec", "time"]


class Pointwise:
    """A function written for one policy at one time and duration.

    Call it directly with scalars for testing. The solver evaluates it on
    its own grids and never passes batch or duration axes.
    """

    def __init__(self, fn: Callable[..., Any]):
        if isinstance(fn, Pointwise):
            fn = fn.fn
        if not callable(fn):
            raise TypeError("pointwise() requires a callable.")
        self.fn = fn
        self.__wrapped__ = fn
        functools.update_wrapper(self, fn, updated=())
        # Cell analyses by call signature; see ``_analyse``.
        self._analyses: dict[Any, _Analysis] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    @functools.cached_property
    def _parameters(self) -> tuple[inspect.Parameter, ...] | None:
        try:
            return tuple(inspect.signature(self.fn).parameters.values())
        except (TypeError, ValueError):
            return None

    def reads(self) -> frozenset[str] | None:
        """Keyword names this function can read, or None for ``**kwargs``."""
        parameters = self._parameters
        if parameters is None or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
        ):
            return None
        return frozenset(
            p.name
            for p in parameters
            if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
        )

    def select(self, values: Mapping[str, Any], positional: int = 0) -> dict[str, Any]:
        """Keep the inputs and fields the function names.

        Raises ``KeyError`` for a required keyword that is unavailable.
        """
        parameters = self._parameters
        if parameters is None or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
        ):
            return dict(values)
        named = [
            p
            for i, p in enumerate(parameters)
            if p.kind is p.KEYWORD_ONLY
            or (p.kind is p.POSITIONAL_OR_KEYWORD and i >= positional)
        ]
        for p in named:
            if p.name not in values and p.default is inspect.Parameter.empty:
                raise KeyError(p.name)
        return {p.name: values[p.name] for p in named if p.name in values}

    def __repr__(self) -> str:
        return f"pointwise({self.fn!r})"


def is_pointwise(fn: object) -> bool:
    return isinstance(fn, Pointwise)


def _as_array(x: Any) -> Any:
    return x if hasattr(x, "aval") else jnp.asarray(x)


def _abstract(x: Any, shape: tuple[int, ...]) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(
        shape, x.dtype, weak_type=bool(getattr(x.aval, "weak_type", False))
    )


def _dependencies(program: Any) -> frozenset[int]:
    """Input positions reaching any output. Nested programs count as opaque."""
    deps: dict[Any, frozenset[int]] = {
        v: frozenset((i,)) for i, v in enumerate(program.invars)
    }
    for eq in program.eqns:
        used = frozenset().union(
            *(deps.get(v, frozenset()) for v in eq.invars if isinstance(v, core.Var))
        )
        deps.update(dict.fromkeys(eq.outvars, used))
    return frozenset().union(
        *(deps.get(v, frozenset()) for v in program.outvars if isinstance(v, core.Var))
    )


class _Analysis(NamedTuple):
    """What one trace of a cell tells the evaluator. Holds no tracers."""

    used: frozenset[int]
    out_structure: Any
    out_shapes: tuple[tuple[int, ...], ...]


_ANALYSIS_LIMIT = 256


def _analyse(
    fn: Pointwise, cell: Callable[..., Any], key: Any, avals: list[Any]
) -> _Analysis:
    """Trace ``cell`` once per call signature and remember its dependencies.

    The same function is evaluated at several solver contexts and call
    sites with identical cell signatures; tracing it again for each only
    lengthens compilation.
    """
    try:
        cached = fn._analyses.get(key)
    except TypeError:  # unhashable static structure
        key, cached = None, None
    if cached is not None:
        return cached
    closed, shapes = jax.make_jaxpr(cell, return_shape=True)(*avals)
    analysis = _Analysis(
        _dependencies(closed.jaxpr),
        jax.tree.structure(shapes),
        tuple(tuple(x.shape) for x in jax.tree.leaves(shapes)),
    )
    if key is not None and len(fn._analyses) < _ANALYSIS_LIMIT:
        fn._analyses[key] = analysis
    return analysis


def _take(x: Any, axis: int, keep: bool) -> Any:
    if keep:
        return x
    if x.shape[axis] == 1:
        return jax.lax.squeeze(x, (axis,))
    return jax.lax.index_in_dim(x, 0, axis, keepdims=False)


def apply(
    fn: Pointwise,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    roles: Mapping[str, Role],
    mode: Mode,
    label: str,
) -> Any:
    """Evaluate ``fn`` over every policy and duration cell present.

    ``args`` holds the positional clock and duration, ``(t,)`` or ``(t, d)``.
    ``roles`` classifies keyword arguments: ``policy`` inputs carry a leading
    policy axis on nonscalar leaves, ``shared`` values arrive whole, ``exec``
    values are in execution form and ``time`` is the scalar clock.
    """
    kwargs = fn.select(kwargs, len(args))
    position_roles: tuple[Role, ...] = ("time", "exec")[: len(args)]
    entries: list[tuple[Any, Role]] = [
        (value, role) for value, role in zip(args, position_roles, strict=True)
    ]
    entries.extend((kwargs[name], roles[name]) for name in kwargs)
    trees = [value for value, _ in entries]
    leaves, structure = jax.tree.flatten(trees)
    leaf_roles: list[Role] = []
    for value, role in entries:
        leaf_roles.extend(role for _ in jax.tree.leaves(value))

    # Normalize every leaf: (array, has execution axes).
    normalized: list[tuple[Any, bool]] = []
    for leaf, role in zip(leaves, leaf_roles, strict=True):
        x = _as_array(leaf)
        if role == "policy" and x.ndim:
            normalized.append((jnp.expand_dims(x, 1), True))
        elif role == "exec" and x.ndim:
            if x.ndim < 2:
                raise ValueError(f"{label}: expected execution axes, got {x.shape}.")
            normalized.append((x, True))
        else:
            normalized.append((x, False))

    policy = max((x.shape[0] for x, e in normalized if e), default=1)
    duration = max((x.shape[1] for x, e in normalized if e), default=1)
    for x, e in normalized:
        if e and (x.shape[0] not in (1, policy) or x.shape[1] not in (1, duration)):
            raise ValueError(
                f"{label}: inconsistent policy or duration axes {x.shape[:2]} "
                f"for ({policy}, {duration})."
            )

    def cell(*cell_leaves: Any) -> Any:
        a = structure.unflatten(cell_leaves)
        positional = a[: len(args)]
        named = dict(zip(kwargs, a[len(args) :], strict=True))
        value = fn.fn(*positional, **named)
        return jnp.asarray(value) if mode != "field" else value

    avals = [_abstract(x, x.shape[2:] if e else x.shape) for x, e in normalized]
    key = (mode, len(args), tuple(kwargs), structure, tuple(avals))
    used, out_structure, out_shapes = _analyse(fn, cell, key, avals)
    if mode != "field":
        rank = len(out_shapes[0])
        expected = 1 if mode == "group" else 0
        if rank != expected:
            what = "a vector with one entry per transition" if expected else "a scalar"
            raise ValueError(
                f"{label} must return {what} for one policy and cell, "
                f"got shape {out_shapes[0]}."
            )
    map_policy = policy > 1 and any(
        e and x.shape[0] > 1 for i, (x, e) in enumerate(normalized) if i in used
    )
    map_duration = duration > 1 and any(
        e and x.shape[1] > 1 for i, (x, e) in enumerate(normalized) if i in used
    )

    operands = []
    policy_axes = []
    duration_axes = []
    for x, e in normalized:
        if not e:
            operands.append(x)
            policy_axes.append(None)
            duration_axes.append(None)
            continue
        keep_policy = map_policy and x.shape[0] > 1
        keep_duration = map_duration and x.shape[1] > 1
        operands.append(_take(_take(x, 1, keep_duration), 0, keep_policy))
        policy_axes.append(0 if keep_policy else None)
        duration_axes.append(0 if keep_duration else None)

    def evaluate(*xs: Any) -> Any:
        return tuple(jax.tree.leaves(cell(*xs)))

    if map_duration:
        evaluate = jax.vmap(evaluate, in_axes=tuple(duration_axes))
    if map_policy:
        evaluate = jax.vmap(evaluate, in_axes=tuple(policy_axes))
    flat = evaluate(*operands)

    def restore(y: Any) -> Any:
        y = jnp.asarray(y)
        if not map_policy:
            y = jnp.expand_dims(y, 0)
        if not map_duration:
            y = jnp.expand_dims(y, 1)
        return y

    values = [restore(y) for y in flat]
    if mode == "field":
        return out_structure.unflatten(values)
    (value,) = values
    if mode in ("grid", "group"):
        # Intrinsic axes lead, as for grouped intensities.
        return jnp.moveaxis(value, (0, 1), (-2, -1))
    if value.shape[1] != 1:
        raise ValueError(f"{label} must not depend on duration.")
    return jnp.moveaxis(value[:, 0], 0, -1)


def legacy_view(value: Any, needs_duration: bool) -> Any:
    """Present a field in execution form to an array-aware callable.

    Duration-dependent fields keep ``(policy or 1, duration or 1)`` leading
    axes. Other fields look like solve inputs: a leading policy axis when
    they vary by policy and no execution axes otherwise.
    """
    if needs_duration:
        return value

    def convert(x: Any) -> Any:
        x = jax.lax.squeeze(x, (1,))
        return jax.lax.squeeze(x, (0,)) if x.shape[0] == 1 else x

    return jax.tree.map(convert, value)


@jax.tree_util.register_pytree_node_class
class Shared:
    """Bind a solve input whole, the same for every policy.

    Use it for tables, fitted parameters and other arrays whose first axis
    is not the policy axis. Shared inputs are runtime operands: changing
    their values at a fixed shape reuses the compiled solve.
    """

    def __init__(self, value: Any):
        if isinstance(value, Shared):
            value = value.value
        self.value = value

    def tree_flatten(self) -> tuple[tuple[Any], None]:
        return (self.value,), None

    @classmethod
    def tree_unflatten(cls, _: None, children: tuple[Any]) -> Shared:
        return cls(children[0])

    def __repr__(self) -> str:
        return f"Shared({self.value!r})"


def split_shared(kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], frozenset[str]]:
    """Unwrap ``Shared`` bindings and return their names."""
    shared = frozenset(n for n, v in kwargs.items() if isinstance(v, Shared))
    values = {n: v.value if isinstance(v, Shared) else v for n, v in kwargs.items()}
    return values, shared


def shared_leaf_mask(kwargs: Mapping[str, Any], shared: frozenset[str]) -> list[bool]:
    """Flag the flattened leaves of ``kwargs`` that belong to shared inputs."""
    mask: list[bool] = []
    for name in sorted(kwargs):  # dict flattening order
        mask.extend([name in shared] * len(jax.tree.leaves(kwargs[name])))
    return mask

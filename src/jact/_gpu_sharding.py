"""Shard policy inputs while preserving feature axes and valid padding."""

from __future__ import annotations

from functools import lru_cache

import jax

from ._local import shared_leaf_mask
from ._planning import _broadcast_batch
from .initial_distribution import _CanonicalDistribution
from .solver import _shard_batch_array, _unshard_batch_tree


@lru_cache(maxsize=32)
def _mapped(devices, axes):
    # Only the placement and mapped axes are cached here. The solve plan is
    # a static argument and all numerical values remain runtime operands.
    return jax.pmap(
        _local,
        devices=devices,
        in_axes=(None, None, None, None, 0, 0, None, None, axes),
        static_broadcasted_argnums=(0, 1, 2, 3),
    )


def _local(plan, states, structure, devices, masses, durations, mid, left, values):
    from ._pallas import solve
    from ._planning import _SolveInputs

    n = masses[0].shape[0]
    initial = _CanonicalDistribution(states, masses, durations, n)
    inputs = _SolveInputs(initial, n, mid.dtype, mid, left, structure.unflatten(values))
    return solve(plan, inputs, devices=devices)


def partition(inputs, count, shared=frozenset()):
    """Replicate scalar fields and zero only the padded initial masses."""
    n = inputs.batch_size
    initial = inputs.initial

    def split(value, *, mass=False):
        return _shard_batch_array(value, count, edge=not mass)[0]

    masses = tuple(split(_broadcast_batch(x, n), mass=True) for x in initial.masses)
    durations = tuple(split(_broadcast_batch(x, n)) for x in initial.durations)
    leaves, structure = jax.tree.flatten(inputs.covariates)
    whole = shared_leaf_mask(inputs.covariates, shared)
    axes = tuple(
        0 if x.ndim and not w else None for x, w in zip(leaves, whole, strict=True)
    )
    values = tuple(
        split(x) if a == 0 else x for x, a in zip(leaves, axes, strict=True)
    )
    return masses, durations, values, axes, structure


def run(plan, inputs, devices):
    masses, durations, values, axes, structure = partition(
        inputs, len(devices), plan.fields.shared
    )
    result, layout = _mapped(devices, axes)(
        plan,
        inputs.initial.states,
        structure,
        devices,
        masses,
        durations,
        inputs.duration_mid,
        inputs.duration_left,
        values,
    )
    return _unshard_batch_tree(result, inputs.batch_size), layout

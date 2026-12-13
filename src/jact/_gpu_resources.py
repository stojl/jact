"""Static estimates for one persistent Triton program per policy."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod

import jax

from . import _gpu_callbacks as callbacks
from ._physical import Stage, gpu_stages, state_storage


@jax.tree_util.register_static
@dataclass(frozen=True)
class Layout:
    storage: tuple[str, ...]
    stages: tuple[Stage, ...]
    checkpoint_bytes: int
    carry_bytes_per_policy: int
    callback_bytes_per_cell: int
    scalar_operations: int
    register_words_per_thread: int
    spill_bytes_per_thread: int


def plan_resources(plan, inputs, empty, marginal, program, devices):
    storage = state_storage(plan, empty, marginal)
    moving = len(storage) - len(empty) - len(marginal)
    stages = gpu_stages(plan, bool(moving))
    n = inputs.batch_size
    size = inputs.dtype.itemsize
    probability = plan.probability_leaves()
    assert probability is not None
    payments = plan.cashflow_leaves()
    scalars = 2 * len(marginal) + len(plan.reduced.initial_states) + len(payments)

    def carry(width):
        return size * (scalars + width * moving)

    checkpoint = n * carry(stages[-2].width) if len(stages) > 1 else 0
    assert stages
    output_sizes = [
        prod(leaf.shape(plan.records, n)) for leaf in probability + payments
    ]
    # Triton flattens each buffer independently using signed int32 offsets.
    sizes = [v.size for v in jax.tree.leaves(inputs.covariates)]
    if (
        max(
            [
                plan.config.n_steps,
                n * stages[-1].width if moving else n,
                *sizes,
                *output_sizes,
            ]
        )
        >= 2**31
    ):
        raise callbacks.Unsupported(
            "Pallas buffer or step exceeds signed 32-bit indexing."
        )
    for device in devices or (jax.local_devices()[0],):
        limit = (device.memory_stats() or {}).get("bytes_limit")
        if limit and max(sum(output_sizes) * size, checkpoint) > limit:
            raise callbacks.Unsupported(
                f"Pallas result or checkpoint exceeds device budget ({limit} bytes)."
            )

    live, operations = callbacks.resources(program)
    # This interpreter expands arrays and products into individual scalar
    # expressions during tracing. Bound trace growth before allocating them.
    if operations > 4096:
        raise callbacks.Unsupported(
            f"Callback scalar expansion ({operations}) exceeds the 4096 operation "
            "tracing budget."
        )
    # A lane handles a slice of each resident cohort vector. Scalar carry
    # values are replicated. Estimate pressure before fusion or rematerialization.
    words = (
        max(
            ceil(
                (
                    scalars * size
                    + (moving * size + live) * ceil(s.width / (s.warps * 32))
                )
                / 4
            )
            for s in stages
        )
        if moving
        else ceil((scalars * size + live) / 4)
    )
    return Layout(
        storage,
        stages,
        checkpoint,
        carry(stages[-1].width),
        live,
        operations,
        words,
        4 * max(0, words - 255),
    )

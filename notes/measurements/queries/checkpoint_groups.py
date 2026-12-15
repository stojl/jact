"""Sweep the reverse-mode checkpoint interval for several occupancy schedules.

Uses the schedule comparison model at 8,192 policies. Group 1 checkpoints
every base block, which is the default. Each row records the compiled
temporary size and seven timed calls after compilation, skipping two.
"""

import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import environment
from occupancy_schedules import MODEL, OPTIONS

from jact._queries import Occupancy, prepare_queries
from jact.experimental import pointwise_solver

N = 8192
SWEEPS = {
    "coprime": ({"quarterly": 3, "eight": 8}, (1, 4, 10, 18, 24, 40, 72)),
    "nested": ({"annual": 12, "quinquennial": 60}, (1, 2, 5)),
}


def loss(snapshots, every, scale):
    result = pointwise_solver(MODEL, engine="jax")._execute(
        *prepare_queries(
            MODEL,
            **OPTIONS,
            occupancy={k: Occupancy(every=v) for k, v in snapshots.items()},
            checkpoint_every=every,
            scale=scale,
        )
    )
    leaves = jax.tree.leaves(result.probability)
    return sum(jnp.sum(x[..., 1]) * (i + 1) for i, x in enumerate(leaves)) / N


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    scale = jnp.linspace(0.5, 1.5, N, dtype=jnp.float32)
    for label, (snapshots, groups) in SWEEPS.items():
        reference = None
        base = np.gcd.reduce(list(snapshots.values()))
        for group in groups:
            for mode in ("forward", "gradient"):

                def fn(x, every=int(group * base)):
                    return loss(snapshots, every, x)

                compiled = jax.jit(fn if mode == "forward" else jax.grad(fn))
                compiled = compiled.lower(scale).compile()
                value = np.asarray(compiled(scale))
                if reference is None or mode == "forward":
                    error = 0.0
                    if mode == "gradient":
                        reference = value
                else:
                    error = float(np.max(np.abs(value - reference)))
                samples = []
                for _ in range(7):
                    start = time.perf_counter()
                    jax.block_until_ready(compiled(scale))
                    samples.append((time.perf_counter() - start) * 1000)
                row = dict(
                    scenario=label,
                    group=group,
                    mode=mode,
                    temporary_bytes=compiled.memory_analysis().temp_size_in_bytes,
                    samples_ms=samples[2:],
                    median_ms=float(np.median(samples[2:])),
                    max_abs_gradient_change=error,
                )
                print(json.dumps(row), flush=True)

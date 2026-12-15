"""Ordinary JAX gradient cost against the recording interval.

Uses the schedule comparison model at 8,192 policies. Each loss sums
disabled occupancy at the recorded snapshots, so values differ between
intervals while the solver work stays the same.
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

N = 8192

if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    scale = jnp.linspace(0.5, 1.5, N, dtype=jnp.float32)
    for every in (1, 2, 3, 6, 12, 30, 60):

        def loss(x, every=every):
            result = MODEL.solve(**OPTIONS, record_every=every, scale=x)
            return jnp.sum(result.probability[..., 1]) / N

        for mode in ("forward", "gradient"):
            fn = loss if mode == "forward" else jax.grad(loss)
            compiled = jax.jit(fn).lower(scale).compile()
            jax.block_until_ready(compiled(scale))
            samples = []
            for _ in range(7):
                start = time.perf_counter()
                jax.block_until_ready(compiled(scale))
                samples.append((time.perf_counter() - start) * 1000)
            row = dict(
                record_every=every,
                mode=mode,
                temporary_bytes=compiled.memory_analysis().temp_size_in_bytes,
                samples_ms=samples[2:],
                median_ms=float(np.median(samples[2:])),
            )
            print(json.dumps(row), flush=True)

"""Where the persistent kernel stops filling the device: time against batch.

The Pallas grid has one program per policy, and each stage kernel holds
about 255 registers per thread, so the RTX A4000 keeps at most eight
single-warp programs per multiprocessor (384 on 48). Below that the
device idles and splitting a policy's durations across programs could
help. Each case runs the ring of ``exposure_projection.model`` with
per-policy initial points, annual occupancy and one discounted terminal
total per component, on JAX and on forced Pallas with its default plan.

Run from the repository root with the pinned environment:
PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:. \
    python notes/measurements/kernel_limits/batch_limits.py > batch-limits.jsonl
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from exposure_projection import model, runner

BATCHES = (48, 96, 192, 384, 768, 1536, 3072, 8192)
# (states, components): cohorts in registers, and in memory (16 hazards).
MODELS = ((2, 1), (8, 16))


def case(states, components, n):
    base, flows = model(states, components)
    options = dict(per_policy=True, n=n)
    functions = {
        "jax": runner(base, flows, "jax", **options),
        "pallas": runner(base, flows, "pallas", **options),
    }
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
    return compare(functions, (age, prior), n, 10, atol=1e-4)


if __name__ == "__main__":
    info = environment()
    here = Path(__file__)
    info[here.name] = hashlib.sha256(here.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    for states, components in MODELS:
        for n in BATCHES:
            result = case(states, components, n)
            record = dict(states=states, components=components, batch=n)
            print(json.dumps(dict(record, forward=result)), flush=True)

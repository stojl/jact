"""Paired check of automatic preparation on the limited disability workload.

Compiles three float32 solves of 8,192 policies on JAX: the hand-wired
automatic preparation, the same with the shared tables also passed as a
solve input (as the public model does), and the public model prepared in
the solve. Reports scratch and interleaved warm medians.

    PYTHONPATH=src python notes/measurements/pointwise/prepared_paired.py
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from benchmark_disability import COMPRESSED, Tables, inputs, value  # noqa: E402
from compare_solvers import environment  # noqa: E402

import jact.experimental as ex  # noqa: E402

data = jax.block_until_ready(inputs(8192))
solve = ex.PointwiseSolver._solve


def with_tables(self, *args, **kwargs):
    kwargs.setdefault("tables", ex.Shared(Tables(*data[2])))
    return solve(self, *args, **kwargs)


executables = {}
for label, mode, extra in (
    ("hand-wired", "public-automatic", False),
    ("hand-wired with tables input", "public-automatic", True),
    ("prepared in the solve", "public-prepared", False),
):
    ex.PointwiseSolver._solve = with_tables if extra else solve
    fn = partial(value, mode, "jax", shared=True, limits=COMPRESSED)
    executables[label] = jax.jit(fn).lower(*data).compile()
ex.PointwiseSolver._solve = solve
samples = {label: [] for label in executables}
for _ in range(3):
    for exe in executables.values():
        jax.block_until_ready(exe(*data))
for _ in range(25):
    for label, exe in executables.items():
        start = time.perf_counter()
        jax.block_until_ready(exe(*data))
        samples[label].append((time.perf_counter() - start) * 1e3)
print(json.dumps(dict(environment=environment())))
for label, exe in executables.items():
    print(
        json.dumps(
            dict(
                variant=label,
                temp_bytes=exe.memory_analysis().temp_size_in_bytes,
                median_ms=float(np.median(samples[label])),
                min_ms=min(samples[label]),
                max_ms=max(samples[label]),
                samples_ms=samples[label],
            )
        )
    )

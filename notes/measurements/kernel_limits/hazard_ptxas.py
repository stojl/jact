"""Registers and spills of the stage kernels with and without chunked hazards.

Each configuration compiles in a fresh process with an XLA dump, as in
``ptxas_resources.py``, and ``ptxas -v`` reports every stage kernel. The
workload is the ring of ``hazard_chunks.py`` at 8,192 float32 policies.

Run from the repository root with the pinned environment:
PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:. \
    python notes/measurements/kernel_limits/hazard_ptxas.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ptxas_resources import PTXAS, ROOT, resources

# (states, components)
CONFIGS = [(4, 1), (8, 1), (8, 16), (16, 1), (16, 16)]

CHILD = """
import sys
import jax, jax.numpy as jnp
from exposure_projection import model
from hazard_chunks import runner
states, components, chunked = map(int, sys.argv[1:4])
base, flows = model(states, components)
n = 8192
run = runner(base, flows, "pallas", n=n, chunk_hazards=bool(chunked))
age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
jax.block_until_ready(jax.jit(run)(age, prior))
"""


if __name__ == "__main__":
    version = subprocess.run([str(PTXAS), "--version"], capture_output=True, text=True)
    print(json.dumps(dict(ptxas=version.stdout.strip().splitlines()[-1])), flush=True)
    for states, components in CONFIGS:
        for chunked in (0, 1):
            with tempfile.TemporaryDirectory(dir="/dev/shm") as dump:
                env = dict(os.environ, XLA_FLAGS=f"--xla_dump_to={dump}")
                child = subprocess.run(
                    [sys.executable, "-c", CHILD, str(states), str(components)]
                    + [str(chunked)],
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=ROOT,
                )
                record: dict[str, object] = dict(
                    states=states, components=components, chunked=bool(chunked)
                )
                if child.returncode:
                    record["failure"] = child.stderr.strip().splitlines()[-1][:300]
                else:
                    kernels = resources(Path(dump), "*jit_hooked*.ptx")
                    record.update(
                        kernels=kernels,
                        max_registers=max(k["registers"] for k in kernels),
                        max_spill_stores=max(k["spill_stores"] for k in kernels),
                        max_spill_loads=max(k["spill_loads"] for k in kernels),
                    )
                print(json.dumps(record), flush=True)

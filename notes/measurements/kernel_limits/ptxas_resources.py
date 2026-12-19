"""Actual register allocation and spills of the Pallas stage kernels.

Nsight Compute from CUDA 11.7 cannot attach to the CUDA 12 runtime here, so
this reads the compiled kernels instead. Each configuration compiles in a
fresh process with an XLA dump, and ``ptxas -v`` from the pinned CUDA 12
toolchain reports, for every stage kernel, the registers per thread and
the spill bytes stored and loaded. The JSON lines pair these with the
kernel's static estimate from ``explain``.

Run from the repository root with the pinned environment:
PYTHONPATH=src:benchmarks:. python notes/measurements/kernel_limits/ptxas_resources.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PTXAS = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas"

# (axis, value, warps): axis and value as in benchmark_kernel_limits.
CONFIGS = [
    ("states", 2, 1),
    ("states", 4, 1),
    ("states", 8, 1),
    ("states", 8, 2),
    ("states", 8, 4),
    ("states", 16, 1),
    ("states", 16, 2),
    ("states", 16, 4),
    ("components", 32, 1),
    ("components", 32, 2),
    ("components", 32, 4),
    ("width", 4, 1),
    ("width", 32, 1),
    ("width", 64, 1),
]

CHILD = """
import json, sys
import jax, jax.numpy as jnp
from benchmark_kernel_limits import network, query, ring
from jact import _physical
axis, value, warps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_physical.WARPS = warps
if axis == "states":
    model, flows, initial, shared = ring(value)
elif axis == "components":
    model, flows, initial, shared = ring(2, value)
else:
    model, flows, initial, shared = network(value)
run, solver = query(model, flows, initial, shared, 360, "pallas")
age = jnp.linspace(30.0, 60.0, 8192, dtype=jnp.float32)
jax.block_until_ready(run(age))
decision = solver.explain(
    initial=initial, horizon=30, steps_per_unit=12, record_every=12, age=age,
    **({} if flows is None else {"cashflows": flows}), **shared,
)
print(json.dumps(dict(
    estimated_registers=decision.register_words_per_thread,
    estimated_spill_bytes=decision.spill_bytes_per_thread,
    stage_widths=decision.stage_widths,
)))
"""


def resources(dump: Path, pattern: str = "*jit__compiled*.ptx") -> list[dict]:
    kernels = []
    for ptx in sorted(dump.glob(pattern)):
        out = subprocess.run(
            [str(PTXAS), "-v", "--gpu-name", "sm_86", str(ptx), "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        ).stderr
        for block in out.split("Compiling entry function")[1:]:
            name = re.search(r"'([^']+)'", block).group(1)
            if not name.startswith("kernel"):
                continue
            spill = re.search(
                r"(\d+) bytes spill stores, (\d+) bytes spill loads", block
            )
            regs = re.search(r"Used (\d+) registers", block)
            kernels.append(
                dict(
                    kernel=name,
                    registers=int(regs.group(1)),
                    spill_stores=int(spill.group(1)),
                    spill_loads=int(spill.group(2)),
                )
            )
    return kernels


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                ptxas=subprocess.run(
                    [str(PTXAS), "--version"], capture_output=True, text=True
                )
                .stdout.strip()
                .splitlines()[-1]
            )
        ),
        flush=True,
    )
    for axis, value, warps in CONFIGS:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as dump:
            env = dict(os.environ, XLA_FLAGS=f"--xla_dump_to={dump}")
            child = subprocess.run(
                [sys.executable, "-c", CHILD, axis, str(value), str(warps)],
                capture_output=True,
                text=True,
                env=env,
                cwd=ROOT,
            )
            record = dict(axis=axis, value=value, warps=warps)
            if child.returncode:
                record["failure"] = child.stderr.strip().splitlines()[-1][:300]
            else:
                record.update(json.loads(child.stdout.strip().splitlines()[-1]))
                kernels = resources(Path(dump))
                record.update(
                    kernels=kernels,
                    max_registers=max(k["registers"] for k in kernels),
                    max_spill_stores=max(k["spill_stores"] for k in kernels),
                    max_spill_loads=max(k["spill_loads"] for k in kernels),
                )
            print(json.dumps(record), flush=True)

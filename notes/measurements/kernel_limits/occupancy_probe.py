"""Registers and resident warps of chunked one-kernel solves.

Each configuration runs in a fresh process. The first compiles the ring of
``hazard_chunks.py`` with its default plan (cohorts in memory, one kernel)
and an XLA dump. ``ptxas -v`` then reads the kernel. Variants edit that
PTX and run it again through ``--xla_gpu_ptx_file``:

* ``cap R`` adds ``.maxnreg R`` to the kernel entry, which forces more
  resident warps at the price of spills or recomputation;
* ``pad B`` declares and touches B bytes of shared memory, which limits
  the resident warps and lets ptxas use more registers.

Outputs must be bitwise identical to the default plan, and the default is
timed again last. Occupancy uses the sm_86 limits of ``warp_ptxas.py``.

Run from the repository root with the pinned environment:
PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:. \
    python notes/measurements/kernel_limits/occupancy_probe.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from ptxas_resources import PTXAS, ROOT
from warp_ptxas import kernels, occupancy

# (states, components, variants)
CONFIGS = [
    (8, 1, ()),
    (8, 16, ("pad 12800", "pad 8800")),
    (8, 32, ("cap 128",)),
    (8, 64, ("cap 168", "cap 128")),
    (8, 96, ()),
    (16, 16, ("cap 168", "cap 128")),
    (16, 64, ()),
    (16, 128, ("cap 168",)),
]

CHILD = """
import json, sys, time
import jax, jax.numpy as jnp, numpy as np
from exposure_projection import model
from hazard_chunks import runner
states, components = map(int, sys.argv[1:3])
base, flows = model(states, components)
n = 8192
fn = runner(base, flows, "pallas", n=n)
age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
def target(age, prior):
    return fn(age, prior)
run = jax.jit(target).lower(age, prior).compile()
out = jax.device_get(run(age, prior))
np.save(sys.argv[3], np.concatenate([np.ravel(x) for x in jax.tree.leaves(out)]))
samples = []
for _ in range(12):
    start = time.perf_counter()
    jax.block_until_ready(run(age, prior))
    samples.append(1000 * (time.perf_counter() - start))
print(json.dumps(samples[2:]))
"""


def edit(ptx: str, variant: str) -> str:
    kind, value = variant.split()
    entry = ptx.index(".visible .entry kernel")
    if kind == "cap":
        at = ptx.index(".reqntid", entry)
        at = ptx.index("\n", at) + 1
        return ptx[:at] + f".maxnreg {value}\n" + ptx[at:]
    at = ptx.index("\n{\n", entry) + 3
    pad = (
        f".shared .align 16 .b8 occupancy_pad[{value}];\n.reg .b32 %occpad;\n"
        "mov.u32 %occpad, 0;\nst.shared.u32 [occupancy_pad], %occpad;\n"
    )
    return ptx[:at] + pad + ptx[at:]


def run(states, components, folder: Path, name: str, flags: str) -> dict:
    env = dict(os.environ, XLA_FLAGS=flags)
    output = folder / f"{name}.npy"
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(states), str(components), str(output)],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=True,
    )
    samples = json.loads(child.stdout.strip().splitlines()[-1])
    return dict(samples_ms=samples, median_ms=sorted(samples)[len(samples) // 2])


def resources(path: Path) -> dict:
    (kernel,) = [k for k in kernels(path) if k["kernel"].startswith("kernel")]
    return dict(kernel, **occupancy(kernel["registers"], kernel["smem"], 1))


if __name__ == "__main__":
    import numpy as np

    version = subprocess.run([str(PTXAS), "--version"], capture_output=True, text=True)
    print(json.dumps(dict(ptxas=version.stdout.strip().splitlines()[-1])), flush=True)
    for states, components, variants in CONFIGS:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
            folder = Path(root)
            dump = folder / "dump"
            record = dict(states=states, components=components)
            record["default"] = run(
                states, components, folder, "default", f"--xla_dump_to={dump}"
            )
            (ptx,) = dump.glob("*jit_target*.ptx")
            record["default"].update(resources(dump))
            expected = np.load(folder / "default.npy")
            for variant in variants:
                edited = folder / re.sub(r"\W", "", variant)
                edited.mkdir()
                (edited / ptx.name).write_text(edit(ptx.read_text(), variant))
                result = run(
                    states,
                    components,
                    folder,
                    edited.name,
                    f"--xla_gpu_ptx_file={edited / ptx.name}",
                )
                result.update(resources(edited))
                actual = np.load(folder / f"{edited.name}.npy")
                result["identical"] = bool(np.array_equal(expected, actual))
                record[variant] = result
            if variants:
                record["default again"] = run(states, components, folder, "again", "")
            print(json.dumps(record), flush=True)

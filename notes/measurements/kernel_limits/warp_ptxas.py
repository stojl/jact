"""Registers, spills and occupancy of projected sweeps under two warp schedules.

Each configuration compiles in a fresh process with an XLA dump, as in
``ptxas_resources.py``, and ``ptxas -v`` reports every stage kernel. The
workloads are those of ``warp_rule.py`` at 8,192 float32 policies with the
cohorts in memory. Theoretical occupancy uses the sm_86 limits: 65,536
registers allocated per warp in units of 256, 48 warps, 16 blocks and
100 KB of shared memory per multiprocessor.

Run from the repository root with the pinned environment:
PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:. \
    python notes/measurements/kernel_limits/warp_ptxas.py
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

# (states, components, lumps, projected, schedule)
CONFIGS = [
    (8, 64, False, True, "1111"),
    (8, 64, False, True, "1112"),
    (16, 128, False, True, "1111"),
    (16, 128, False, True, "1112"),
    (8, 128, True, True, "1111"),
    (8, 128, True, True, "1124"),
    (8, 64, False, False, "1111"),
    (8, 64, False, False, "1112"),
]
WIDTHS = (64, 128, 256, 512)

CHILD = """
import sys
import jax, jax.numpy as jnp
from exposure_projection import model, runner, scheduled
from projection_cost import lump_model
states, components, lumps, projected = map(int, sys.argv[1:5])
schedule = sys.argv[5]
base, flows = (lump_model if lumps else model)(states, components)
n = 8192
fn = scheduled(
    runner(base, flows, "pallas", per_policy=True, n=n, reassociate=bool(projected)),
    schedule,
)
def target(age, prior):
    return fn(age, prior)
age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
prior = jnp.linspace(0.0, 3.0, n, dtype=jnp.float32)
jax.block_until_ready(jax.jit(target)(age, prior))
"""


def kernels(dump: Path) -> list[dict]:
    found = []
    for ptx in sorted(dump.glob("*jit_target*.ptx")):
        threads = dict(
            re.findall(
                r"\.entry (kernel\w*)\([^{]*?\.reqntid (\d+)", ptx.read_text(), re.S
            )
        )
        out = subprocess.run(
            [str(PTXAS), "-v", "--gpu-name", "sm_86", str(ptx), "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        ).stderr
        for block in out.split("Compiling entry function")[1:]:
            match = re.search(r"'([^']+)'", block)
            if match is None or not match.group(1).startswith("kernel"):
                continue
            spill = re.search(
                r"(\d+) bytes spill stores, (\d+) bytes spill loads", block
            )
            used = re.search(
                r"Used (\d+) registers(?:, used \d+ barriers)?(?:, (\d+) bytes smem)?",
                block,
            )
            assert spill is not None and used is not None, block
            found.append(
                dict(
                    kernel=match.group(1),
                    threads=int(threads[match.group(1)]),
                    registers=int(used.group(1)),
                    smem=int(used.group(2) or 0),
                    spill_stores=int(spill.group(1)),
                    spill_loads=int(spill.group(2)),
                )
            )
    # ptxas reports entries in reverse; kernel numbers follow the stages.
    return sorted(found, key=lambda k: int(k["kernel"].rsplit("_", 1)[-1]))


def occupancy(registers: int, smem: int, warps: int) -> dict:
    per_warp = -(-registers * 32 // 256) * 256
    blocks = min(16, 48 // warps, 65536 // (per_warp * warps))
    if smem:
        blocks = min(blocks, 100 * 1024 // smem)
    return dict(blocks_per_sm=blocks, warps_per_sm=blocks * warps)


if __name__ == "__main__":
    version = subprocess.run([str(PTXAS), "--version"], capture_output=True, text=True)
    print(json.dumps(dict(ptxas=version.stdout.strip().splitlines()[-1])), flush=True)
    for states, components, lumps, projected, schedule in CONFIGS:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as dump:
            env = dict(os.environ, XLA_FLAGS=f"--xla_dump_to={dump}")
            args = [str(int(v)) for v in (states, components, lumps, projected)]
            child = subprocess.run(
                [sys.executable, "-c", CHILD, *args, schedule],
                capture_output=True,
                text=True,
                env=env,
                cwd=ROOT,
            )
            record: dict[str, object] = dict(
                states=states,
                components=components,
                lumps=lumps,
                projected=projected,
                schedule=schedule,
            )
            if child.returncode:
                record["failure"] = child.stderr.strip().splitlines()[-1][:300]
            else:
                found = kernels(Path(dump))
                # Stage kernels compile in order of their widths.
                for kernel, width, warps in zip(
                    found, WIDTHS, map(int, schedule), strict=True
                ):
                    assert kernel["threads"] == 32 * warps, (kernel, schedule)
                    kernel.update(
                        width=width,
                        warps=warps,
                        **occupancy(kernel["registers"], kernel["smem"], warps),
                    )
                record["kernels"] = found
            print(json.dumps(record), flush=True)

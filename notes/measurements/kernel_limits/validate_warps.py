"""Validate the 400-byte spill rule on shapes outside the calibration set."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from ptxas_resources import PTXAS, ROOT, resources

CASES = (("states", 6), ("components", 20), ("width", 40))
WARPS = (1, 2, 4)


def measure(axis, value, warps):
    from benchmark_kernel_limits import point

    from jact import _physical

    _physical.WARPS = warps
    row = point(axis, value, 8192, 10, "float32")
    if "failure" in row:
        raise RuntimeError(row["failure"])
    row["warps"] = warps
    print(json.dumps(row))


def sweep(cases=CASES):
    from compare_solvers import environment

    info = environment()
    info["ptxas"] = subprocess.check_output(
        [PTXAS, "--version"], text=True
    ).splitlines()[-1]
    for path in (Path(__file__), Path(__file__).with_name("ptxas_resources.py")):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    for axis, value in cases:
        for warps in WARPS:
            with tempfile.TemporaryDirectory(dir="/dev/shm") as dump:
                output = subprocess.check_output(
                    [sys.executable, __file__, axis, str(value), str(warps)],
                    env=dict(
                        os.environ,
                        XLA_FLAGS=f"--xla_dump_to={dump}",
                        JAX_ENABLE_COMPILATION_CACHE="0",
                    ),
                    cwd=ROOT,
                    text=True,
                )
                row = json.loads(output)
                start = perf_counter()
                kernels = resources(Path(dump), "*jit_run*.ptx")
                row["inspection_ms"] = (perf_counter() - start) * 1000
                if len(kernels) != row["forward"]["variants"]["pallas"]["triton_calls"]:
                    raise RuntimeError(f"Unexpected stage kernels: {kernels}")
                row["kernels"] = kernels
                row["max_spill_stores"] = max(k["spill_stores"] for k in kernels)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sweep()
    elif sys.argv[1:] == ["--reuse"]:
        sweep((("components", 72), *CASES))
    else:
        measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

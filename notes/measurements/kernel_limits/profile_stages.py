"""Profile one held-out M2 configuration per process, separately from timings."""

import argparse
import ctypes
import gzip
import hashlib
import json
import re
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from benchmark_kernel_limits import network, query, ring
from compare_solvers import environment
from validate_warps import CASES, WARPS

from jact import _physical


def stages(directory, repeats, widths):
    (trace,) = Path(directory).rglob("*.trace.json.gz")
    with gzip.open(trace) as stream:
        events = json.load(stream)["traceEvents"]
    (gpu,) = (
        e["pid"]
        for e in events
        if e.get("name") == "process_name" and e["args"]["name"] == "/device:GPU:0"
    )
    launches = sorted(
        (
            e
            for e in events
            if e.get("pid") == gpu
            and e["ph"] == "X"
            and re.fullmatch(r"kernel__\d+", e["name"])
        ),
        key=lambda e: e["ts"],
    )
    if len(launches) != repeats * len(widths):
        raise RuntimeError(f"Unexpected stage launch count: {len(launches)}")
    rows = []
    for index, width in enumerate(widths):
        samples = launches[index :: len(widths)]
        (name,) = {e["name"] for e in samples}
        (occupancy,) = {float(e["args"]["theoretical_occupancy_pct"]) for e in samples}
        rows.append(
            dict(
                width=width,
                kernel=name,
                theoretical_occupancy_pct=occupancy,
                samples_ms=[e["dur"] / 1000 for e in samples],
            )
        )
    return rows


def counters(run):
    # Bound Nsight Compute's --profile-from-start off to one warm solve.
    cuda = ctypes.CDLL("libcudart.so.12")
    if cuda.cudaProfilerStart():
        raise RuntimeError("cudaProfilerStart failed")
    try:
        run()
    finally:
        if cuda.cudaProfilerStop():
            raise RuntimeError("cudaProfilerStop failed")


def profile(axis, warps, ncu):
    value = dict(CASES)[axis]
    _physical.WARPS = warps
    if axis == "width":
        inputs = network(value)
    elif axis == "states":
        inputs = ring(value)
    else:
        inputs = ring(2, value)
    age = jnp.linspace(30.0, 60.0, 8192, dtype=jnp.float32)
    reference, _ = query(*inputs, 360, "jax")
    expected = jax.jit(reference)(age)
    forward, solver = query(*inputs, 360, "pallas")
    executable = jax.jit(forward).lower(age).compile()

    def run():
        return jax.block_until_ready(executable(age))

    actual = run()
    errors = []
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-5, equal_nan=False)
        errors.append(float(jnp.max(jnp.abs(x - y))))
    _, flows, initial, shared = inputs
    widths = solver.explain(
        initial=initial,
        horizon=30,
        steps_per_unit=12,
        record_every=12,
        age=age,
        cashflows=flows,
        **shared,
    ).stage_widths
    row = dict(
        axis=axis,
        value=value,
        warps=warps,
        batch=8192,
        steps=360,
        max_abs_errors=errors,
        stage_widths=widths,
    )
    run()
    run()
    if ncu:
        counters(run)
    else:
        repeats = 5
        with tempfile.TemporaryDirectory() as directory:
            with jax.profiler.trace(directory):
                for _ in range(repeats):
                    run()
            row["stages"] = stages(directory, repeats, widths)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=dict(CASES))
    parser.add_argument("warps", type=int, choices=WARPS)
    parser.add_argument("--ncu", action="store_true")
    args = parser.parse_args()
    info = environment()
    for name in (__file__, "validate_warps.py"):
        path = Path(__file__).with_name(Path(name).name)
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    print(json.dumps(profile(args.axis, args.warps, args.ncu)))

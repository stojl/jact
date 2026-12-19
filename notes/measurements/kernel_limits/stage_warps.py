"""Measure fixed warp schedules for the four stages of the 360-step M2 cases."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from benchmark_kernel_limits import network, query, ring
from compare_solvers import compare, environment

from jact import _physical

WIDTHS = (64, 128, 256, 512)


def scheduled(model_args, schedule):
    # The private override runs only while tracing. Each candidate gets a
    # fresh solver and the timed executable has no Python override.
    run, _ = query(*model_args, 360, "pallas")
    warps = dict(zip(WIDTHS, map(int, schedule), strict=True))

    def solve(age):
        with patch.object(_physical, "_warps", side_effect=warps.__getitem__) as select:
            result = run(age)
        if {call.args[0] for call in select.call_args_list} != set(WIDTHS):
            raise RuntimeError("Unexpected stage widths or cached trace")
        return result

    return solve


def measure(case, model_args, schedules):
    n = 8192
    age = jnp.linspace(30.0, 60.0, n, dtype=jnp.float32)
    reference, _ = query(*model_args, 360, "jax")
    functions = {"jax": reference}
    for schedule in schedules:
        functions[schedule] = scheduled(model_args, schedule)
    result = compare(functions, (age,), n, 10, atol=1e-4)
    for schedule in schedules:
        if result["variants"][schedule]["triton_calls"] != len(WIDTHS):
            raise RuntimeError(f"Missing Triton stages for {schedule}")
    print(json.dumps(dict(case=case, widths=WIDTHS, forward=result)), flush=True)


if __name__ == "__main__":
    info = environment()
    info["stage_warps.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    measure("components20", ring(2, 20), ("1111", "2222", "1112"))
    measure("states8-components16", ring(8, 16), ("1111", "2222", "1124", "1122"))
    measure("width40", network(40), ("1111", "2222", "1122"))
    measure("states6", ring(6), ("1111", "1112"))
    measure("baseline", ring(2), ("1111", "1112"))

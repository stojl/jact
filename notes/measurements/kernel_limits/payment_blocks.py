"""Recompute the M2 ring in smaller groups of independent payment outputs."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from benchmark_kernel_limits import query, ring
from compare_solvers import compare, environment

from jact import _physical
from jact.experimental import pointwise, pointwise_solver
from jact.queries import Occupancy, Payments


def blocked(model, flows, initial, size):
    solver = pointwise_solver(model, engine="pallas")
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))

    def solve(age):
        pv = {}
        for start in range(0, len(flows.names), size):
            payment = Payments(
                components=flows.names[start : start + size],
                group_by="component",
                terminal=True,
                weight=discount,
            )
            result = solver.query(
                initial=initial,
                horizon=30,
                steps_per_unit=12,
                record_every=12,
                cashflows=flows,
                occupancy=Occupancy() if start == 0 else None,
                payments={"pv": payment},
                age=age,
            )
            if start == 0:
                occupancy = result.occupancy
            pv.update(result.payments["pv"])
        return {"occupancy": occupancy, "pv": pv}

    return solve


if __name__ == "__main__":
    info = environment()
    info["payment_blocks.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    model, flows, initial, shared = ring(2, 72)
    reference, _ = query(model, flows, initial, shared, 360, "jax")
    groups = blocked(model, flows, initial, 18)

    def mixed(age):
        with patch.object(_physical, "_warps", lambda w: 2 if w == 512 else 1):
            return groups(age)

    functions = {
        "jax": reference,
        "6x12-default": blocked(model, flows, initial, 12),
        "4x18-1112": mixed,
    }
    age = jnp.linspace(30.0, 60.0, 8192, dtype=jnp.float32)
    result = compare(functions, (age,), len(age), 10, atol=1e-4)
    assert result["variants"]["6x12-default"]["triton_calls"] == 24
    assert result["variants"]["4x18-1112"]["triton_calls"] == 16
    print(json.dumps(result))

"""Held-out M2 validation. Freeze the rule before collecting any times."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from benchmark_gpu import workload
from benchmark_kernel_limits import network, query, ring
from compare_solvers import compare, environment

from jact import _pallas
from jact._gpu_resources import plan_resources
from jact.experimental import pointwise_solver


def choose(width, default, moving, payments, operations, itemsize):
    # Four cells per lane for joint pressure, eight for many payments.
    # Start earlier but stop at two warps for heavy scalar callbacks.
    if moving >= 6 and payments >= 16:
        cells, cap = 4, 8
    elif payments >= 16:
        cells, cap = 8, 8
    elif operations >= 400:
        cells, cap = 4, 2
    else:
        return default
    return max(default, min(cap, width * itemsize // (4 * 32 * cells)))


def scheduled(fn, metadata):
    def schedule(plan, inputs, *args):
        layout = plan_resources(plan, inputs, *args)
        features = dict(
            moving=sum(s.startswith("grid") for s in layout.storage),
            payments=len(plan.cashflow_leaves()),
            operations=layout.scalar_operations,
            itemsize=inputs.dtype.itemsize,
        )
        stages = layout.stages
        selected = [choose(s.width, s.warps, **features) for s in stages]
        metadata.update(
            **features,
            stages=[s._asdict() for s in stages],
            selected=selected,
        )
        return replace(
            layout,
            stages=tuple(
                s._replace(warps=w) for s, w in zip(stages, selected, strict=True)
            ),
        )

    def run(age):
        with patch.object(_pallas, "plan_resources", schedule):
            return fn(age)

    return run


def case(name, n, steps=360):
    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    if name in ("disability", "asymmetric"):
        model, options, _ = workload(name, "combined")
        options["horizon"] = steps // 12
        age = jnp.linspace(35, 75, n, dtype=dtype)

        def build(engine):
            solver = pointwise_solver(model, engine=engine)
            return lambda age: solver.solve(age=age, **options)
    else:
        model_args = {
            "joint": lambda: ring(6, 16),
            "small": lambda: ring(2),
            "six": lambda: ring(6),
            "wide": lambda: network(36),
            "many": lambda: ring(3, 24),
        }[name]()
        age = jnp.linspace(30, 60, n, dtype=dtype)

        def build(engine):
            return query(*model_args, steps, engine)[0]

    metadata = {}
    functions = dict(
        jax=build("jax"),
        pallas=build("pallas"),
        selected=scheduled(build("pallas"), metadata),
    )
    return functions, (age,), metadata


def measure(name, n, steps=360):
    functions, args, metadata = case(name, n, steps)
    result = compare(functions, args, n, 10, atol=1e-4)
    for variant in ("pallas", "selected"):
        assert result["variants"][variant]["triton_calls"] == len(metadata["stages"])
    print(
        json.dumps(dict(case=name, steps=steps, **metadata, forward=result)), flush=True
    )


if __name__ == "__main__":
    info = environment()
    info["stage_validation.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    if not jax.config.x64_enabled:
        measure("joint", 8192)
        measure("many", 8192)
        measure("wide", 1025)
        measure("joint", 1025, 720)
        for name in ("six", "small", "disability", "asymmetric"):
            measure(name, 8192)
    for name in ("joint", "small", "disability", "asymmetric"):
        measure(name, 1025)

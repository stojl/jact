"""Stage warp schedules after chunked hazards and exposure projection.

Each case runs the ring of ``exposure_projection.model`` with per-policy
initial points, annual occupancy and one discounted terminal total per
component on forced Pallas. From 16 grid hazards or 16 grid payment tasks
the default plan keeps the cohorts in memory and sweeps them in chunks of
``32 × warps`` lanes, so the warp count now sets the chunk width as well as
the threads per program.

Variants:

- ``jax``: the reference.
- ``pallas``: the default schedule (1111 over stages of 64-512 lanes).
- ``pallas-rule``: the stage rule from ``stage_validation.choose``, which
  reads moving states, payment leaves, scalar operations and element size.
- ``pallas-<digits>``: fixed warps per stage width 64, 128, 256 and 512.

Held-out cases may use transition lumps (``projection_cost.lump_model``),
one initial state instead of per-policy points, or 720 steps.

With ``projected`` every Pallas variant also passes ``reassociate=True``.
The rule then still counts every payment leaf, including those projection
moves out of the sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import exposure_projection
import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from exposure_projection import model, runner, scheduled
from projection_cost import lump_model
from stage_validation import choose

from jact import _pallas
from jact._gpu_resources import plan_resources

SCHEDULES = {
    "chunked": ("1122", "1124", "2222", "2444", "2448"),
    "projected": ("1112", "1122", "1222", "2222"),
    "float64": ("1122", "1248", "2222"),
    "heldout": ("1112",),
    "rows": (),
}

CASES = {
    # (policies, states, components, projected)
    "chunked": [
        (8192, 6, 16, False),
        (8192, 8, 16, False),
        (8192, 16, 16, False),
        (8192, 3, 24, False),
        (8192, 8, 64, True),
    ],
    # Which stages gain from more warps once projection removes the rates.
    "projected": [
        (8192, 8, 64, True),
        (8192, 8, 96, True),
        (8192, 8, 64, False),
    ],
    # The case where the stage rule regressed in float64 (1248), now chunked.
    "float64": [
        (1025, 6, 16, False),
        (1025, 8, 16, False),
    ],
    # Held out from the rule: lumps, a single initial state and 720 steps,
    # where the stage rule had cut 345 to 68 ms before chunking (11248).
    "heldout": [
        (8192, 8, 128, True, dict(lumps=True)),
        (8192, 8, 64, True, dict(per_policy=False)),
        (1025, 6, 16, False, dict(steps=720, schedules=())),
    ],
    # Warps against exposure rows per state: two for lumps (next state and
    # death), one for rates; the rule variant already gives 1124.
    "rows": [
        (
            8192,
            8,
            128,
            True,
            dict(lumps=True, schedules=("1112", "1122", "1224", "1248")),
        ),
        (8192, 16, 128, True, dict(schedules=("1112",))),
    ],
}


def ruled(fn, metadata):
    """Apply the stage rule of ``stage_validation`` to every stage."""

    def schedule(plan, inputs, *args):
        layout = plan_resources(plan, inputs, *args)
        features = dict(
            moving=sum(s.startswith("grid") for s in layout.storage),
            payments=len(plan.cashflow_leaves()),
            operations=layout.scalar_operations,
            itemsize=inputs.dtype.itemsize,
        )
        selected = [choose(s.width, s.warps, **features) for s in layout.stages]
        metadata.update(
            **features,
            stages=[s._asdict() for s in layout.stages],
            selected=selected,
        )
        stages = tuple(
            s._replace(warps=w) for s, w in zip(layout.stages, selected, strict=True)
        )
        return replace(layout, stages=stages)

    def run(*args):
        with patch.object(_pallas, "plan_resources", schedule):
            return fn(*args)

    return run


def case(n, states, components, projected, schedules, *, lumps=False, per_policy=True):
    base, flows = (lump_model if lumps else model)(states, components)
    found = []
    options = dict(per_policy=per_policy, n=n)
    pallas = runner(
        base, flows, "pallas", reassociate=projected, found=found, **options
    )
    metadata = {}
    functions = {
        "jax": runner(base, flows, "jax", **options),
        "pallas": pallas,
        "pallas-rule": ruled(pallas, metadata),
    }
    for schedule in schedules:
        functions[f"pallas-{schedule}"] = scheduled(pallas, schedule)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    age = jnp.linspace(30.0, 60.0, n, dtype=dtype)
    prior = jnp.linspace(0.0, 3.0, n, dtype=dtype)
    updated = (age + 1.5, prior[::-1])
    result = compare(functions, (age, prior), n, 10, atol=1e-4, updated_args=updated)
    if found:
        chosen = found[-1]
        result["projection"] = dict(
            tasks=len(chosen.tasks),
            rows=len(chosen.rows),
            rejected=sorted(set(chosen.rejected.values())),
        )
    return result, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=sorted(CASES), required=True)
    parser.add_argument("--only", type=int, nargs="*", help="Case indices to run.")
    options = parser.parse_args()
    info = environment()
    here = Path(__file__)
    for name in (here.name, "exposure_projection.py", "stage_validation.py"):
        info[name] = hashlib.sha256(here.with_name(name).read_bytes()).hexdigest()
    info["pallas_source"] = hashlib.sha256(
        Path(_pallas.__file__).read_bytes()
    ).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    precision = "float64" if jax.config.jax_enable_x64 else "float32"
    for index, (n, states, components, projected, *rest) in enumerate(
        CASES[options.group]
    ):
        if options.only is not None and index not in options.only:
            continue
        extra = dict(rest[0]) if rest else {}
        steps = extra.pop("steps", exposure_projection.STEPS)
        schedules = extra.pop("schedules", SCHEDULES[options.group])
        with patch.object(exposure_projection, "STEPS", steps):
            result, metadata = case(
                n, states, components, projected, schedules, **extra
            )
        record = dict(
            group=options.group,
            index=index,
            precision=precision,
            batch=n,
            states=states,
            components=components,
            projected=projected,
            steps=steps,
            **extra,
            rule=metadata,
            forward=result,
        )
        print(json.dumps(record), flush=True)

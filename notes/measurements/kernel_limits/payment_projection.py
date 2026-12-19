"""Experimental exposure projection for ring(2, 72) only, with reassociation."""

import hashlib
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
from benchmark_kernel_limits import query, ring
from compare_solvers import compare, environment
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pt
from payment_blocks import blocked
from stage_warps import WIDTHS

from jact import _physical
from jact._planning import _build_duration_grids
from jact.solver import (
    _add_inflow,
    _split_midpoint_inflow,
    _survive_density,
    _transfer_factor,
)

STEPS, WIDTH, DT = 360, 512, 1 / 12


def exposure_kernel(ages, grid, clocks, density, points, entries, occupancy, *, prior):
    """One program per policy. The exposure rows are indexed by duration."""
    p = pl.program_id(0)
    slot = jnp.arange(WIDTH, dtype=jnp.int32)
    zero = jnp.zeros((), ages.dtype)
    zeros = jnp.zeros(WIDTH, ages.dtype)
    for s in range(2):
        density[p, s, slot] = zeros
    for s in range(3):
        occupancy[0, p, s] = 1.0 if s == 0 else 0.0

    def step(i, carry):
        cohorts, log_mass, dead, entry = carry
        tm = clocks[i]
        discount = DT * jnp.exp(-0.03 * tm)
        death = 0.004 * jnp.exp(0.06 * (ages[p] + tm - 50))
        # Permutation of a private row. Future cohorts have zero mass.
        age = (i - slot) & (WIDTH - 1)
        d = grid[jnp.minimum(age, STEPS - 1)]

        def hazards(s, duration):
            switch = DT * ((0.08 + 0.01 * s) * (1 + jnp.exp(-duration)))
            die = DT * (death * (1 + 0.5 * jnp.exp(-2 * duration)) * (1 + 0.1 * s))
            return switch, die, switch + die

        # Exact initial point is distinct from the midpoint grid.
        switch, die, total = hazards(0, prior + tm)
        transfer = jnp.exp(log_mass) * _transfer_factor(total)
        points[p, i] = discount * jnp.exp(log_mass - 0.5 * total)
        log_mass -= total
        raw = [zero, transfer * switch, transfer * die]
        alive = []
        # The previous iteration wrote these durations from different lanes.
        pt.debug_barrier()
        for s in range(2):
            switch, die, total = hazards(s, d)
            mass = cohorts[s]
            transfer = mass * _transfer_factor(total)
            raw[1 - s] += jnp.sum(transfer * switch)
            raw[2] += jnp.sum(transfer * die)
            alive.append(_survive_density(mass, total))
            density[p, s, age] += discount * mass * jnp.exp(-0.5 * total)

        # Only surviving raw arrivals earn a half-step. Chained transfers
        # enter the next carry at duration zero, after all raw arrivals.
        arrivals, next_entry = [], []
        chained = [zero, zero, zero]
        for s in range(2):
            switch, die, total = hazards(s, grid[0])
            transfer = raw[s] * 0.5 * _transfer_factor(0.5 * total)
            chained[1 - s] += transfer * switch
            chained[2] += transfer * die
            arrivals.append(raw[s] * jnp.exp(-0.5 * total))
            next_entry.append(entry[s] + 0.5 * discount * arrivals[s])

        for s in range(2):
            left, right = _split_midpoint_inflow(arrivals[s])
            alive[s] = jnp.where(
                slot == i + 1,
                left + chained[s],
                jnp.where(slot == i, alive[s] + right, alive[s]),
            )
        dead = _add_inflow(*dead, raw[2] + chained[2])

        @pl.when(jax.lax.rem(i + 1, 12) == 0)
        def record():
            k = jax.lax.div(i + 1, 12)
            occupancy[k, p, 0] = jnp.sum(alive[0]) + jnp.exp(log_mass)
            occupancy[k, p, 1] = jnp.sum(alive[1])
            occupancy[k, p, 2] = dead[0] + dead[1]

        return tuple(alive), log_mass, dead, tuple(next_entry)

    init = ((zeros, zeros), zero, (zero, zero), (zero, zero))
    final = jax.lax.fori_loop(0, STEPS, step, init)
    for s in range(2):
        entries[p, s] = final[-1][s]


def projected(ages, *, prior=0.0):
    n = len(ages)
    _, grid = _build_duration_grids(30, STEPS, STEPS, None)
    i = jnp.arange(STEPS, dtype=jnp.int32)
    clocks = (i // 12).astype(ages.dtype) + (i % 12) * DT + 0.5 * DT
    outputs = [(n, 2, WIDTH), (n, STEPS), (n, 2), (31, n, 3)]
    density, points, entries, occupancy = pl.pallas_call(
        partial(exposure_kernel, prior=prior),
        grid=(n,),
        out_shape=tuple(jax.ShapeDtypeStruct(shape, ages.dtype) for shape in outputs),
        compiler_params=pt.CompilerParams(num_warps=1),
    )(ages, grid[0], clocks)

    # Price the two states separately. Avoid TF32 truncation in the dot.
    pv = {}
    for s in range(2):
        k = jnp.arange(s, 72, 2, dtype=ages.dtype)
        durations = [grid[0], jnp.array([0.5 * DT], ages.dtype)]
        exposure = [density[:, s, :STEPS], entries[:, s : s + 1]]
        if s == 0:
            durations.append(prior + clocks)
            exposure.append(points)
        d = jnp.concatenate(durations)[:, None]
        rates = (1 + 0.1 * k) * (1 + 0.2 * jnp.exp(-(1 + 0.05 * k) * d))
        values = jnp.matmul(
            jnp.concatenate(exposure, axis=1), rates, precision="highest"
        )
        pv.update({f"c{2 * j + s}": values[:, j] for j in range(36)})
    return dict(occupancy=occupancy, pv=pv)


def scheduled(fn, schedule):
    warps = dict(zip(WIDTHS, map(int, schedule), strict=True))

    def solve(age):
        with patch.object(_physical, "_warps", warps.__getitem__):
            return fn(age)

    return solve


def cases(n, schedules=("1124", "1248"), prior=0.0):
    model, flows, initial, shared = ring(2, 72)
    if prior:
        initial = model.state_space.initial_distribution(
            {"s0": {"mass": 1.0, "duration": prior}}
        )
    functions = dict(jax=query(model, flows, initial, shared, STEPS, "jax")[0])
    for schedule in schedules:
        for size in (72, 18, 12):
            fn = (
                query(model, flows, initial, shared, STEPS, "pallas")[0]
                if size == 72
                else blocked(model, flows, initial, size)
            )
            functions[f"pallas-{size}-{schedule}"] = scheduled(fn, schedule)
    functions["pallas-projected"] = partial(projected, prior=prior)
    return functions, (jnp.linspace(30.0, 60.0, n, dtype=jnp.float32),)


def measure(n, schedules, prior):
    functions, args = cases(n, schedules, prior)
    result = compare(functions, args, n, 10, atol=1e-4)
    assert len(result["outputs"]) == 73
    for name, row in result["variants"].items():
        if name.startswith("pallas-") and name != "pallas-projected":
            assert row["triton_calls"] == 4 * (72 // int(name.split("-")[1]))
    print(json.dumps(dict(case="payments", prior=prior, forward=result)), flush=True)


if __name__ == "__main__":
    info = environment()
    for path in (
        Path(__file__),
        Path(__file__).with_name("payment_blocks.py"),
        Path(__file__).with_name("stage_warps.py"),
    ):
        info[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    measure(1025, (), 1.375)
    measure(8192, ("1124", "1248"), 0.0)

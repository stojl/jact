"""Experimental persistent semi-Markov forward solves on NVIDIA GPUs.

Run with PYTHONPATH=src python benchmarks/benchmark_persistent.py.
Tested with JAX 0.4.38 + CUDA 12. This is a research comparison, independent
of Jact's solver dispatch. Both paths use the same pointwise rate and payment
functions. The graph, initial mixture, payment attachments and views are fixed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as pt

import jact
from jact.solver import _transfer_factor

STATES = ("active", "disabled", "dead")
EDGES = (
    ("active", "disabled"),
    ("active", "dead"),
    ("disabled", "active"),
    ("disabled", "dead"),
)
INITIAL = (0.9, 0.1, 0.0)
PRIOR_DURATION = 1.5


class Case(NamedTuple):
    rates: tuple[Callable, ...]
    benefit: Callable
    discount: Callable


def disability():
    """Recurring disability model from benchmark_absorbing_states."""

    def hazard(scale):
        def rate(t, d, age):
            return scale * (0.035 + 0.003 * t + 0.0003 * age + 0.06 * jnp.exp(-d))

        return rate

    return Case(
        tuple(hazard(s) for s in (1.0, 0.4, 0.7, 0.5)),
        lambda t, d, age: (0.8 + 0.15 * jnp.exp(-0.2 * d)) * (1 + 0.004 * age),
        lambda t: jnp.exp(-0.025 * t),
    )


def asymmetric():
    """Non-proportional competing hazards and a waiting period."""
    return Case(
        (
            lambda t, d, age: (
                0.01 * jnp.exp(0.03 * (age + t - 50)) * (1 + 0.25 * jnp.sin(d + t))
            ),
            lambda t, d, age: 0.004 * jnp.exp(0.06 * (age + t - 50)),
            lambda t, d, age: 0.01 + 0.8 * jnp.exp(-0.9 * d) / (1 + 0.01 * (age + t)),
            lambda t, d, age: (
                0.012 * jnp.exp(0.05 * (age + t - 50)) + 0.15 * jnp.exp(-d)
            ),
        ),
        lambda t, d, age: jnp.where(d >= 0.25, 1 + 0.01 * (age + t), 0.0),
        lambda t: jnp.exp(-0.03 * t),
    )


def reference(case, horizon, spu, scenario):
    def adapt(fn):
        return lambda t, d, **kw: fn(t, d, kw["age"][:, None])

    model = jact.Model(
        states=STATES, transitions=dict(zip(EDGES, map(adapt, case.rates), strict=True))
    )
    space = model.state_space
    initial = space.initial_distribution(
        {
            "active": {"mass": INITIAL[0], "duration": 0.0},
            "disabled": {"mass": INITIAL[1], "duration": PRIOR_DURATION},
        }
    )
    kwargs = {}
    if scenario != "probability":
        benefit = adapt(case.benefit)
        cf = jact.cashflows
        kwargs["cashflows"] = space.cashflows(
            {
                "benefit": cf.StateRate({"disabled": benefit}),
                "death": cf.TransitionLump({EDGES[1]: benefit, EDGES[3]: benefit}),
            }
        )
        kwargs["cashflow_views"] = {
            "pv": cf.Total(terminal=True, weight=lambda t, **kw: case.discount(t))
        }
    if scenario == "terminal":
        kwargs["probability"] = None

    @jax.jit
    def solve(ages):
        result = model.solve(
            initial,
            horizon,
            spu,
            age=ages,
            record_every=1 if scenario == "probability" else spu,
            **kwargs,
        )
        assert result.states == STATES
        return (
            result.probability,
            None if result.cashflows is None else result.cashflows["pv"],
        )

    return solve


def persistent(case, horizon, spu, scenario, warps, staged):
    """Each program runs one policy for an entire projection or stage."""
    steps = horizon * spu
    record = 1 if scenario == "probability" else spu
    pay = scenario != "probability"
    snapshots = scenario != "terminal"
    dt = 1 / spu

    # Slot j holds the cohort of duration (i-j)*dt at the start of step i.
    # Split midpoint inflow into slots i and i+1. This needs steps+1 slots.
    # At the last snapshot only their sum is observed, so the two oldest
    # slots need not be merged as they are on Jact's fixed duration grid.
    def kernel(ages, previous, out, checkpoint, pv, *, start, end):
        p = pl.program_id(0)
        age = ages[p]
        size = 1 << end.bit_length()
        slot = jnp.arange(size, dtype=jnp.int32)
        zero = jnp.float32(0.0)
        if start:
            # At a stage boundary the last populated cohort has index start.
            def restore(ref):
                return jnp.where(slot <= start, ref[p, jnp.minimum(slot, start)], zero)

            init = (
                restore(previous[0]),
                restore(previous[1]),
                *(ref[p] for ref in previous[2:]),
            )
        else:
            empty = jnp.zeros(size, jnp.float32)
            init = (empty, empty, zero, zero, zero, zero, zero)

        def step(local, state):
            i = local + start
            active, disabled, log_a, log_b, dead, err, value = state
            t = jax.lax.div(i, record) * (record * dt) + jax.lax.rem(i, record) * dt
            tm = t + dt * 0.5
            # Future cohorts have zero mass. Use a valid midpoint for them.
            d = (jnp.maximum(i - slot, 0) + 0.5) * dt

            def benefit(duration):
                return case.benefit(tm, duration, age)

            def flow(mass, duration, row, length=dt):
                first, second = case.rates[row : row + 2]
                h1 = jnp.maximum(length * first(tm, duration, age), 0.0)
                h2 = jnp.maximum(length * second(tm, duration, age), 0.0)
                h = h1 + h2
                factor = _transfer_factor(h)
                return mass * (h1 * factor), mass * (h2 * factor), h

            ab, ad, ha = flow(active, d, 0)
            ba, bd, hb = flow(disabled, d, 2)
            # The initial point masses retain their exact prior durations.
            pa = INITIAL[0] * jnp.exp(log_a)
            pb = INITIAL[1] * jnp.exp(log_b)
            db = PRIOR_DURATION + t + 0.5 * dt
            xab, xad, hpa = flow(pa, tm, 0)
            xba, xbd, hpb = flow(pb, db, 2)
            ina = jnp.sum(ba) + xba
            inb = jnp.sum(ab) + xab
            ind = jnp.sum(ad + bd) + xad + xbd
            # New arrivals can transition again during the second half-step.
            cab, cad, ah = flow(ina, 0.5 * dt, 0, 0.5 * dt)
            cba, cbd, bh = flow(inb, 0.5 * dt, 2, 0.5 * dt)
            sa = ina * jnp.exp(-ah)
            sb = inb * jnp.exp(-bh)
            if pay:
                annuity = dt * (
                    jnp.sum(disabled * jnp.exp(-0.5 * hb) * benefit(d))
                    + INITIAL[1] * jnp.exp(log_b - 0.5 * hpb) * benefit(db)
                    + 0.5 * sb * benefit(0.5 * dt)
                )
                lump = (
                    jnp.sum((ad + bd) * benefit(d))
                    + xad * benefit(tm)
                    + xbd * benefit(db)
                    + (cad + cbd) * benefit(0.0)
                )
                value = value + (annuity + lump) * case.discount(tm)

            def move(density, h, surviving, chained):
                surv = density + density * jnp.expm1(-h)
                return jnp.where(
                    slot == i + 1,
                    0.5 * surviving + chained,
                    jnp.where(slot == i, surv + 0.5 * surviving, surv),
                )

            active = move(active, ha, sa, cba)
            disabled = move(disabled, hb, sb, cab)
            log_a = log_a - hpa
            log_b = log_b - hpb
            delta = (ind + cad + cbd) + err
            total = dead + delta
            err = delta - (total - dead)
            if out is not None:

                @pl.when(jax.lax.rem(i + 1, record) == 0)
                def save():
                    k = jax.lax.div(i, record) - start // record
                    out[k, p, 0] = jnp.sum(active) + INITIAL[0] * jnp.exp(log_a)
                    out[k, p, 1] = jnp.sum(disabled) + INITIAL[1] * jnp.exp(log_b)
                    out[k, p, 2] = total + err

            return active, disabled, log_a, log_b, total, err, value

        final = jax.lax.fori_loop(0, end - start, step, init)
        if checkpoint is not None:
            for ref, density in zip(checkpoint[:2], final[:2], strict=True):
                ref[p, slot] = density
            for ref, scalar in zip(checkpoint[2:], final[2:], strict=True):
                ref[p] = scalar
        if pv is not None:
            pv[p] = final[-1]

    @jax.jit
    def solve(ages):
        n = ages.size
        totals = jax.ShapeDtypeStruct((n,), jnp.float32)
        params = getattr(pt, "CompilerParams", None) or pt.TritonCompilerParams
        history = [jnp.broadcast_to(jnp.array(INITIAL, jnp.float32), (1, n, 3))]
        previous = None
        start = 0
        # A width of 64 can carry steps 0..62, then 128 up to step 126, etc.
        # The single-stage variant needs no explicit global density checkpoints.
        width = 64 if staged else 1 << steps.bit_length()
        while start < steps:
            end = min(width - 1, steps)
            records = end // record - start // record
            probs = (
                jax.ShapeDtypeStruct((records, n, 3), jnp.float32)
                if snapshots and records
                else None
            )
            density = jax.ShapeDtypeStruct((n, width), jnp.float32)
            checkpoint = (density, density) + (totals,) * 5 if end < steps else None
            # Aim for at most 16 cohort slots per thread on long projections.
            stage_warps = warps or min(8, max(1, width // 512))
            prob, previous, pv = pl.pallas_call(
                partial(kernel, start=start, end=end),
                grid=(n,),
                out_shape=(probs, checkpoint, totals if end == steps and pay else None),
                compiler_params=params(num_warps=stage_warps),
            )(ages, previous)
            if prob is not None:
                history.append(prob)
            start = end
            width *= 2
        return jnp.concatenate(history) if snapshots else None, pv

    return solve


def compare(case, horizon, spu, scenario, warps, staged, ages, repeats, trace_dir=None):
    functions = (
        reference(case, horizon, spu, scenario),
        persistent(case, horizon, spu, scenario, warps, staged),
    )
    compiled = []
    cold = []
    for fn in functions:
        start = time.perf_counter()
        compiled.append(fn.lower(ages).compile())
        cold.append(time.perf_counter() - start)
    expected, actual = [jax.device_get(fn(ages)) for fn in compiled]
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    errors = {}
    for key, a, b in zip(("probability", "pv"), expected, actual, strict=True):
        if a is None:
            continue
        np.testing.assert_equal(b.shape, a.shape)
        assert np.isfinite(b).all()
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=1e-6)
        errors[key] = float(np.max(np.abs(b - a)))
    if actual[0] is not None:
        np.testing.assert_allclose(actual[0].sum(axis=-1), 1.0, atol=1e-5)
    times = [[], []]
    for i in range(repeats + 3):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            jax.block_until_ready(compiled[j](ages))
            if i >= 3:
                times[j].append(1000 * (time.perf_counter() - start))
    base, trial = map(statistics.median, times)
    # Collect traces separately so profiling overhead is outside the timings.
    if trace_dir:
        for label, fn in zip(("reference", "persistent"), compiled, strict=True):
            path = trace_dir / f"{scenario}-{ages.size}-{label}"
            with jax.profiler.trace(str(path), create_perfetto_trace=True):
                for _ in range(2):
                    jax.block_until_ready(fn(ages))
    return dict(
        scenario=scenario,
        batch=ages.size,
        warps=warps or "adaptive",
        jact_ms=base,
        persistent_ms=trial,
        speedup=base / trial,
        max_abs_diff=errors,
        compile_seconds=cold,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1024, 8192])
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--steps-per-unit", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Grow the cohort vector as new durations become reachable.",
    )
    parser.add_argument(
        "--warps",
        type=int,
        choices=(1, 2, 4, 8),
        help="Override the per-stage warp count.",
    )
    parser.add_argument(
        "--trace-dir", help="Save separate Perfetto traces after timing."
    )
    parser.add_argument(
        "--profile", choices=("disability", "asymmetric"), default="disability"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=("probability", "combined", "terminal"),
        default=["probability", "combined", "terminal"],
    )
    args = parser.parse_args()
    if min(*args.batches, args.horizon, args.steps_per_unit, args.repeats) < 1:
        parser.error("Sizes and repetitions must be positive.")
    if jax.config.jax_enable_x64:
        parser.error("This experiment compares float32 solves. Set JAX_ENABLE_X64=0.")
    if jax.default_backend() != "gpu":
        parser.error("A CUDA GPU is required.")
    print(
        json.dumps(
            dict(jax=jax.__version__, device=jax.devices()[0].device_kind, **vars(args))
        ),
        flush=True,
    )
    case = disability() if args.profile == "disability" else asymmetric()
    for n in args.batches:
        ages = jax.block_until_ready(jnp.linspace(35, 75, n, dtype=jnp.float32))
        for scenario in args.scenarios:
            print(
                json.dumps(
                    compare(
                        case,
                        args.horizon,
                        args.steps_per_unit,
                        scenario,
                        args.warps,
                        args.staged,
                        ages,
                        args.repeats,
                        Path(args.trace_dir) if args.trace_dir else None,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()

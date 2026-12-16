"""Recurrent disability with an interpolated recovery intensity."""

import argparse
import json
import subprocess
import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import jact
from jact._planning import _build_duration_grids, _duration_width
from jact._pointwise import (
    Domain,
    Factor,
    PreparedRate,
    compile_rates,
    policies,
    vectorize,
)
from jact._queries import Occupancy, Payments, prepare_queries
from jact._sampling import SamplingPlan
from jact.experimental import Shared, pointwise

STEPS = 360
FREQ = 12


class Tables(NamedTuple):
    """Age and duration interpolation tables.

    A plain tuple of equal-length arrays is stacked into one array when bound
    as a solve input, and every step then slices the rows back out.
    """

    age: jnp.ndarray
    age_value: jnp.ndarray
    duration: jnp.ndarray
    duration_value: jnp.ndarray


def risk(x):
    return (
        0.4 * x[..., 1] + 0.3 * jnp.tanh(x[..., 2] - x[..., 3]) + 0.1 * x[..., 1] ** 2
    )


def age_rate(t, x, tables):
    return jnp.interp(x[..., 0] + t, tables[0], tables[1])


def duration_rate(d, tables):
    return jnp.interp(d, tables[2], tables[3])


def residual(r, a, d):
    return jnp.exp(r + a + d)


def recovery(t, d, x, tables):
    return residual(risk(x), age_rate(t, x, tables), duration_rate(d, tables))


FULL = (None, None, None)
COMPRESSED = (1.0, 0.25, 2.5)


def schedule(dtype, limits):
    intensity, payment, probability = limits
    i = jnp.arange(STEPS, dtype=dtype)
    t = (i // 12) + (i % 12) * (1 / FREQ) + 0.5 / FREQ
    width = _duration_width(probability, FREQ, STEPS)
    left, mid = _build_duration_grids(30, STEPS, width, probability)
    return t, SamplingPlan.build(mid, left, 1 / FREQ, intensity, payment, probability)


def prepare(x, prior, tables, limits=FULL, block=0):
    t, plan = schedule(x.dtype, limits)
    grid = plan.intensity
    return (
        risk(x),
        policies(lambda row: age_rate(t, row, tables), x, block),
        duration_rate(grid.durations[0], tables),
        policies(
            lambda p: duration_rate(grid.context.clamp(p + t), tables), prior, block
        ),
    )


def automatic(x, prior, tables):
    fn = rates("automatic", x, prior, tables, False, FULL, None)["recovery"]
    assert isinstance(fn, PreparedRate)
    return fn


def onset(t, d, x, tables):
    return onset_link(risk(x), age_rate(t, x, tables))


def onset_link(r, a):
    return 0.018 * jnp.exp(0.35 * r - 0.45 * a)


def mortality(t, d, x, tables):
    return mortality_link(age_rate(t, x, tables), duration_rate(d, tables))


def mortality_link(a, u):
    return 0.015 * jnp.exp(-0.65 * a - 0.2 * u)


def income(t, d, x, tables):
    return payment_link(risk(x), d)


def payment_link(r, d):
    return 12000.0 * jnp.exp(0.1 * r) * (d >= 0.25)


def ordinary(fn, tables):
    def callback(t, d, features):
        return fn(t, d, features[:, None, :], tables)

    return callback


def public(fn):
    """The same scalar function under the public pointwise contract."""
    return pointwise(lambda t, d, *, features, tables: fn(t, d, features, tables))


# "public-prepared" is the public model with automatic preparation in the
# solve: no hand wiring, unlike "public-automatic".
PUBLIC = ("public", "public-automatic", "public-prepared")


def rates(mode, x, prior, tables, shared, limits, block, diagnostics=None):
    callbacks = {"recovery": recovery}
    if shared:
        callbacks.update(onset=onset, mortality=mortality, income=income)
    if mode in PUBLIC:
        callbacks = {k: public(fn) for k, fn in callbacks.items()}
    if mode in ("public", "public-prepared"):
        return callbacks
    if mode in ("ordinary", "pointwise"):
        bind = ordinary if mode == "ordinary" else vectorize
        return {k: bind(fn, tables) for k, fn in callbacks.items()}
    times, plan = schedule(x.dtype, limits)
    disabled = Domain(plan.intensity, 1, prior)
    domains = dict(
        recovery=disabled,
        mortality=disabled,
        onset=Domain(plan.intensity, 0, jnp.zeros_like(prior)),
        income=Domain(plan.payment, 1, prior, True),
    )
    if mode in ("automatic", "public-automatic"):
        return compile_rates(
            callbacks, domains, x, tables, times, FREQ, block, diagnostics
        )
    r, a, g, e = prepare(x, prior, tables, limits, block)
    score = Factor("policy", r)
    age = Factor("policy_time", a)
    duration = Factor("duration", g, e)
    result = {
        "recovery": PreparedRate(
            lambda t, d, x, r, a, u: residual(r, a, u),
            (score, age, duration),
            FREQ,
            disabled,
        )
    }
    if shared:
        result.update(
            onset=PreparedRate(
                lambda t, d, x, r, a: onset_link(r, a),
                (score, age),
                FREQ,
                domains["onset"],
            ),
            mortality=PreparedRate(
                lambda t, d, x, a, u: mortality_link(a, u),
                (age, duration),
                FREQ,
                disabled,
            ),
            income=PreparedRate(
                lambda t, d, x, r: payment_link(r, d), (score,), FREQ, domains["income"]
            ),
        )
    return result


def value(
    mode,
    engine,
    x,
    prior,
    tables,
    shared=False,
    limits=FULL,
    block=None,
    diagnostics=None,
    queries=False,
):
    bound = rates(mode, x, prior, tables, shared, limits, block, diagnostics)
    mark = pointwise if mode in PUBLIC else (lambda fn: fn)
    start = bound.get("onset", mark(lambda t, d, **kw: 0.018 * jnp.exp(0.019 * t)))
    death = bound.get("mortality", mark(lambda t, d, **kw: 0.015 * jnp.exp(0.045 * t)))
    benefit = bound.get("income", mark(lambda t, d, **kw: 12000.0 * (d >= 0.25)))
    rate = bound["recovery"]
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): start,
            ("active", "dead"): mark(lambda t, d, **kw: 0.005 * jnp.exp(0.055 * t)),
            ("disabled", "active"): rate,
            ("disabled", "dead"): death,
        },
    )
    space = model.state_space
    initial = space.initial_distribution(
        {
            "active": {"mass": 0.8, "duration": 0.0},
            "disabled": {"mass": 0.2, "duration": prior},
        }
    )
    cash = space.cashflows({"income": jact.cashflows.StateRate({"disabled": benefit})})

    def discount(t, **kw):
        return jnp.exp(-0.03 * t)

    discount = mark(discount)
    solver = jact.experimental.pointwise_solver(
        model, engine=engine, prepare=mode == "public-prepared"
    )
    options = dict(
        initial=initial,
        horizon=30,
        steps_per_unit=FREQ,
        record_every=12,
        features=x,
        intensity_duration_limit=limits[0],
        payment_duration_limit=limits[1],
        probability_duration_limit=limits[2],
        cashflows=cash,
    )
    if mode in ("public", "public-prepared"):
        options["tables"] = Shared(Tables(*tables))
    if queries:
        plan = prepare_queries(
            model,
            occupancy=Occupancy(),
            payments={"pv": Payments(terminal=True, weight=discount)},
            **options,
        )
        return solver._execute(*plan)
    views = {"pv": jact.cashflows.Total(terminal=True, weight=discount)}
    return solver.solve(**options, cashflow_views=views)


def inputs(n):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 4))
    x[:, 0] = rng.uniform(25, 60, n)
    return (
        jnp.asarray(x, dtype=float),
        jnp.asarray(rng.uniform(0.01, 4, n), dtype=float),
        tuple(
            map(
                jnp.array,
                (
                    [25.0, 40.0, 55.0, 70.0, 90.0],
                    [-0.2, -0.4, -0.9, -1.6, -2.0],
                    [0.0, 0.25, 1.0, 3.0, 35.0],
                    [0.3, 0.1, -0.4, -1.2, -1.6],
                ),
            )
        ),
    )


def timed(fn, *args):
    start = time.perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, (time.perf_counter() - start) * 1000


def errors(ref, result):
    out = {}
    for name, a, b in [
        ("occupancy", ref.probability, result.probability),
        ("pv", ref.cashflows["pv"], result.cashflows["pv"]),
    ]:
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=5e-6)
        out[name] = float(jnp.max(jnp.abs(a - b)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument(
        "--mode",
        choices=("ordinary", "manual", "pointwise", "automatic", *PUBLIC),
        default="manual",
    )
    parser.add_argument("--engine", choices=("jax", "pallas"), default="jax")
    parser.add_argument("--queries", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--block", type=int, default=0)
    args = parser.parse_args()
    data = jax.block_until_ready(inputs(args.batch))
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.__version__ == "0.7.2"
    limits = COMPRESSED if args.compressed else FULL
    diagnostics = []
    fn = jax.jit(
        partial(
            value,
            args.mode,
            args.engine,
            shared=args.shared,
            limits=limits,
            block=args.block,
            diagnostics=diagnostics,
            queries=args.queries,
        )
    )
    exe, compile_ms = timed(lambda: fn.lower(*data).compile())
    result, cold = timed(exe, *data)
    stats = dev.memory_stats()
    reference = jax.jit(
        partial(value, "ordinary", "jax", shared=args.shared, limits=limits)
    )
    ref = reference(*data)
    err = errors(ref, result)
    warm = [timed(exe, *data)[1] for _ in range(10)]
    x, prior, tables = data
    changed = (
        x,
        prior,
        (
            tables[0],
            tables[1] + 0.05,
            tables[2]
            .at[2 if not args.compressed else 3]
            .set(1.0 if args.compressed else 0.25),
            tables[3],
        ),
    )
    updated = exe(*changed)
    changed_error = errors(reference(*changed), updated)
    delta = float(jnp.max(jnp.abs(updated.cashflows["pv"] - result.cashflows["pv"])))
    assert delta > 0
    compression_error = {}
    tail_error = {}
    if args.compressed:
        full = jax.jit(partial(value, "ordinary", "jax", shared=args.shared))(*data)
        # Hold callback cutoffs fixed to isolate the probability tail.
        history = jax.jit(
            partial(
                value, "ordinary", "jax", shared=args.shared, limits=(*limits[:2], None)
            )
        )(*data)
        tail_error = errors(history, ref)
        compression_error = dict(
            occupancy=float(jnp.max(jnp.abs(ref.probability - full.probability))),
            pv=float(jnp.max(jnp.abs(ref.cashflows["pv"] - full.cashflows["pv"]))),
        )
    prep = []
    size = 0
    temp = 0
    if args.mode in ("manual", "automatic", "public-automatic"):

        def stage(*xs):
            bound = rates(args.mode, *xs, args.shared, limits, args.block)
            return tuple(
                {id(a): a for fn in bound.values() for a in fn.operands}.values()
            )

        compiled = jax.jit(stage).lower(*data).compile()
        tables = jax.block_until_ready(compiled(*data))
        size = sum(x.nbytes for x in tables)
        temp = compiled.memory_analysis().temp_size_in_bytes
        if args.mode in ("automatic", "public-automatic"):
            assert sum(item["bytes"] for item in diagnostics) == size
            assert [item["samples"] for item in diagnostics if item["bytes"]] == [
                a.size for a in tables
            ]
            if args.shared:
                assert set(diagnostics[0]["consumers"]) == {
                    "onset",
                    "recovery",
                    "income",
                }
                assert set(diagnostics[1]["consumers"]) == {
                    "onset",
                    "recovery",
                    "mortality",
                }
        prep = [timed(compiled, *data)[1] for _ in range(10)]
    print(
        json.dumps(
            dict(
                **vars(args),
                device=dev.device_kind,
                jax=jax.__version__,
                revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                dtype=str(data[0].dtype),
                compile_ms=compile_ms,
                cold_ms=cold,
                peak_bytes=stats["peak_bytes_in_use"],
                live_bytes=stats["bytes_in_use"],
                preparation_temp_bytes=temp,
                executable_temp_bytes=exe.memory_analysis().temp_size_in_bytes,
                diagnostics=diagnostics,
                limits=limits,
                compression_error=compression_error,
                tail_error=tail_error,
                preparation_bytes=size,
                preparation_ms=prep,
                warm_ms=warm,
                policies_per_second=args.batch * 1000 / float(np.median(warm)),
                sample_counts=[int(x.size) for x in tables] if size else [],
                max_abs=err,
                changed_error=changed_error,
                pv_change=delta,
            )
        )
    )


if __name__ == "__main__":
    main()

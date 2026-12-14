"""Recurrent disability with an interpolated recovery intensity."""

import argparse
import json
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

import jact
from jact._planning import _build_duration_grids
from jact._pointwise import PreparedRate, prepare_pointwise, vectorize

STEPS = 360
FREQ = 12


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


def samples(dtype):
    i = jnp.arange(STEPS, dtype=dtype)
    t = (i // 12) + (i % 12) * (1 / FREQ) + 0.5 / FREQ
    grid = _build_duration_grids(30, STEPS, STEPS, None)[1][0]
    return t, grid


def prepare(x, prior, tables):
    t, grid = samples(x.dtype)
    return (
        risk(x),
        age_rate(t[None, :], x[:, None, :], tables),
        duration_rate(grid, tables),
        duration_rate(prior[:, None] + t, tables),
    )


def automatic(x, prior, tables):
    return prepare_pointwise(recovery, x, prior, tables, *samples(x.dtype), FREQ)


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


def value(mode, engine, x, prior, tables, shared=False):
    features = x
    start = lambda t, d, **kw: 0.018 * jnp.exp(0.019 * t)
    death = lambda t, d, **kw: 0.015 * jnp.exp(0.045 * t)
    benefit = lambda t, d, **kw: 12000.0 * (d >= 0.25)
    if shared and mode == "manual":
        r, a, g, e = prepare(x, prior, tables)
        start = PreparedRate(lambda r,a,u: onset_link(r,a), r,a,g,e,FREQ)
        death = PreparedRate(lambda r,a,u: mortality_link(a,u), r,a,g,e,FREQ)
        features = r
        benefit = lambda t,d,features: payment_link(features[:,None],d)
    elif shared:
        bind = ordinary if mode == "ordinary" else vectorize
        start, death, benefit = (bind(fn, tables) for fn in (onset,mortality,income))
    if mode == "ordinary":

        def rate(t, d, features):
            return recovery(t, d, features[:, None, :], tables)
    elif mode == "pointwise":
        rate = vectorize(recovery, tables)
    elif mode == "manual":
        rate = PreparedRate(residual, *((r,a,g,e) if shared else prepare(x, prior, tables)), FREQ)
    else:
        rate = automatic(x, prior, tables)

    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): start,
            ("active", "dead"): lambda t, d, **kw: 0.005 * jnp.exp(0.055 * t),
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
    cash = space.cashflows(
        {
            "income": jact.cashflows.StateRate(
                {"disabled": benefit}
            )
        }
    )
    views = {
        "pv": jact.cashflows.Total(
            terminal=True, weight=lambda t, **kw: jnp.exp(-0.03 * t)
        )
    }
    solver = jact.experimental.pointwise_solver(model, engine=engine)
    return solver.solve(
        initial=initial,
        horizon=30,
        steps_per_unit=FREQ,
        record_every=12,
        features=features,
        cashflows=cash,
        cashflow_views=views,
    )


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
        choices=("ordinary", "manual", "pointwise", "automatic"),
        default="manual",
    )
    parser.add_argument("--engine", choices=("jax", "pallas"), default="jax")
    parser.add_argument("--shared", action="store_true")
    args = parser.parse_args()
    data = jax.block_until_ready(inputs(args.batch))
    dev = jax.devices()[0]
    assert dev.platform == "gpu" and jax.__version__ == "0.7.2"
    fn = jax.jit(lambda *xs: value(args.mode, args.engine, *xs, shared=args.shared))
    exe, compile_ms = timed(lambda: fn.lower(*data).compile())
    result, cold = timed(exe, *data)
    peak = dev.memory_stats()["peak_bytes_in_use"]
    reference = jax.jit(lambda *xs: value("ordinary", "jax", *xs, shared=args.shared))
    err = errors(reference(*data), result)
    warm = [timed(exe, *data)[1] for _ in range(10)]
    x, prior, tables = data
    changed = (
        x,
        prior,
        (tables[0], tables[1] + 0.05, tables[2].at[2].set(0.25), tables[3]),
    )
    updated = exe(*changed)
    changed_error = errors(reference(*changed), updated)
    delta = float(jnp.max(jnp.abs(updated.cashflows["pv"] - result.cashflows["pv"])))
    assert delta > 0
    prep = []
    size = 0
    if args.mode in ("manual", "automatic"):
        stage = jax.jit(
            prepare if args.mode == "manual" else lambda *xs: automatic(*xs).operands
        )
        tables = stage(*data)
        size = sum(x.nbytes for x in tables)
        jax.block_until_ready(tables)
        prep = [timed(stage, *data)[1] for _ in range(10)]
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
                peak_bytes=peak,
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

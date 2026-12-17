"""Measure public pointwise compilation by computational structure.

Run each case in a fresh process for independent allocator peaks:
PYTHONPATH=src python benchmarks/benchmark_compiler.py > compiler.jsonl
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jact  # noqa: E402
from benchmarks.benchmark_disability import FULL, schedule  # noqa: E402
from benchmarks.compare_solvers import environment  # noqa: E402
from jact._pointwise import Domain, compile_rates  # noqa: E402
from jact.experimental import Shared, pointwise, pointwise_solver  # noqa: E402
from tests.compiler_workloads import NAMES, program  # noqa: E402


def measure(fn, args, check=None):
    start = time.perf_counter()
    exe = jax.jit(fn).lower(*args).compile()
    compile_s = time.perf_counter() - start
    samples = []
    for i in range(8):
        start = time.perf_counter()
        result = jax.block_until_ready(exe(*args))
        samples.append((time.perf_counter() - start) * 1e3)
        if i == 0 and check is not None:
            check(result)
    return dict(
        compile_s=compile_s,
        cold_ms=samples[0],
        samples_ms=samples[1:],
        median_ms=float(np.median(samples[1:])),
        scratch_bytes=exe.memory_analysis().temp_size_in_bytes,
    )


def run(name, batch, engine, prepared, reassociate=True):
    score, weights = program(name)
    x = jnp.asarray(np.random.default_rng(42).uniform(0, 3, (batch, 3)), jnp.float32)
    prior = x[:, 2]

    @pointwise
    def rate(t, d, *, features, tables):
        return 0.1 * jnp.exp(score(t, d, features, tables))

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): rate, ("b", "a"): pointwise(lambda t, d: 0.2)},
    )
    space = model.state_space
    flows = space.cashflows(
        {"benefit": jact.cashflows.StateRate({"b": pointwise(lambda t, d: 1.0)})}
    )

    def solve(solver):
        def value(x, prior, weights):
            initial = space.initial_distribution(
                {"a": {"mass": 1.0, "duration": prior}}
            )
            return solver.solve(
                initial=initial,
                horizon=30,
                steps_per_unit=12,
                record_every=12,
                features=x,
                tables=Shared(weights),
                cashflows=flows,
                cashflow_views={
                    "pv": jact.cashflows.Total(
                        terminal=True, weight=pointwise(lambda t: jnp.exp(-0.03 * t))
                    )
                },
            )

        return value

    args = jax.block_until_ready((x, prior, weights))
    solver = pointwise_solver(
        model, engine=engine, prepare=prepared, reassociate=reassociate
    )
    errors = []
    peak = {}

    def check(actual):
        peak["peak_bytes"] = (jax.devices()[0].memory_stats() or {}).get(
            "peak_bytes_in_use"
        )
        reference = jax.jit(solve(pointwise_solver(model, engine="jax")))(*args)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-6)
            errors.append(float(jnp.max(jnp.abs(a - b))))

    stats = measure(solve(solver), args, check)
    stats.update(peak, max_abs_errors=errors)
    if prepared:
        records = []

        def preparation(x, prior, weights):
            times, plan = schedule(x.dtype, FULL)
            return compile_rates(
                {"rate": rate},
                {"rate": Domain(plan.intensity, 0, prior)},
                x,
                weights,
                times,
                12,
                engine=engine,
                diagnostics=records,
                group=reassociate,
            )["rate"].operands

        stats["standalone_preparation"] = measure(preparation, args)
        stats["placement"] = records
        stats["preparation_bytes"] = sum(r["bytes"] for r in records)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=NAMES)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--engines", nargs="+", default=["jax", "pallas"])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.case:
        (engine,) = args.engines
        try:
            stats = run(args.case, args.batch, engine, args.prepare, not args.strict)
        except (ValueError, NotImplementedError) as exc:
            if engine != "pallas" or "Use model.solve" not in str(exc):
                raise
            stats = dict(rejected=str(exc))
        print(
            json.dumps(
                dict(
                    case=args.case,
                    batch=args.batch,
                    engine=engine,
                    prepared=args.prepare,
                    reassociate=args.prepare and not args.strict,
                    **stats,
                )
            )
        )
    else:
        print(json.dumps(dict(environment=environment())), flush=True)
        for name in NAMES:
            for engine in args.engines:
                for flag in ([], ["--prepare"]):
                    subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--case",
                            name,
                            "--batch",
                            str(args.batch),
                            "--engines",
                            engine,
                            *flag,
                            *(["--strict"] if args.strict else []),
                        ],
                        check=True,
                    )

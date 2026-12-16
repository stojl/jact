"""Experiment C: aggregate-only streaming of a large portfolio (roadmap A4).

One compiled executable values the group income protection portfolio
(tests/product_workload.py) in fixed-size batches streamed from host
chunks. Portfolio present value, claim counts and aggregate occupancy are
combined on the device without retaining per-policy results.

Each portfolio size runs in a fresh process so the allocator peak belongs
to that size. Within it the script times compilation, then three end-to-end
``stream`` calls, then a synchronized replica of the same loop that
separates host preparation, transfer, compute and aggregation. Before
timing, the aggregate sums of the first chunk are checked against a plan
that keeps per-policy results.

    python benchmarks/benchmark_portfolio_stream.py --policies 100000 1000000
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from compare_solvers import environment  # noqa: E402

from jact.experimental import (  # noqa: E402
    InputSchema,
    Occupancy,
    Payments,
    Shared,
    TransitionCount,
    compile_plan,
    pointwise,
)
from tests import product_workload as product  # noqa: E402

HORIZON, STEPS, RECORD = 30, 12, 12


def members(n: int, seed: int) -> dict[str, np.ndarray]:
    """Host arrays shaped like product.portfolio, never placed on a device."""
    rng = np.random.default_rng(seed)
    f = np.float32
    return dict(
        age=rng.uniform(22.0, 60.0, n).astype(f),
        expiry=np.where(rng.uniform(size=n) < 0.7, 65.0, 67.0).astype(f),
        salary=rng.lognormal(10.6, 0.35, n).astype(f),
        female=(rng.uniform(size=n) < 0.45).astype(f),
        occupation=np.eye(4, dtype=f)[rng.integers(0, 4, n)],
        claim_duration=rng.uniform(0.0, 3.0, n).astype(f),
        claim_share=rng.uniform(0.0, 0.08, n).astype(f),
    )


def chunk(model, n: int, seed: int):
    data = members(n, seed)
    share, duration = data.pop("claim_share"), data.pop("claim_duration")
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 1.0 - share, "duration": 0.0},
            "disabled": {"mass": share, "duration": duration},
        },
        normalise=False,
    )
    return initial, data


def plan_for(
    model, flows, batch: int, policy_results: bool, engine: str, prepare: bool = False
):
    sample = members(2, 0)
    del sample["claim_share"], sample["claim_duration"]
    schema = InputSchema.of(
        initial_states=("active", "disabled"),
        **sample,
        rates=Shared(product.tables()),
    )
    discount = pointwise(lambda t: jnp.exp(-0.025 * t))
    return compile_plan(
        model,
        schema,
        horizon=HORIZON,
        steps_per_unit=STEPS,
        record_every=RECORD,
        batch_size=batch,
        engine=engine,
        dtype=jnp.float32,
        policy_results=policy_results,
        prepare=prepare,
        cashflows=flows,
        occupancy=Occupancy(),
        payments={"pv": Payments(weight=discount, terminal=True)},
        measures={"claims": TransitionCount(("active", "disabled"), terminal=True)},
    )


def ready(tree: Any) -> Any:
    return jax.block_until_ready(tree)


def single(
    policies: int, batch: int, chunk_size: int, engine: str, prepare: bool = False
) -> dict:
    model, flows = product.pointwise_model()
    sizes = [chunk_size] * (policies // chunk_size)
    if policies % chunk_size:
        sizes.append(policies % chunk_size)
    rates = product.tables()

    def chunks():
        for seed, n in enumerate(sizes):
            yield chunk(model, n, seed)

    # Correctness before timing: aggregate sums against per-policy results.
    check = plan_for(model, flows, batch, True, "jax")
    first = check.stream(iter([chunk(model, sizes[0], 0)]), rates=rates)
    start = time.perf_counter()
    plan = plan_for(model, flows, batch, False, engine, prepare)
    compile_s = time.perf_counter() - start
    probe = plan.stream(iter([chunk(model, sizes[0], 0)]), rates=rates)
    reference = first.result
    errors = {
        "occupancy": float(
            np.max(
                np.abs(np.asarray(probe.sums.occupancy) - reference.occupancy.sum(1))
            )
        ),
        "pv": float(abs(probe.totals["pv"] - reference.payments["pv"].sum())),
        "claims": float(
            abs(probe.totals["claims"] - reference.measures["claims"].sum())
        ),
    }
    np.testing.assert_allclose(
        probe.sums.occupancy, reference.occupancy.sum(1), rtol=1e-4
    )
    np.testing.assert_allclose(
        probe.totals["pv"], reference.payments["pv"].sum(), rtol=1e-4
    )
    np.testing.assert_allclose(
        probe.totals["claims"], reference.measures["claims"].sum(), rtol=1e-4
    )
    changed = dict(rates, recovery=rates["recovery"] * 1.2)
    updated = plan.stream([chunk(model, sizes[0], 0)], rates=changed)
    fresh = check.stream([chunk(model, sizes[0], 0)], rates=changed)
    for a, b in zip(
        jax.tree.leaves(updated.sums), jax.tree.leaves(fresh.sums), strict=True
    ):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
    assert float(updated.totals["pv"]) != float(probe.totals["pv"])
    del check, first, reference, fresh

    samples = []
    for _ in range(3):
        start = time.perf_counter()
        out = plan.stream(chunks(), rates=rates)
        ready(out.sums)
        samples.append(time.perf_counter() - start)
    stream_s = float(np.median(samples))

    # Synchronized replica of CompiledPlan.stream, phase by phase.
    phases = dict(host=0.0, transfer=0.0, compute=0.0, aggregate=0.0)
    resident = {"rates": Shared(jax.device_put(rates))}
    sums = None
    clock = time.perf_counter()
    for initial, inputs in chunks():
        for arguments, _ in plan._batches(initial, {**inputs, **resident}, host=True):
            now = time.perf_counter()
            phases["host"] += now - clock
            arguments = ready(jax.device_put(arguments))
            clock = time.perf_counter()
            phases["transfer"] += clock - now
            _, batch_sums = ready(plan._executable(*arguments))
            now = time.perf_counter()
            phases["compute"] += now - clock
            sums = (
                batch_sums
                if sums is None
                else ready(jax.tree.map(jnp.add, sums, batch_sums))
            )
            clock = time.perf_counter()
            phases["aggregate"] += clock - now
    assert sums is not None
    for a, b in zip(jax.tree.leaves(sums), jax.tree.leaves(out.sums), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)

    assert plan.compilations == 1
    stats = jax.devices()[0].memory_stats() or {}
    return dict(
        experiment="C",
        policies=policies,
        batch=batch,
        chunk=chunk_size,
        engine=engine,
        batches=out.batches,
        executions=plan.executions,
        compilations=plan.compilations,
        compile_s=compile_s,
        stream_s=stream_s,
        stream_samples_s=samples,
        prepare=prepare,
        policies_per_second=policies / stream_s,
        peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        scratch_bytes=plan._executable.memory_analysis().temp_size_in_bytes,
        probe_pv=float(probe.totals["pv"]),
        changed_probe_pv=float(updated.totals["pv"]),
        **{f"{k}_s": v for k, v in phases.items()},
        peak_bytes=stats.get("peak_bytes_in_use"),
        bytes_in_use=stats.get("bytes_in_use"),
        pv=float(out.totals["pv"]),
        claims=float(out.totals["claims"]),
        occupancy_final=np.asarray(out.sums.occupancy[-1]).tolist(),
        first_chunk_errors=errors,
        environment=environment(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", type=int, nargs="+", default=[100_000, 1_000_000])
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=65536)
    parser.add_argument("--engine", default="jax")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.single:
        (policies,) = args.policies
        print(
            json.dumps(
                single(policies, args.batch, args.chunk, args.engine, args.prepare)
            )
        )
        return
    for policies in args.policies:
        # A fresh process per size: the allocator peak belongs to that size.
        line = (
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--single",
                    "--policies",
                    str(policies),
                    "--batch",
                    str(args.batch),
                    "--chunk",
                    str(args.chunk),
                    "--engine",
                    args.engine,
                    *(["--prepare"] if args.prepare else []),
                ],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        print(line, flush=True)


if __name__ == "__main__":
    main()

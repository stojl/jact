"""Measure whole-solve policy blocking on CPU with one compiled call per portfolio."""

import argparse
import hashlib
import json
import os
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import compare, environment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jact  # noqa: E402
from benchmarks.benchmark_disability import inputs, value  # noqa: E402
from benchmarks.benchmark_query_scale import project  # noqa: E402
from tests.tree_workload import valuation  # noqa: E402


def marginal(age):
    model = jact.Model(
        states=("active", "dead"),
        transitions={
            ("active", "dead"): jact.experimental.pointwise(
                lambda t, age: 0.003 * jnp.exp(0.06 * (age + t - 40))
            )
        },
    )
    return model.solve(
        initial="active", age=age, horizon=30, steps_per_unit=12, record_every=12
    )


def workload(name, n):
    """Return a solve, policy-major operands and shared runtime operands."""
    if name == "marginal":
        return marginal, (jnp.linspace(25.0, 60.0, n),), ()
    if name in ("care", "care-inline"):
        x = jnp.stack([jnp.linspace(-2.0, 2.0, n), jnp.linspace(30.0, 70.0, n)], axis=1)
        shared = name == "care"
        return partial(project, engine="jax", shared=shared, combined=True), (x,), ()
    x, prior, tables = inputs(n)
    if name in ("disability", "disability-plain"):
        mode = "public-prepared" if name == "disability" else "public"
        solve = partial(value, mode, "jax", shared=True)
        return solve, (x, prior), (tables,)
    if name in ("trees", "trees-plain"):
        solve = partial(
            valuation,
            count=8,
            combined=True,
            engine="jax",
            prepared=name == "trees",
            form="pointwise",
        )
        rows = jnp.asarray(np.random.default_rng(42).uniform(0, 3, (n, 2)), x.dtype)
        return solve, (rows, prior), (jnp.asarray(0.5, x.dtype),)
    raise ValueError(name)


def blocked(solve, width, policies, shared):
    n = policies[0].shape[0]

    def split(x):
        padding = ((0, -n % width),) + ((0, 0),) * (x.ndim - 1)
        return jnp.pad(x, padding, mode="edge").reshape(-1, width, *x.shape[1:])

    results = jax.lax.map(
        lambda rows: solve(*rows, *shared), jax.tree.map(split, policies)
    )

    def join(x):
        # These workloads return scalar terminal payments and time-major histories.
        if x.ndim == 2:
            return x.reshape(-1)[:n]
        return x.swapaxes(0, 1).reshape(x.shape[1], -1, *x.shape[3:])[:, :n]

    return jax.tree.map(join, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ["marginal", "care", "trees", "disability"]
    # Unprepared and inline counterparts of the defaults, for the M5 core sweep.
    others = ["care-inline", "trees-plain", "disability-plain"]
    parser.add_argument("--workloads", nargs="+", choices=names + others, default=names)
    parser.add_argument("--batches", nargs="+", type=int, default=[1025, 8192])
    parser.add_argument("--blocks", nargs="+", type=int, default=[128, 512, 2048])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        parser.error("set JAX_PLATFORMS=cpu")
    if min(*args.blocks, *args.batches, args.repeats) < 1:
        parser.error("sizes and repeat count must be positive")
    env = environment()
    for path in ["tests/tree_workload.py", "tests/data/trees.json"]:
        env["source_sha256"][path] = hashlib.sha256(
            (ROOT / path).read_bytes()
        ).hexdigest()
    if hasattr(os, "sched_getaffinity"):
        env["affinity"] = sorted(os.sched_getaffinity(0))
    print(json.dumps(dict(environment=env, options=vars(args))), flush=True)
    for n in args.batches:
        for name in args.workloads:
            solve, policies, shared = workload(name, n)
            variants = {"full": lambda p, s: solve(*p, *s)}
            for width in args.blocks:
                if width < n:
                    variants[str(width)] = partial(blocked, solve, width)
            result = compare(variants, (policies, shared), n, args.repeats)
            print(json.dumps(dict(workload=name, **result)), flush=True)


if __name__ == "__main__":
    main()

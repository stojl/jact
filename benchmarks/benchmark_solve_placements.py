"""Compare complete placements on two batches, one process per comparison."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.compare_solvers import environment  # noqa: E402
from tests.compiler_workloads import program, valuation  # noqa: E402


def compare(name, engine, rows, peak_only=None):
    score, w = program(name)
    rng = np.random.default_rng(42)
    x, held = jnp.asarray(rng.uniform(0, 3, (2, rows, 3)), jnp.float32)
    batches = jax.block_until_ready(
        {
            "tune": (x, x[:, 2], w),
            "held": (held, held[:, 2], w + 0.001),
        }
    )
    if peak_only:
        fn, _ = valuation(score, engine, peak_only, x, w)
        exe = jax.jit(fn).lower(*batches["tune"]).compile()
        for args in batches.values():
            jax.block_until_ready(exe(*args))
        return (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    reference, _ = valuation(score, "jax", "ordinary", x, w)
    expected = [jax.device_get(jax.jit(reference)(*args)) for args in batches.values()]
    plans = {}
    rejected = {}
    exes = {}
    for option in ("ordinary", "jax", "pallas", "split", "tile"):
        start = time.perf_counter()
        try:
            fn, info = valuation(score, engine, option, x, w)
            exe = jax.jit(fn).lower(*batches["tune"]).compile()
        except NotImplementedError as exc:
            rejected[option] = str(exc)
            continue
        compile_s = time.perf_counter() - start
        errors = []
        for args, ref in zip(batches.values(), expected, strict=True):
            start = time.perf_counter()
            result = jax.block_until_ready(exe(*args))
            if not errors:
                cold_ms = 1000 * (time.perf_counter() - start)
            for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(ref), strict=True):
                np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-6)
                errors.append(float(np.max(np.abs(np.asarray(a) - b))))
        plans[option] = dict(
            placement=info,
            compile_s=compile_s,
            cold_ms=cold_ms,
            scratch_bytes=exe.memory_analysis().temp_size_in_bytes,
            max_abs_errors=errors,
        )
        exes[option] = exe
    winners = {}
    order = list(plans)
    for batch, args in batches.items():
        for _ in range(12):
            for option in order:
                start = time.perf_counter()
                jax.block_until_ready(exes[option](*args))
                plans[option].setdefault(batch + "_ms", []).append(
                    1000 * (time.perf_counter() - start)
                )
            order = order[1:] + order[:1]
        medians = {k: float(np.median(p[batch + "_ms"])) for k, p in plans.items()}
        winners[batch] = min(medians, key=medians.__getitem__)
    for option in plans:
        plans[option]["peak_bytes"] = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "--case",
                    name,
                    "--engine",
                    engine,
                    "--rows",
                    str(rows),
                    "--peak-only",
                    option,
                ]
            )
        )
    return dict(
        case=name,
        engine=engine,
        rows=rows,
        plans=plans,
        unsupported=rejected,
        selected=winners["tune"],
        best=winners["held"],
        selected_over_best=medians[winners["tune"]] / min(medians.values()),
        comparison_peak_bytes=(jax.devices()[0].memory_stats() or {}).get(
            "peak_bytes_in_use"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1025)
    parser.add_argument("--case")
    parser.add_argument("--engine", choices=("jax", "pallas"))
    parser.add_argument("--peak-only")
    args = parser.parse_args()
    if args.case and args.engine:
        print(json.dumps(compare(args.case, args.engine, args.rows, args.peak_only)))
    else:
        env = environment()
        env["workload_sha256"] = hashlib.sha256(
            (ROOT / "tests/compiler_workloads.py").read_bytes()
        ).hexdigest()
        print(json.dumps(dict(environment=env)), flush=True)
        for name in ("network", "glm", "nested", "joint"):
            for engine in ("jax", "pallas"):
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--case",
                        name,
                        "--engine",
                        engine,
                        "--rows",
                        str(args.rows),
                    ],
                    check=True,
                )

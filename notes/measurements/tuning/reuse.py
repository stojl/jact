"""Price whole-plan tuning against preselected candidates over many batches.

Each fresh process builds one ``compile_plan`` for a workload and engine
from ``tune.py``, with the persistent compilation cache disabled:

- ``tune``: ``tune=True`` compiles every candidate, and the first batch
  checks and times them before keeping the fastest.
- a candidate name: the same plan with only that candidate, chosen ahead.

It times plan construction (tracing and cold compilation), the first batch
(including selection when tuning) and ten warm batches of held-out policies
through ``plan.run``. The total for ``N`` batches is estimated as
construction + first + (N − 1) × warm median. Python startup, device
initialization and input creation are excluded.

    PYTHONPATH=src python notes/measurements/tuning/reuse.py > reuse.jsonl
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("tune", "ordinary", "prepared-jax-rule", "prepared-pallas-rule")
WARM = 10


def measure(name, engine, mode):
    import jax
    import jax.numpy as jnp
    import tune

    from jact import _compiled
    from jact.experimental import InputSchema, Shared, compile_plan

    model, initial, policy, shared, request = tune.WORKLOADS[name](0)
    _, held_initial, held_policy, held_shared, _ = tune.WORKLOADS[name](1)
    schema = InputSchema.of(
        initial_states=("active", "disabled"),
        **policy,
        **{k: Shared(v) for k, v in shared.items()},
    )
    jax.block_until_ready((policy, shared, held_policy, held_shared))
    candidates = _compiled.TUNED_CANDIDATES if mode == "tune" else (mode,)
    start = time.perf_counter()
    with patch.object(_compiled, "TUNED_CANDIDATES", candidates):
        plan = compile_plan(
            model,
            schema,
            horizon=30,
            steps_per_unit=12,
            record_every=12,
            batch_size=tune.N,
            engine=engine,
            dtype=jnp.float32,
            tune=True,
            **request,
        )
    construct = time.perf_counter() - start
    start = time.perf_counter()
    first = plan.run(initial, **policy, **shared)
    jax.block_until_ready((first.result, first.sums, first.totals))
    first_s = time.perf_counter() - start
    warm = []
    result = first
    for _ in range(WARM):
        start = time.perf_counter()
        result = plan.run(held_initial, **held_policy, **held_shared)
        jax.block_until_ready((result.result, result.sums, result.totals))
        warm.append((time.perf_counter() - start) * 1e3)
    return dict(
        workload=name,
        engine=engine,
        mode=mode,
        selected=plan.selected,
        compilations=plan.compilations,
        construct_s=construct,
        first_s=first_s,
        warm_median_ms=float(np.median(warm)),
        warm_ms=warm,
        tuning=plan.tuning,
        totals=jax.tree.map(lambda v: np.asarray(v).tolist(), result.totals or {}),
    )


def sweep():
    sys.path[:0] = [str(HERE), str(HERE.parents[2] / "benchmarks")]
    from compare_solvers import environment

    print(json.dumps(dict(environment=environment())), flush=True)
    for name in sys.argv[1:] or ("income_protection", "disability", "trees"):
        for engine in ("jax", "pallas"):
            for mode in MODES:
                done = subprocess.run(
                    [sys.executable, __file__, name, engine, mode],
                    env=dict(os.environ, JAX_ENABLE_COMPILATION_CACHE="0"),
                    capture_output=True,
                    text=True,
                )
                if done.returncode:
                    reason = done.stderr.strip().splitlines()[-1][:300]
                    row = dict(workload=name, engine=engine, mode=mode, failure=reason)
                else:
                    row = json.loads(done.stdout.strip().splitlines()[-1])
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        sys.path[:0] = [str(HERE)]
        print(json.dumps(measure(*sys.argv[1:])), flush=True)
    else:
        sweep()

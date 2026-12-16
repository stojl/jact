"""Measure single-cut JAX plans on a grid, including a held-out batch."""

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jact  # noqa: E402
from benchmarks.compare_solvers import environment  # noqa: E402
from jact._physical import local_placements  # noqa: E402
from jact._pointwise import Expressions  # noqa: E402
from jact.experimental import InputSchema, Shared, compile_plan, pointwise  # noqa: E402
from tests.compiler_workloads import program  # noqa: E402


def compare(name, rows=1025, cells=360):
    score, w = program(name)
    x = jnp.asarray(np.random.default_rng(42).uniform(0, 3, (rows, 3)), jnp.float32)
    d = (jnp.arange(cells, dtype=x.dtype)[None, :] + 0.5) / 12
    ir = Expressions.trace({"rate": score}, x, w)
    analysis = ir.analysis()
    plans = local_placements(
        analysis, "rate", rows, cells, shared_grid=True, blocks=(0, 256)
    )
    args = jax.block_until_ready((jnp.float32(0.5), d, x, w))
    held = jax.block_until_ready((jnp.float32(1.5), d, x + 0.125, w + 0.001))
    records = []
    executables = []
    for plan in plans:
        fn = ir.at_step("rate", cut=plan.cut, block=plan.block)
        start = time.perf_counter()
        exe = jax.jit(fn).lower(*args).compile()
        elapsed = time.perf_counter() - start
        cost = exe.cost_analysis() or {}
        record = plan._asdict()
        if plan.cut is not None:
            a = analysis[plan.cut]
            record.update(
                cut=a.index,
                primitive=a.primitive,
                axes=sorted(a.dependencies),
                shape=a.shape,
            )
        record.update(
            compile_s=elapsed,
            scratch_bytes=exe.memory_analysis().temp_size_in_bytes,
            xla={
                k: cost.get(k) for k in ("flops", "transcendentals", "bytes accessed")
            },
        )
        records.append(record)
        executables.append(exe)
    winners = []
    for batch, inputs in (("tune", args), ("held", held)):
        reference = executables[0](*inputs)
        for exe in executables:
            np.testing.assert_allclose(exe(*inputs), reference, rtol=2e-5, atol=2e-6)
        order = list(range(len(plans)))
        for _ in range(11):
            for i in order:
                start = time.perf_counter()
                jax.block_until_ready(executables[i](*inputs))
                records[i].setdefault(batch + "_ms", []).append(
                    (time.perf_counter() - start) * 1000
                )
            order = order[1:] + order[:1]
        medians = [float(np.median(r[batch + "_ms"])) for r in records]
        winners.append(int(np.argmin(medians)))
    return dict(
        case=name,
        rows=rows,
        cells=cells,
        selected=winners[0],
        best=winners[1],
        selected_over_best=medians[winners[0]] / min(medians),
        plans=records,
    )


def solve_comparison(record):
    """Apply the step winner in a full solve against both whole-plan rules."""
    rows = record["rows"]
    name = record["case"]
    score, w = program(name)
    x = jnp.asarray(np.random.default_rng(42).uniform(0, 3, (rows, 3)), jnp.float32)
    ir = Expressions.trace({"rate": score}, x, w)
    selected = record["plans"][record["selected"]]
    cut = selected["cut"]
    var = None
    if cut is not None:
        (a,) = [c for c in ir.analysis().candidates() if c.index == cut]
        assert (
            a.primitive == selected["primitive"]
            and sorted(a.dependencies) == selected["axes"]
        )
        var = a.var
    evaluate = ir.at_step("rate", cut=var, block=selected["block"])

    def local(t, d, *, features, tables):
        return 0.1 * jnp.exp(evaluate(t, d, features, tables))

    @pointwise
    def original(t, d, *, features, tables):
        return 0.1 * jnp.exp(score(t, d, features, tables))

    schema = InputSchema.of(initial_states=("a",), features=x, tables=Shared(w))

    def build(rate, tune):
        model = jact.Model(
            states=("a", "b"),
            transitions={("a", "b"): rate, ("b", "a"): pointwise(lambda t, d: 0.2)},
        )
        space = model.state_space
        flows = space.cashflows(
            {"benefit": jact.cashflows.StateRate({"b": pointwise(lambda t, d: 1.0)})}
        )
        plan = compile_plan(
            model,
            schema,
            horizon=30,
            steps_per_unit=12,
            record_every=12,
            batch_size=rows,
            engine="jax",
            dtype=jnp.float32,
            tune=tune,
            cashflows=flows,
            cashflow_views={
                "pv": jact.cashflows.Total(
                    terminal=True, weight=pointwise(lambda t: jnp.exp(-0.03 * t))
                )
            },
        )
        return plan, space

    baseline, space = build(original, True)
    executables = dict(baseline._candidates)
    if len(executables) != 3:
        raise RuntimeError(baseline.tuning)

    def initial(x):
        return space.initial_distribution({"a": {"mass": 1.0, "duration": x[:, 2]}})

    baseline.run(initial(x), features=x, tables=w)
    start = time.perf_counter()
    trial, _ = build(local, False)
    compile_s = time.perf_counter() - start
    executables["local"] = trial._executable
    held = x + 0.125
    args, _ = next(
        baseline._batches(initial(held), dict(features=held, tables=w + 0.001))
    )
    expected = jax.tree.leaves(executables["ordinary"](*args))
    samples = {k: [] for k in executables}
    for exe in executables.values():
        for actual, ref in zip(jax.tree.leaves(exe(*args)), expected, strict=True):
            np.testing.assert_allclose(actual, ref, rtol=3e-5, atol=3e-6)
    order = list(executables)
    for _ in range(8):
        for key in order:
            start = time.perf_counter()
            jax.block_until_ready(executables[key](*args))
            samples[key].append((time.perf_counter() - start) * 1000)
        order = order[1:] + order[:1]
    return dict(
        case=name,
        rows=rows,
        local_cut=cut,
        block=selected["block"],
        local_compile_s=compile_s,
        selected=baseline.selected,
        tuning=baseline.tuning,
        held_ms=samples,
        scratch_bytes={
            k: v.memory_analysis().temp_size_in_bytes for k, v in executables.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solve", type=Path, help="Use local selections from a previous run"
    )
    options = parser.parse_args()
    print(json.dumps(dict(environment=environment())), flush=True)
    if options.solve:
        with options.solve.open() as stream:
            records = map(json.loads, stream)
            if next(records)["environment"]["device"] != jax.devices()[0].device_kind:
                raise ValueError("Local timings came from a different device.")
            for record in records:
                print(json.dumps(solve_comparison(record)), flush=True)
    else:
        for name in ("glm", "network", "nested", "joint"):
            print(json.dumps(compare(name)), flush=True)

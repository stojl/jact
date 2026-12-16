"""Measured placement selection (M3) on held-out batches.

For each workload and engine, ``compile_plan(..., tune=True)`` compiles the
candidates (no preparation, preparation under the JAX rule and under the
Pallas rule), checks them against the reference on a tuning batch, times
them and keeps the fastest. Every candidate is then timed again on a
held-out batch of different policies, interleaved and synchronized, to
compare the selection with the best measured candidate.

    PYTHONPATH=src python notes/measurements/tuning/tune.py > results.jsonl
"""

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

from benchmark_disability import COMPRESSED, Tables, inputs, rates  # noqa: E402
from compare_solvers import environment  # noqa: E402

import jact  # noqa: E402
from jact.experimental import InputSchema, Shared, compile_plan, pointwise  # noqa: E402
from tests import product_workload as product  # noqa: E402
from tests import tree_ensemble  # noqa: E402

N = 8192


def income_protection(seed):
    members = product.portfolio(N, seed=seed)
    model, flows = product.pointwise_model()
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 1.0 - members["claim_share"], "duration": 0.0},
            "disabled": {
                "mass": members["claim_share"],
                "duration": members["claim_duration"],
            },
        },
        normalise=False,
    )
    data = {
        k: v for k, v in members.items() if k not in ("claim_duration", "claim_share")
    }
    discount = pointwise(lambda t: jnp.exp(-0.025 * t))
    request = dict(
        cashflows=flows,
        cashflow_views={"pv": jact.cashflows.Raw(weight=discount, terminal=True)},
    )
    return model, initial, data, {"rates": product.tables()}, request


def disability(seed):
    x, p, tables = inputs(2 * N)
    rows = slice(0, N) if seed == 0 else slice(N, 2 * N)
    x, p = x[rows], p[rows]
    bound = rates("public", x, p, tables, True, COMPRESSED, None)
    model = jact.Model(
        states=("active", "disabled", "dead"),
        transitions={
            ("active", "disabled"): bound["onset"],
            ("active", "dead"): pointwise(lambda t, d: 0.005 * jnp.exp(0.055 * t)),
            ("disabled", "active"): bound["recovery"],
            ("disabled", "dead"): bound["mortality"],
        },
    )
    model = DISABILITY.setdefault("model", model)
    space = model.state_space
    initial = space.initial_distribution(
        {
            "active": {"mass": 0.8, "duration": 0.0},
            "disabled": {"mass": 0.2, "duration": p},
        }
    )
    flows = DISABILITY.setdefault(
        "flows",
        space.cashflows(
            {"income": jact.cashflows.StateRate({"disabled": bound["income"]})}
        ),
    )
    discount = pointwise(lambda t: jnp.exp(-0.03 * t))
    request = dict(
        cashflows=flows,
        cashflow_views={"pv": jact.cashflows.Total(weight=discount, terminal=True)},
        intensity_duration_limit=COMPRESSED[0],
        payment_duration_limit=COMPRESSED[1],
        probability_duration_limit=COMPRESSED[2],
    )
    return model, initial, {"features": x}, {"tables": Tables(*tables)}, request


DISABILITY: dict = {}
TREES: dict = {}


def trees(seed):
    count = 32
    if "model" not in TREES:
        trees_, _ = tree_ensemble.ensemble(count)
        predict = tree_ensemble.predictor(trees_, False)
        rate = pointwise(
            lambda t, d, *, features, leaves: (
                0.5 * jnp.exp(predict(t, d, features, leaves))
            )
        )
        TREES["model"] = jact.Model(
            states=("active", "disabled", "dead"),
            transitions={
                ("active", "disabled"): pointwise(lambda t, d: 0.25),
                ("disabled", "active"): rate,
                ("disabled", "dead"): pointwise(lambda t, d: 0.03),
            },
        )
    model = TREES["model"]
    x, prior = tree_ensemble.portfolio(N)
    if seed:
        x, prior = x + 0.013, prior + 0.007
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 0.4, "duration": 0.0},
            "disabled": {"mass": 0.6, "duration": prior},
        }
    )
    return (
        model,
        initial,
        {"features": x},
        {"leaves": tree_ensemble.leaf_values(count)},
        {},
    )


WORKLOADS = {
    "income_protection": income_protection,
    "disability": disability,
    "trees": trees,
}


def run(name, engine):
    model, initial, policy, shared, request = WORKLOADS[name](0)
    schema = InputSchema.of(
        initial_states=("active", "disabled"),
        **policy,
        **{k: Shared(v) for k, v in shared.items()},
    )
    plan = compile_plan(
        model,
        schema,
        horizon=30,
        steps_per_unit=12,
        record_every=12,
        batch_size=N,
        engine=engine,
        dtype=jnp.float32,
        tune=True,
        **request,
    )
    candidates = dict(plan._candidates)
    plan.run(initial, **policy, **shared)
    _, held_initial, held_policy, held_shared, _ = WORKLOADS[name](1)
    arguments, _ = next(plan._batches(held_initial, {**held_policy, **held_shared}))
    samples = {k: [] for k in candidates}
    required = {"prepared-jax-rule", "prepared-pallas-rule"}
    if engine == "jax" or name == "trees":
        required.add("ordinary")
    if not required.issubset(candidates) or any(
        r["candidate"] in candidates
        and (r["status"] == "rejected" or not r["max_scaled_error"] <= 1e-4)
        for r in plan.tuning
    ):
        raise RuntimeError(plan.tuning)
    baseline = "ordinary" if "ordinary" in candidates else "prepared-jax-rule"
    reference = jax.tree.leaves(candidates[baseline](*arguments))
    errors = {}
    for key, exe in candidates.items():
        actual = jax.tree.leaves(jax.block_until_ready(exe(*arguments)))
        errors[key] = float(
            np.max(
                [
                    float(jnp.max(jnp.abs(a - b)) / (1 + jnp.max(jnp.abs(a))))
                    for a, b in zip(reference, actual, strict=True)
                ]
            )
        )
        if not errors[key] <= 1e-4:
            raise ValueError((key, errors[key]))
    names = list(candidates)
    for i in range(10):
        for k in names[i % len(names) :] + names[: i % len(names)]:
            start = time.perf_counter()
            jax.block_until_ready(candidates[k](*arguments))
            samples[k].append((time.perf_counter() - start) * 1e3)
    held = {k: float(np.median(v)) for k, v in samples.items()}
    best = min(held, key=held.__getitem__)
    return dict(
        workload=name,
        engine=engine,
        policies=N,
        selected=plan.selected,
        best_held_out=best,
        selected_over_best=held[plan.selected] / held[best],
        tuning=plan.tuning,
        held_out_max_scaled_error=errors,
        peak_bytes=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
        scratch_bytes={
            k: exe.memory_analysis().temp_size_in_bytes for k, exe in candidates.items()
        },
        held_out_median_ms=held,
        held_out_samples_ms=samples,
    )


if __name__ == "__main__":
    print(json.dumps(dict(environment=environment())), flush=True)
    engines = ["jax"] + (["pallas"] if jax.default_backend() == "gpu" else [])
    for name in WORKLOADS:
        for engine in engines:
            print(json.dumps(run(name, engine)), flush=True)

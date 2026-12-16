"""Compare pointwise and hand-broadcast models before any new optimization.

Every workload is run in both forms on ordinary JAX, automatically prepared
JAX and forced Pallas where the engine supports it. The first variant of
each comparison is the numerical oracle. Compilation is reported separately
from warm execution.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import compare, environment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_disability import (  # noqa: E402
    COMPRESSED,
    FULL,
    inputs,
    value,
)
from benchmarks.benchmark_query_scale import project  # noqa: E402
from tests import product_workload as product  # noqa: E402
from tests.tree_workload import valuation  # noqa: E402


def disability(batch, gpu, *, shared, limits):
    def run(mode, engine="jax"):
        return partial(value, mode, engine, shared=shared, limits=limits)

    functions = {
        "array-jax": run("ordinary"),
        "pointwise-jax": run("public"),
        "array-automatic-jax": run("automatic"),
        "pointwise-automatic-jax": run("public-automatic"),
        # Prepared inside the solve from the public model, without hand wiring.
        "pointwise-prepared-jax": run("public-prepared"),
    }
    if gpu:
        functions["array-automatic-pallas"] = run("automatic", "pallas")
        functions["pointwise-automatic-pallas"] = run("public-automatic", "pallas")
        functions["pointwise-prepared-pallas"] = run("public-prepared", "pallas")
    return functions, inputs(batch), None


def care(batch, gpu):
    x = jnp.stack(
        [jnp.linspace(-2.0, 2.0, batch), jnp.linspace(30.0, 70.0, batch)], axis=1
    )

    def run(form, shared, engine="jax"):
        return partial(project, engine=engine, shared=shared, combined=False, form=form)

    functions = {
        "array-jax": run("array", False),
        "pointwise-jax": run("pointwise", False),
        "array-fields-jax": run("array", True),
        "pointwise-fields-jax": run("pointwise", True),
    }
    if gpu:
        functions["array-fields-pallas"] = run("array", True, "pallas")
        functions["pointwise-fields-pallas"] = run("pointwise", True, "pallas")
    return functions, (x,), 1.0


def trees(batch, gpu):
    x, prior, _ = inputs(batch)
    scale = jnp.asarray(0.5, x.dtype)

    def run(form, prepared, engine="jax"):
        return partial(
            valuation,
            count=8,
            combined=True,
            engine=engine,
            prepared=prepared,
            form=form,
        )

    functions = {
        "array-jax": run("array", False),
        "pointwise-jax": run("pointwise", False),
        "array-automatic-jax": run("array", True),
        "pointwise-automatic-jax": run("pointwise", True),
    }
    if gpu:
        functions["array-automatic-pallas"] = run("array", True, "pallas")
        functions["pointwise-automatic-pallas"] = run("pointwise", True, "pallas")
    return functions, (x, prior, scale), None


def income_protection(batch, gpu):
    members = product.portfolio(batch, jnp.result_type(float))

    def run(form, engine=None, prepare=False):
        return lambda members: product.solve(
            form, members, horizon=30, engine=engine, prepare=prepare
        )

    # Interpolated shared tables do not lower to Pallas inside the loop;
    # preparation moves them out, so only the prepared form runs on Pallas.
    functions = {
        "array-jax": run("array"),
        "pointwise-jax": run("pointwise"),
        "pointwise-prepared-jax": run("pointwise", "jax", True),
    }
    if gpu:
        functions["pointwise-prepared-pallas"] = run("pointwise", "pallas", True)
    return functions, (members,), None


# Cashflow leaves reach thousands and cancel to near zero in some states;
# Pallas float32 arithmetic then differs by up to ~1e-5 absolute there.
TOLERANCE = {"income_protection": 2e-5}


WORKLOADS = {
    "disability": partial(disability, shared=False, limits=FULL),
    "shared": partial(disability, shared=True, limits=FULL),
    "limited": partial(disability, shared=True, limits=COMPRESSED),
    "care": care,
    "trees": trees,
    "income_protection": income_protection,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1025, 8192])
    parser.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    gpu = jax.default_backend() == "gpu"
    print(json.dumps(dict(environment=environment())), flush=True)
    for batch in args.batches:
        for name in args.workloads:
            functions, data, mass = WORKLOADS[name](batch, gpu)
            result = compare(
                functions,
                data,
                batch,
                args.repeats,
                mass=mass,
                atol=TOLERANCE.get(name, 1e-6),
            )
            variants: dict = result["variants"]  # type: ignore[assignment]
            for label, stats in variants.items():
                if label.endswith("pallas") and not stats["triton_calls"]:
                    raise AssertionError(f"{label} has no Triton calls")
                samples = stats["samples_ms"]
                stats.update(
                    min_ms=float(np.min(samples)), max_ms=float(np.max(samples))
                )
            print(json.dumps(dict(workload=name, **result)), flush=True)


if __name__ == "__main__":
    main()

"""Attribute the ordinary-JAX gap between pointwise and array disability models.

Compares the array form, the pointwise form with shared tables and the
pointwise form closing over the tables (as the array form does), first with
``jnp.interp``'s default scan-based search and then with the loop-free
``compare_all`` search for both forms. Prints one JSON line per search.

    PYTHONPATH=src:benchmarks:. python notes/measurements/pointwise/interp_gap.py
"""

import functools
import json
import sys
import time

import jax
import numpy as np
from compare_solvers import environment
from jax._src.numpy import lax_numpy

import benchmarks.benchmark_disability as bd
from jact.experimental import pointwise

BATCH = 8192
REPEATS = 15
SEARCH = lax_numpy.searchsorted


def closure(x, prior, tables):
    """Pointwise recovery that closes over the tables instead of binding them."""
    rate = pointwise(lambda t, d, *, features: bd.recovery(t, d, features, tables))
    rates, public = bd.rates, bd.public
    bd.rates = lambda *_, **__: {"recovery": rate}
    try:
        return bd.value("public", "jax", x, prior, tables)
    finally:
        bd.rates, bd.public = rates, public


def measure(method):
    lax_numpy.searchsorted = functools.partial(SEARCH, method=method)
    jax.clear_caches()  # jnp.interp is traced once and cached
    try:
        args = bd.inputs(BATCH)
        variants = {
            "array": functools.partial(bd.value, "ordinary", "jax"),
            "pointwise-shared": functools.partial(bd.value, "public", "jax"),
            "pointwise-closure": closure,
        }
        compiled = {k: jax.jit(f).lower(*args).compile() for k, f in variants.items()}
        reference = compiled["array"](*args).cashflows["pv"]
        errors = {
            k: float(abs(c(*args).cashflows["pv"] - reference).max())
            for k, c in compiled.items()
        }
        for c in compiled.values():
            for _ in range(3):
                jax.block_until_ready(c(*args))
        samples = {k: [] for k in compiled}
        for _ in range(REPEATS):
            for k, c in compiled.items():
                start = time.perf_counter()
                jax.block_until_ready(c(*args))
                samples[k].append((time.perf_counter() - start) * 1000)
    finally:
        lax_numpy.searchsorted = SEARCH
    return dict(
        search=method,
        batch=BATCH,
        pv_error=errors,
        median_ms={k: float(np.median(v)) for k, v in samples.items()},
        min_ms={k: float(np.min(v)) for k, v in samples.items()},
        max_ms={k: float(np.max(v)) for k, v in samples.items()},
        samples_ms=samples,
    )


def main():
    print(json.dumps(dict(environment=environment())), flush=True)
    for method in sys.argv[1:] or ("scan", "compare_all"):
        print(json.dumps(measure(method)), flush=True)


if __name__ == "__main__":
    main()

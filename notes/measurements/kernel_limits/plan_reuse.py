"""Price cold compilation, a five-round search and held-out repeated solves.

Start a fresh process for each workload and repetition. Keep the candidate
set small and compare the search with preselecting any member of that set.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
from benchmark_kernel_limits import tree_cases
from compare_solvers import check, environment
from payment_projection import cases
from stage_validation import case

BATCH = 8192
VALIDATION_CALLS = 16


def workload(name):
    if name == "trees":
        functions, args, updated, _ = tree_cases(
            160, BATCH, "float32", distinct=False, reassociate=True
        )
        return functions, args, updated
    if name == "joint":
        functions, args, _ = case("joint", BATCH)
    else:
        functions, args = cases(BATCH, ("1124",))
        # Compare one grouped solve to the projection. The full factorial
        # comparison lives in payment_projection.py.
        functions = {
            k: functions[k] for k in ("jax", "pallas-18-1124", "pallas-projected")
        }
    return functions, args, (args[0] + 0.25,)


def elapsed(start):
    return (perf_counter() - start) * 1000


def measure(name, reverse):
    functions, args, updated = workload(name)
    jax.block_until_ready((args, updated))
    names = list(functions)
    if reverse:
        names[1:] = reversed(names[1:])
    compiled, stats, failures = {}, {}, {}
    tolerance = dict(mass=1.0, atol=1e-6) if name == "trees" else dict(atol=1e-4)
    start = perf_counter()
    for label in names:
        before = perf_counter()
        try:
            run = jax.jit(functions[label]).lower(*args).compile()
        except ValueError as exc:
            if "tracing budget" not in str(exc):
                raise
            failures[label] = dict(ms=elapsed(before), reason=str(exc))
            continue
        compile_ms = elapsed(before)
        before = perf_counter()
        output = jax.block_until_ready(run(*args))
        first_ms = elapsed(before)
        actual = jax.device_get(output)
        if label == "jax":
            expected = actual
        errors = check(expected, actual, **tolerance)
        compiled[label] = run
        stats[label] = dict(
            compile_ms=compile_ms,
            first_ms=first_ms,
            max_abs_errors=errors,
            samples_ms=[],
            validation_ms=[],
        )

    order = list(compiled)
    for i in range(5):
        for label in order[i % len(order) :] + order[: i % len(order)]:
            before = perf_counter()
            jax.block_until_ready(compiled[label](*args))
            stats[label]["samples_ms"].append(elapsed(before))
    winner = min(order, key=lambda k: median(stats[k]["samples_ms"]))
    search_ms = elapsed(start)

    # Reuse the executable on changed data. No validation call participates
    # in the estimate, nor does the timed search return a portfolio result.
    for label, run in compiled.items():
        row = stats[label]
        row["temporary_bytes"] = run.memory_analysis().temp_size_in_bytes
        for _ in range(VALIDATION_CALLS):
            before = perf_counter()
            output = jax.block_until_ready(run(*updated))
            row["validation_ms"].append(elapsed(before))
        actual = jax.device_get(output)
        if label == "jax":
            expected = actual
        row["update_errors"] = check(expected, actual, **tolerance)
    return dict(
        case=name,
        batch=BATCH,
        reverse=reverse,
        variants=stats,
        failures=failures,
        winner=winner,
        search_ms=search_ms,
        peak_bytes=jax.devices()[0].memory_stats()["peak_bytes_in_use"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("joint", "trees", "payments"))
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if jax.config.jax_enable_compilation_cache or jax.default_backend() != "gpu":
        raise RuntimeError("Run on CUDA with JAX_ENABLE_COMPILATION_CACHE=0")
    info = environment()
    paths = [
        Path(__file__).with_name(f"{module}.py")
        for module in (
            "plan_reuse",
            "stage_validation",
            "payment_blocks",
            "payment_projection",
            "stage_warps",
        )
    ]
    for path in [*paths, Path("tests/tree_ensemble.py"), Path("tests/data/trees.json")]:
        info["source_sha256"][
            str(path.relative_to(Path.cwd()) if path.is_absolute() else path)
        ] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["compilation_cache"] = jax.config.jax_enable_compilation_cache
    print(json.dumps(info), flush=True)
    print(json.dumps(measure(args.case, args.reverse)), flush=True)

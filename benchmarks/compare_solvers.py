"""Synchronized, correctness-first comparisons of solves, reductions and gradients."""

import hashlib
import os
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

import jax
import jaxlib
import numpy as np


def check(expected, actual, mass=None, atol=1e-6):
    """Check arbitrary numerical trees, including ModelResult static state order.

    Supply mass for state probabilities, marginal components and Full. Other
    reducers may omit components of occupancy or return a custom structure.
    """
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    errors = []
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.dtype.kind in "biu" or a.dtype == jax.dtypes.float0:
            np.testing.assert_array_equal(b, a)
            errors.append(0.0)
            continue
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=atol)
        errors.append(float(np.max(np.abs(b - a), initial=0)))
    if mass is not None and actual.probability is not None:
        p = actual.probability
        if isinstance(p, dict):
            occupancy = p["density"]
            if occupancy.ndim == 4:
                occupancy = occupancy.sum(-1)
                if "tail" in p:
                    occupancy += p["tail"]["mass"]
            totals = occupancy.sum(-1) + sum(p["point_mass"].values())
        else:
            totals = p.sum(-1)
        np.testing.assert_allclose(
            totals, np.broadcast_to(mass, totals.shape), rtol=0, atol=1e-5
        )
    views = getattr(actual, "cashflows", None)
    if views is not None and {"raw", "kinds", "states", "total", "pv"} <= views.keys():
        for key in ("raw", "kinds", "states"):
            np.testing.assert_allclose(
                sum(views[key].values()), views["total"], atol=1e-6, rtol=3e-5
            )
        np.testing.assert_allclose(
            views["total"].sum(0), views["pv"], atol=1e-6, rtol=3e-5
        )
    return errors


def describe(tree):
    return [dict(shape=x.shape, dtype=str(x.dtype)) for x in jax.tree.leaves(tree)]


def environment():
    device = jax.devices()[0]
    root = Path(__file__).resolve().parents[1]
    sources = {}
    for folder in ("src/jact", "benchmarks"):
        for path in sorted((root / folder).glob("*.py")):
            sources[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    packages = {}
    for package in ("jax-cuda12-plugin", "jax-cuda12-pjrt", "nvidia-cuda-runtime-cu12"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return dict(
        device=device.device_kind,
        platform=device.client.platform_version,
        python=platform.python_version(),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        packages=packages,
        platforms=os.getenv("JAX_PLATFORMS"),
        x64=jax.config.x64_enabled,
        flags={
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "XLA_FLAGS",
                "JAX_PLATFORMS",
                "JAX_ENABLE_X64",
                "CUDA_VISIBLE_DEVICES",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
            )
        },
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()
        if device.platform == "gpu"
        else None,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_sha256=sources,
    )


def compare(
    functions,
    args,
    batch,
    repeats=15,
    mass=None,
    *,
    eager=(),
    transfers=False,
    atol=1e-6,
    failures=None,
    updated_args=None,
):
    """First callable is the oracle. Optionally time a separate host round trip.

    ``atol`` is the absolute tolerance of the correctness check, for leaves
    whose scale makes the default meaningless (such as monetary values).
    Pass a dict as ``failures`` to keep benchmarking viable candidates after
    a rejection. The oracle must always succeed. With ``updated_args``, also
    check that the same executable responds to changed operands.
    """
    jax.block_until_ready(args)
    compiled, stats = {}, {}
    expected = updated = None

    def prepare(name, fn):
        nonlocal expected, updated
        # Automatic dispatch deliberately takes the JAX path inside a jit.
        # Measure the public eager call too, with compilation in first_ms.
        triton_calls = trace_ms = lower_ms = backend_ms = ir_bytes = None
        if name in eager:
            run = fn
            cold = None
        else:
            start = time.perf_counter()
            traced = jax.jit(fn).trace(*args)
            traced_at = time.perf_counter()
            lowered = traced.lower()
            lowered_at = time.perf_counter()
            run = lowered.compile()
            compiled_at = time.perf_counter()
            cold = (compiled_at - start) * 1000
            trace_ms = (traced_at - start) * 1000
            lower_ms = (lowered_at - traced_at) * 1000
            backend_ms = (compiled_at - lowered_at) * 1000
            ir = lowered.as_text()
            ir_bytes = len(ir.encode())
            triton_calls = ir.count("stablehlo.custom_call @__gpu$xla.gpu.triton")
            if "pallas" in name and not triton_calls:
                raise AssertionError("Forced Pallas executable has no Triton calls")
        start = time.perf_counter()
        result = jax.block_until_ready(run(*args))
        first = time.perf_counter() - start
        actual = jax.device_get(result)
        if not stats:
            expected = actual
        errors = check(expected, actual, mass, atol)
        memory = run.memory_analysis() if name not in eager else None
        metrics = dict(
            compile_ms=cold,
            trace_ms=trace_ms,
            lower_ms=lower_ms,
            backend_ms=backend_ms,
            stablehlo_bytes=ir_bytes,
            triton_calls=triton_calls,
            first_ms=first * 1000,
            temporary_bytes=getattr(memory, "temp_size_in_bytes", None),
            max_abs_errors=errors,
            samples_ms=[],
        )
        if updated_args is not None:
            after = jax.device_get(run(*updated_args))
            if not stats:
                updated = after
            errors = check(updated, after, mass, atol)
            delta = max(
                float(np.max(np.abs(a - b), initial=0))
                for a, b in zip(
                    jax.tree.leaves(actual), jax.tree.leaves(after), strict=True
                )
            )
            if not delta > 0:
                raise AssertionError("Updated operands had no effect")
            metrics["update"] = dict(change=delta, max_abs_errors=errors)
        return run, metrics

    for name, fn in functions.items():
        try:
            compiled[name], stats[name] = prepare(name, fn)
        except Exception as exc:
            if failures is None or not stats:
                raise
            failures[name] = f"{type(exc).__name__}: {str(exc)[:500]}"

    for round_trip in [False, True] if transfers else [False]:
        host_args = jax.device_get(args) if round_trip else None
        key = "round_trip_ms" if round_trip else "samples_ms"
        for i in range(repeats + 3):
            for name in compiled if i % 2 == 0 else reversed(compiled):
                start = time.perf_counter()
                if round_trip:
                    jax.device_get(compiled[name](*jax.device_put(host_args)))
                else:
                    jax.block_until_ready(compiled[name](*args))
                elapsed = time.perf_counter() - start
                if i >= 3:
                    stats[name].setdefault(key, []).append(elapsed * 1000)
    for result in stats.values():
        median = float(np.median(result["samples_ms"]))
        result.update(
            median_ms=median,
            p95_ms=float(np.percentile(result["samples_ms"], 95)),
            policies_per_second=batch * 1000 / median,
        )
        base = next(iter(stats.values()))
        saving = base["median_ms"] - median
        if transfers:
            result.update(
                round_trip_median_ms=float(np.median(result["round_trip_ms"])),
                round_trip_p95_ms=float(np.percentile(result["round_trip_ms"], 95)),
            )
        extra = (result["compile_ms"] or 0.0) - (base["compile_ms"] or 0.0)
        result.update(
            speedup=base["median_ms"] / median,
            compile_break_even_calls=max(0, int(np.ceil(extra / saving)))
            if saving > 0 and None not in (result["compile_ms"], base["compile_ms"])
            else None,
        )
    return dict(
        batch=batch,
        process_peak_bytes=(jax.devices()[0].memory_stats() or {}).get(
            "peak_bytes_in_use"
        ),
        inputs=describe(args),
        states=getattr(expected, "states", None),
        outputs=describe(expected),
        variants=stats,
    )

"""Synchronized, correctness-first comparisons of ModelResult callables."""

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


def check(expected, actual, mass=None):
    assert expected.states == actual.states
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    errors = []
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=1e-6)
        errors.append(float(np.max(np.abs(b - a), initial=0)))
    if mass is not None and actual.probability is not None:
        np.testing.assert_allclose(actual.probability.sum(-1), mass, rtol=0, atol=1e-5)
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
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        source_sha256=sources,
    )


def compare(
    functions, args, batch, repeats=15, mass=None, *, eager=(), transfers=False
):
    """First callable is the oracle. Optionally time a separate host round trip."""
    jax.block_until_ready(args)
    compiled, stats = {}, {}
    expected = None
    for name, fn in functions.items():
        # Automatic dispatch deliberately takes the JAX path inside a jit.
        # Measure the public eager call too, with compilation in first_ms.
        triton_calls = None
        if name in eager:
            run = compiled[name] = fn
            cold = None
        else:
            start = time.perf_counter()
            lowered = jax.jit(fn).lower(*args)
            run = compiled[name] = lowered.compile()
            cold = (time.perf_counter() - start) * 1000
            triton_calls = lowered.as_text().count(
                "stablehlo.custom_call @__gpu$xla.gpu.triton"
            )
            if name == "pallas" and not triton_calls:
                raise AssertionError("Forced Pallas executable has no Triton calls")
        start = time.perf_counter()
        result = jax.block_until_ready(run(*args))
        first = time.perf_counter() - start
        actual = jax.device_get(result)
        if expected is None:
            expected = actual
        errors = check(expected, actual, mass)
        memory = run.memory_analysis() if name not in eager else None
        stats[name] = dict(
            compile_ms=cold,
            triton_calls=triton_calls,
            first_ms=first * 1000,
            temporary_bytes=getattr(memory, "temp_size_in_bytes", None),
            max_abs_errors=errors,
            samples_ms=[],
        )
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
        extra = (result["compile_ms"] or 0.0) - base["compile_ms"]
        result.update(
            speedup=base["median_ms"] / median,
            compile_break_even_calls=max(0, int(np.ceil(extra / saving)))
            if saving > 0 and result["compile_ms"] is not None
            else None,
        )
    return dict(
        batch=batch,
        process_peak_bytes=(jax.devices()[0].memory_stats() or {}).get(
            "peak_bytes_in_use"
        ),
        inputs=describe(args),
        states=expected.states,
        outputs=describe(expected),
        variants=stats,
    )

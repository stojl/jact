"""Measure single-executable allocator peaks after the paired correctness runs.

Run from the checkout root with the installed CUDA wheel and x64 disabled.
Each child measures a single cold compile and execution before invoking JAX
as a cross-check. The reference cannot affect the recorded peak.
"""

import json
import subprocess
import sys
from pathlib import Path


def measure(profile, scenario, variant):
    sys.path.insert(0, str(Path("benchmarks").resolve()))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from benchmark_gpu import variants
    from compare_solvers import check, environment

    header = environment()
    assert header["device"] == "NVIDIA RTX A4000" and not header["x64"]
    ages = jnp.linspace(35, 75, 8192, dtype=jnp.float32)
    functions = variants(profile, scenario)
    lowered = jax.jit(functions[variant]).lower(ages)
    executable = lowered.compile()
    result = jax.block_until_ready(executable(ages))
    peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"]
    triton = lowered.as_text().count("stablehlo.custom_call @__gpu$xla.gpu.triton")
    assert (triton > 0) == (variant in ("pallas", "prototype"))
    actual = jax.device_get(result)
    reference = jax.device_get(jax.jit(functions["jax"])(ages))
    errors = check(reference, actual, mass=1.0)
    return dict(
        profile=profile,
        scenario=scenario,
        variant=variant,
        batch=ages.size,
        jax=header["jax"],
        revision=header["revision"],
        peak_bytes=peak,
        temporary_bytes=executable.memory_analysis().temp_size_in_bytes,
        triton_calls=triton,
        max_abs_errors=errors,
        max_mass_error=float(np.max(np.abs(actual.probability.sum(-1) - 1))),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(*sys.argv[1:])))
    else:
        for profile in ("disability", "asymmetric"):
            for scenario in ("probability", "combined"):
                for variant in ("jax", "both", "pallas", "prototype"):
                    subprocess.run(
                        [sys.executable, __file__, profile, scenario, variant],
                        check=True,
                    )

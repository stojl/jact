"""Compare two wheels' compiled reducer executables under the same host load.

Run with the current wheel, passing the parent wheel's site-packages path.
Only the parent Jact package is loaded from that directory. Compile both
versions independently before alternating synchronized calls.
"""

import importlib
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path("benchmarks").resolve()))
from compare_solvers import check, environment  # noqa: E402


def compile_case(module, output):
    def capture(functions, args, batch, repeats, mass, **kw):
        compiled = {}
        for name in ("jax", "pallas", "auto"):
            lowered = jax.jit(functions[name]).lower(*args)
            triton = lowered.as_text().count(
                "stablehlo.custom_call @__gpu$xla.gpu.triton"
            )
            assert (triton > 0) == (name == "pallas")
            compiled[name] = lowered.compile()
        return dict(
            args=args,
            mass=mass,
            variants={"auto": {"triton_calls": triton}},
            **compiled,
        )

    module.compare = capture
    return module.measure(65, 65, getattr(module.prob, output)(), 75)


def load_cases(names, parent):
    if parent:
        # The candidate is already compiled. Use a fresh import tree for
        # the parent without replacing any JAX or CUDA dependencies.
        for key in list(sys.modules):
            if (
                key == "jact"
                or key.startswith("jact.")
                or key == "benchmark_gpu_outputs"
            ):
                del sys.modules[key]
        sys.path.insert(0, str(parent))
    module = importlib.import_module("benchmark_gpu_outputs")
    path = Path(module.jact.__file__).resolve()
    assert (parent or Path(sys.prefix).resolve()) in path.parents
    return {name: compile_case(module, name) for name in names}


def compare_cases(candidate, parent, reverse):
    args = candidate["args"]
    check(args, parent["args"])
    functions = dict(
        jax=candidate["jax"], candidate=candidate["pallas"], parent=parent["pallas"]
    )
    reference = jax.device_get(functions["jax"](*args))
    errors = {}
    for name, run in {
        **functions,
        "parent_jax": parent["jax"],
        "auto": candidate["auto"],
        "parent_auto": parent["auto"],
    }.items():
        result = jax.device_get(run(*args))
        # The two wheel imports define distinct ModelResult classes.
        assert result.states == reference.states
        value = type(reference)(result.states, result.probability, result.cashflows)
        errors[name] = check(reference, value, candidate["mass"])
    samples = {name: [] for name in functions}
    for i in range(78):
        order = list(functions)
        if i % 2:
            order.reverse()
        if reverse:
            order = [
                {"candidate": "parent", "parent": "candidate"}.get(k, k) for k in order
            ]
        for name in order:
            start = time.perf_counter_ns()
            jax.block_until_ready(functions[name](*args))
            elapsed = time.perf_counter_ns() - start
            if i >= 3:
                samples[name].append(elapsed / 1000)
    return dict(
        samples_us=samples,
        median_us={k: float(np.median(v)) for k, v in samples.items()},
        p95_us={k: float(np.percentile(v, 95)) for k, v in samples.items()},
        max_abs_errors=errors,
    )


if __name__ == "__main__":
    names = (
        "MarginalComponents",
        "DensityProbability",
        "StateProbability",
        "Density",
        "Tail",
        "Full",
    )
    print(json.dumps(environment()), flush=True)
    current = load_cases(names, None)
    previous = load_cases(names, Path(sys.argv[1]).resolve())
    for name in names:
        stats = compare_cases(current[name], previous[name], int(sys.argv[2]))
        print(json.dumps(dict(output=name, **stats)), flush=True)

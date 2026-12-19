"""Cross batch and horizon on the recurrent profiles used to gate dispatch."""

import json
from itertools import product

import jax
import jax.numpy as jnp
from benchmark_gpu import workload
from compare_solvers import compare, environment

from jact.experimental import pointwise_solver

BATCHES = (256, 1025, 8192)
STEPS = (120, 360, 720)
PROFILES = ("disability", "asymmetric")
LAYOUTS = ("probability", "combined", "terminal")


def measure(batch, steps, profile, scenario):
    model, options, _ = workload(profile, scenario)
    horizon, remainder = divmod(steps, options["steps_per_unit"])
    if remainder:
        raise ValueError("The monthly grid must span whole years")
    options["horizon"] = horizon
    ages = jnp.linspace(35, 75, batch, dtype=jnp.float32)
    forced = pointwise_solver(model, engine="pallas")
    result = compare(
        {
            "jax": lambda age: model.solve(age=age, **options),
            "pallas": lambda age: forced.solve(age=age, **options),
        },
        (ages,),
        batch,
        repeats=10,
        mass=1.0,
    )
    return dict(profile=profile, scenario=scenario, steps=steps, **result)


if __name__ == "__main__":
    if jax.devices()[0].platform != "gpu" or jax.config.x64_enabled:
        raise RuntimeError("Run on CUDA with JAX_ENABLE_X64=0")
    print(json.dumps(environment()), flush=True)
    for case in product(BATCHES, STEPS, PROFILES, LAYOUTS):
        print(json.dumps(measure(*case)), flush=True)

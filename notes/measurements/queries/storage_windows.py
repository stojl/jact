"""Compare window storage with the full duration grid.

A minimum-duration occupancy request needs durations in every observed
state. Before per-state requirements, every state then kept the whole grid.
The JAX reference now keeps the cells below the largest minimum and one
exact overflow cell for the absorbing ``dead`` state and for ``healthy``,
whose rates are proven independent of duration while tracing. The control
forces the grid; ``absorbing`` windows only ``dead``. All run one fused
query on ordinary JAX; the control is the oracle. Gradients
differentiate a weighted total of waiting-period occupancy with respect to
each policy's onset scale. Gradients run at 1,025 policies only: with
monthly snapshots the grid control's reverse mode needs about 13 GB at
8,192 policies, more than one RTX A4000 holds.
"""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment
from occupancy_schedules import MODEL, OPTIONS

from jact import _physical
from jact._queries import Occupancy, prepare_queries
from jact.experimental import pointwise_solver

SCENARIOS = {
    # Monthly snapshots of all mass and mass disabled at least three months.
    "monthly": {"all": Occupancy(), "waiting": Occupancy(minimum_steps=3)},
    # Annual snapshots with three- and twelve-month minimums.
    "annual": {
        "all": Occupancy(every=12),
        "waiting": Occupancy(minimum_steps=3, every=12),
        "year": Occupancy(minimum_steps=12, every=12),
    },
}


@contextmanager
def patched_storage(uniform):
    """Force the grid, or with ``uniform=False`` window only absorbing states."""
    original = _physical.storage

    def storage(plan, **_):
        if uniform:
            return original(plan, windows=False)
        config = original(plan, windows=True)
        return config._replace(allow_uniform_states=False, uniform_window=0)

    _physical.storage = storage
    try:
        yield
    finally:
        _physical.storage = original


def fused(scenario, scale, *, variant="window"):
    plan, inputs, placement = prepare_queries(
        MODEL, **OPTIONS, occupancy=scenario, scale=scale
    )
    solver = pointwise_solver(MODEL, engine="jax")
    if variant == "window":
        return dict(solver._execute(plan, inputs, placement).probability)
    with patched_storage(uniform=variant == "grid"):
        return dict(solver._execute(plan, inputs, placement).probability)


def total(fn):
    def loss(scale):
        leaves = [x[..., 1] for x in jax.tree.leaves(fn(scale))]
        return sum(jnp.sum(x) * (i + 1) for i, x in enumerate(leaves)) / scale.size

    return lambda scale: jax.grad(loss)(scale)


def run(label, scenario, n):
    scale = jnp.linspace(0.5, 1.5, n, dtype=jnp.float32)
    functions = {
        "grid": lambda s: fused(scenario, s, variant="grid"),
        "absorbing": lambda s: fused(scenario, s, variant="absorbing"),
        "window": lambda s: fused(scenario, s),
    }
    forward = compare(functions, (scale,), n, 10)
    gradient = None
    if n <= 1025:
        gradient = compare({k: total(f) for k, f in functions.items()}, (scale,), n, 10)
    plan = prepare_queries(MODEL, **OPTIONS, occupancy=scenario, scale=scale)[0]
    config = _physical.storage(plan, windows=True)
    cells = dict(config.windows)
    return dict(
        scenario=label,
        storage=_physical.state_storage(
            plan, config.empty_density_states, config.marginal_states, config.windows
        ),
        # Continuous carry per policy in cells with the grid and with only
        # absorbing windows. Uniform states, found while tracing, get
        # ``uniform_window`` cells instead of the grid.
        grid_cells=plan.config.width * len(plan.rows),
        absorbing_cells=sum(
            cells.get(i, plan.config.width) for i in range(len(plan.rows))
        ),
        uniform_window=config.uniform_window,
        forward=forward,
        gradient=gradient,
    )


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    sizes = [int(x) for x in sys.argv[1:]] or [1025, 8192]
    for n in sizes:
        for label, scenario in SCENARIOS.items():
            print(json.dumps(run(label, scenario, n)), flush=True)

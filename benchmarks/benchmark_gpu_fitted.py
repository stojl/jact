"""Duration-dependent neural hazard. Compare generated and blocked evaluation.

Only the middle state in this chain needs a density. Compute the network in
the program or materialize twelve times at once and read them back in a
separate Pallas call. This hybrid is a benchmark, outside solver dispatch.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import jact
from compare_solvers import compare, environment
from jact._gpu_compat import pallas_api
from jact.solver import _build_duration_grids, _transfer_factor

STATES = ("a", "b", "c")
YEARS, BLOCK = 30, 12
STEPS = YEARS * BLOCK
DT = 1 / BLOCK
WIDTH = 512
WEIGHTS = np.random.default_rng(42).normal(size=(12, 4)).tolist()


def network(t, d, *, age):
    """Fixed test weights, one hidden layer with 12 tanh units."""
    x = (age[:, None] + t - 55) / 20
    output = sum(w * jnp.tanh(a * x + b * d + bias) for a, b, bias, w in WEIGHTS)
    return 0.1 * jnp.exp(0.1 * output)


def hybrid(ages):
    pl, params = pallas_api()
    n = ages.size
    _, grid = _build_duration_grids(YEARS, STEPS, STEPS, None)
    column = jax.ShapeDtypeStruct((n,), jnp.float32)
    density = jax.ShapeDtypeStruct((n, WIDTH), jnp.float32)

    def advance(rates, start, old, new, snapshot):
        p = pl.program_id(0)
        slots = jnp.arange(WIDTH, dtype=jnp.int32)
        state = (old[0][p, slots], *(ref[p] for ref in old[1:]))

        def step(local, carry):
            cohorts, log_a, c, residual = carry
            i = start[()] + local
            h = DT * rates[local, p, jnp.maximum(i - slots, 0)]
            ha = jnp.float32(0.05 * DT)
            half = 0.5 * DT * rates[local, p, 0]
            entry = jnp.exp(log_a) * float(-np.expm1(-0.05 * DT))
            split = 0.5 * entry * jnp.exp(-half)
            delta = (
                jnp.sum(cohorts * (h * _transfer_factor(h)))
                + entry * half * _transfer_factor(half)
            ) + residual
            total = c + delta
            alive = jnp.maximum(cohorts + cohorts * jnp.expm1(-h), 0.0)
            cohorts = jnp.where(
                slots == i + 1, split, jnp.where(slots == i, alive + split, alive)
            )
            return cohorts, log_a - ha, total, delta - (total - c)

        final = jax.lax.fori_loop(0, BLOCK, step, state)
        new[0][p, slots] = final[0]
        for ref, value in zip(new[1:], final[1:]):
            ref[p] = value
        snapshot[p, 0] = jnp.exp(final[1])
        snapshot[p, 1] = jnp.sum(final[0])
        snapshot[p, 2] = final[2] + final[3]

    def year(state, y):
        times = y.astype(jnp.float32) + jnp.arange(BLOCK) * DT + 0.5 * DT
        rates = jax.vmap(lambda t: network(t, grid, age=ages))(times)
        return pl.pallas_call(
            advance,
            grid=(n,),
            out_shape=(
                (density, column, column, column),
                jax.ShapeDtypeStruct((n, 3), jnp.float32),
            ),
            compiler_params=params(num_warps=1),
        )(rates, y * BLOCK, state)

    initial = (jnp.zeros(density.shape),) + (jnp.zeros(n),) * 3
    _, snapshots = jax.lax.scan(year, initial, jnp.arange(YEARS))
    first = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (1, n, 3))
    return jact.ModelResult(STATES, jnp.concatenate([first, snapshots]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1024, 8192])
    parser.add_argument("--repeats", type=int, default=15)
    options = parser.parse_args()
    model = jact.Model(
        states=STATES,
        transitions={
            ("a", "b"): lambda t, d, **kw: 0.05,
            ("b", "c"): network,
        },
    )
    solver = jact.experimental.pointwise_solver(model, engine="pallas")
    kwargs = dict(initial="a", horizon=YEARS, steps_per_unit=BLOCK, record_every=BLOCK)
    print(json.dumps(environment()), flush=True)
    for n in options.batches:
        result = compare(
            {
                "jax": lambda age: model.solve(age=age, **kwargs),
                "pallas": lambda age: solver.solve(age=age, **kwargs),
                "hybrid": hybrid,
            },
            (jnp.linspace(35, 75, n),),
            n,
            options.repeats,
            1.0,
        )
        print(
            json.dumps(
                dict(
                    profile="network",
                    block=BLOCK,
                    rate_bytes=n * BLOCK * STEPS * 4,
                    **result,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

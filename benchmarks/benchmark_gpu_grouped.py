"""Compare fused and bounded evaluation of a fitted group and a payment.

The private hybrid handles this benchmark's four-state graph. One network
call produces both exit rates and the state rate. A time block materializes
only that many midpoint grids. Policy blocks bound the batch axis too.
The lookahead schedule exposes independent work to XLA. No concurrency is
assumed when interpreting timings.
"""

import argparse
import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from compare_solvers import compare, environment

import jact
from jact import cashflows as cf
from jact._gpu_compat import pallas_api
from jact._planning import _build_duration_grids
from jact.solver import (
    _add_inflow,
    _split_midpoint_inflow,
    _survive_density,
    _transfer_factor,
)

STATES = ("active", "claim", "closed", "out")
YEARS, MONTHS = 30, 12
STEPS = YEARS * MONTHS
DT = 1 / MONTHS
WIDTH = 1 << STEPS.bit_length()
ONSET = 0.05


def workload(hidden):
    rng = np.random.default_rng(42)
    weights = [
        jnp.asarray(rng.normal(0, 0.25, shape), jnp.float32)
        for shape in ((3, hidden), (hidden, 3))
    ]

    @jax.jit
    def predict(t, d, policy):
        x = jnp.stack(
            jnp.broadcast_arrays(
                (policy["age"][:, None] + t - 55) / 20,
                policy["score"][:, None],
                d / 10,
            ),
            axis=-1,
        )
        latent = jnp.tanh(jnp.matmul(x, weights[0], precision="highest"))
        output = jax.nn.softplus(jnp.matmul(latent, weights[1], precision="highest"))
        return {"rates": output[..., :2] * 0.1, "payment": output[..., 2]}

    exits = jact.wrappers.bind_grouped_intensity(
        lambda params, rates: rates,
        {},
        lambda t, d, **kw: kw["prediction"]["rates"],
        output_count=2,
    )
    model = jact.Model(
        states=STATES,
        transitions={("active", "claim"): lambda t, d, **kw: ONSET},
        groups={exits: [("claim", "closed"), ("claim", "out")]},
        derived={"prediction": predict},
    )
    declaration = model.state_space.cashflows(
        {
            "income": cf.StateRate(
                {"claim": lambda t, d, **kw: kw["prediction"]["payment"]}
            )
        }
    )
    kwargs = dict(
        initial="active",
        horizon=YEARS,
        steps_per_unit=MONTHS,
        record_every=MONTHS,
        cashflows=declaration,
    )
    return model, kwargs, predict


def time_blocks(policy, predict, block, lookahead):
    pl, params = pallas_api()
    n = policy["age"].size
    _, grid = _build_duration_grids(YEARS, STEPS, STEPS, None)
    column = jax.ShapeDtypeStruct((n,), jnp.float32)
    density = jax.ShapeDtypeStruct((n, WIDTH), jnp.float32)

    def evaluate(start):
        i = start + jnp.arange(block)
        times = i // MONTHS + (i % MONTHS) * DT + 0.5 * DT
        output = jax.vmap(lambda t: predict(t, grid, policy))(times)
        return output["rates"][..., 0], output["rates"][..., 1], output["payment"]

    def advance(table, start, old, new, snapshot, cashflow):
        p = pl.program_id(0)
        slots = jnp.arange(WIDTH, dtype=jnp.int32)
        state = (old[0][p, slots], *(ref[p] for ref in old[1:]), jnp.float32(0))

        def step(local, carry):
            cohorts, log_a, c, dc, out, dout, amount = carry
            i = start[()] + local
            index = jnp.maximum(i - slots, 0)
            h1, h2, payment = (ref[local, p, index] for ref in table)
            h1, h2 = DT * h1, DT * h2
            total = h1 + h2
            flows = cohorts * _transfer_factor(total)
            onset = jnp.float32(ONSET * DT)
            entry = jnp.exp(log_a) * float(-np.expm1(-ONSET * DT))
            half1 = 0.5 * DT * table[0][local, p, 0]
            half2 = 0.5 * DT * table[1][local, p, 0]
            chained = entry * _transfer_factor(half1 + half2)
            arrival = entry * jnp.exp(-(half1 + half2))
            c, dc = _add_inflow(c, dc, jnp.sum(flows * h1) + chained * half1)
            out, dout = _add_inflow(out, dout, jnp.sum(flows * h2) + chained * half2)
            amount += DT * jnp.sum(cohorts * jnp.exp(-0.5 * total) * payment)
            amount += 0.5 * DT * arrival * table[2][local, p, 0]
            left, right = _split_midpoint_inflow(arrival)
            alive = _survive_density(cohorts, total)
            cohorts = jnp.where(
                slots == i + 1, left, jnp.where(slots == i, alive + right, alive)
            )
            return cohorts, log_a - onset, c, dc, out, dout, amount

        final = jax.lax.fori_loop(0, block, step, state)
        new[0][p, slots] = final[0]
        for ref, value in zip(new[1:], final[1:-1], strict=True):
            ref[p] = value
        snapshot[p, 0] = jnp.exp(final[1])
        snapshot[p, 1] = jnp.sum(final[0])
        snapshot[p, 2] = final[2] + final[3]
        snapshot[p, 3] = final[4] + final[5]
        cashflow[p] = final[-1]

    advance_block = pl.pallas_call(
        advance,
        grid=(n,),
        out_shape=(
            (density,) + (column,) * 5,
            jax.ShapeDtypeStruct((n, len(STATES)), jnp.float32),
            column,
        ),
        compiler_params=params(num_warps=1),
    )
    initial = (jnp.zeros(density.shape),) + (jnp.zeros(n),) * 5
    starts = jnp.arange(0, STEPS, block)
    if lookahead:

        def pipeline(carry, start):
            state, table = carry
            new, prob, cash = advance_block(table, start, state)
            return (new, evaluate(start + block)), (prob, cash)

        (state, table), outputs = jax.lax.scan(
            pipeline, (initial, evaluate(0)), starts[:-1]
        )
        _, *last = advance_block(table, starts[-1], state)
        prob, cash = (
            jnp.concatenate((prior, value[None]))
            for prior, value in zip(outputs, last, strict=True)
        )
    else:

        def sequential(state, start):
            new, prob, cash = advance_block(evaluate(start), start, state)
            return new, (prob, cash)

        _, (prob, cash) = jax.lax.scan(sequential, initial, starts)

    intervals = MONTHS // block
    first = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (1, n, len(STATES)))
    snapshots = jnp.concatenate((first, prob[intervals - 1 :: intervals]))
    totals = cash.reshape(YEARS, intervals, n).sum(1)
    return jact.ModelResult(STATES, snapshots, {"raw": {"income": totals}})


def hybrid(policy, *, predict, block, size=None, lookahead=False):
    if size is None:
        return time_blocks(policy, predict, block, lookahead)
    n = policy["age"].size
    tiles = jax.tree.map(
        lambda x: jnp.pad(x, (0, -n % size), mode="edge").reshape(-1, size), policy
    )
    result = jax.lax.map(
        lambda tile: time_blocks(tile, predict, block, lookahead), tiles
    )

    def merge(x):
        # Both requested outputs have time and policy axes, including the stream.
        return x.swapaxes(0, 1).reshape(x.shape[1], -1, *x.shape[3:])[:, :n]

    return jax.tree.map(merge, result)


def measure(n, hidden, block, size, repeats, peak):
    model, kwargs, predict = workload(hidden)
    policy = {"age": jnp.linspace(35, 75, n), "score": jnp.linspace(-1, 1, n)}
    auto = jact.experimental.pointwise_solver(model)
    assert auto.explain(policy=policy, **kwargs).engine == "jax"
    forced = jact.experimental.pointwise_solver(model, engine="pallas")
    blocked = partial(hybrid, predict=predict, block=block)
    functions = {
        "jax": lambda x: model.solve(policy=x, **kwargs),
        "pallas": lambda x: forced.solve(policy=x, **kwargs),
        "time": blocked,
        "policy": partial(blocked, size=size),
        "lookahead": partial(blocked, size=size, lookahead=True),
    }
    if peak:
        # Run separately after conformance. The allocator high-water mark
        # cannot be reset between variants in one JAX process.
        device = jax.devices()[0]
        jax.block_until_ready(policy)
        baseline = device.memory_stats()["bytes_in_use"]
        run = jax.jit(functions[peak]).lower(policy).compile()
        jax.block_until_ready(run(policy))
        return dict(
            profile="grouped",
            hidden=hidden,
            time_block=block,
            policy_block=size,
            batch=n,
            variant=peak,
            initial_bytes=baseline,
            process_peak_bytes=device.memory_stats()["peak_bytes_in_use"],
        )
    result = compare(functions, (policy,), n, repeats, 1.0, transfers=True)
    for name in ("time", "policy", "lookahead"):
        stats = result["variants"][name]
        assert stats["triton_calls"]
        policies = n if name == "time" else size
        padded = n + (-n % policies)
        # Logical table traffic, before compiler reuse, caching or coalescing.
        stats.update(
            table_bytes=3 * 4 * policies * block * STEPS,
            table_write_bytes=3 * 4 * padded * STEPS * STEPS,
            table_read_bytes=3 * 4 * padded * STEPS * (WIDTH + 1),
            padded_policies=padded,
        )
    return dict(
        profile="grouped", hidden=hidden, time_block=block, policy_block=size, **result
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1025)
    parser.add_argument("--hidden", type=int, nargs="+", default=[4, 20])
    parser.add_argument("--time-block", type=int, default=12)
    parser.add_argument("--policy-block", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument(
        "--peak",
        choices=("jax", "pallas", "time", "policy", "lookahead"),
        help="Measure the allocator high-water mark for one variant in a fresh process",
    )
    options = parser.parse_args()
    if options.peak and len(options.hidden) != 1:
        parser.error("--peak requires one --hidden width")
    if (
        min(
            options.batch,
            options.policy_block,
            options.time_block,
            options.repeats,
            *options.hidden,
        )
        < 1
        or MONTHS % options.time_block
    ):
        parser.error("Sizes must be positive and the time block must divide 12")
    print(json.dumps(environment()), flush=True)
    for hidden in options.hidden:
        print(
            json.dumps(
                measure(
                    options.batch,
                    hidden,
                    options.time_block,
                    options.policy_block,
                    options.repeats,
                    options.peak,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

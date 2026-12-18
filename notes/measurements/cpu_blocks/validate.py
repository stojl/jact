"""Check uneven policy blocks, shared table updates and reverse-mode derivatives."""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from benchmark_cpu_blocks import blocked, workload
from compare_solvers import check


def main():
    solve, policies, shared = workload("disability", 7)
    (tables,) = shared
    updated = ((tables[0], tables[1] + 0.1, *tables[2:]),)

    def loss(run, rows, params):
        result = run(rows, params)
        return 1e-4 * result.cashflows["pv"].sum(), result

    def compile_loss(run):
        evaluate = jax.value_and_grad(partial(loss, run), (0, 1), has_aux=True)
        return jax.jit(evaluate).lower(policies, shared).compile()

    full = compile_loss(lambda rows, params: solve(*rows, *params))
    split = compile_loss(partial(blocked, solve, 3))
    records = []
    for params in (shared, updated):
        (expected, reference), gradients = full(policies, params)
        (actual, result), derivatives = split(policies, params)
        errors = check(reference, result)
        tolerance = 1e-9 if jax.config.x64_enabled else 2e-4
        np.testing.assert_allclose(actual, expected, rtol=tolerance)
        grad_errors = []
        for a, b in zip(
            jax.tree.leaves(gradients), jax.tree.leaves(derivatives), strict=True
        ):
            np.testing.assert_allclose(
                a, b, atol=tolerance, rtol=tolerance, equal_nan=False
            )
            grad_errors.append(float(jnp.max(jnp.abs(a - b))))
        records.append(dict(loss=float(actual), outputs=errors, gradients=grad_errors))
    assert records[0]["loss"] != records[1]["loss"]
    print(json.dumps(dict(x64=jax.config.x64_enabled, checks=records)))


if __name__ == "__main__":
    main()

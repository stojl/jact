"""Does a duration threshold that depends on the policy cost anything?

The income protection benefit pays from a deferred period. The control
uses the constant ``DEFERRED``; the variant reads the deferred period as a
policy input set to the same value for every policy, so results are
identical. A constant threshold lets a prepared duration cut be evaluated
by region (B5); a policy threshold makes the comparison depend on policy and
duration. Equal medians mean the policy-dependent case needs no new
compiler capability on this workload.

The second comparison bounds time regions. Coverage ``age + t < expiry`` is
a time threshold that depends on the policy. With every expiry beyond the
horizon, the model with coverage and one with coverage fixed at one give
identical results; the difference is all that evaluating the time
comparisons costs.
"""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from compare_solvers import compare, environment

import jact
from jact import cashflows as cf
from jact.experimental import Shared, pointwise, pointwise_solver
from tests import product_workload as product


def model(policy_threshold: bool, coverage: bool = True):
    base, flows = product.pointwise_model()
    if not coverage:
        base = jact.Model(
            state_space=base.state_space,
            transitions={
                ("active", "disabled"): product._inception,
                ("disabled", "active"): product._recovery,
                ("active", "dead"): product._active_death,
                ("disabled", "dead"): product._disabled_death,
            },
            derived={
                "attained": product._attained,
                "covered": pointwise(lambda t, age, expiry: jnp.ones_like(age)),
            },
        )
    if policy_threshold:
        benefit = pointwise(
            lambda t, d, *, benefit, covered, deferred: (
                benefit * covered * (d >= deferred)
            )
        )
    else:
        benefit = pointwise(
            lambda t, d, *, benefit, covered: (
                benefit * covered * (d >= product.DEFERRED)
            )
        )
    components = dict(flows.components)
    components["benefit"] = cf.StateRate({"disabled": benefit})
    flows = base.state_space.cashflows(components, derived=flows.derived)
    return base, flows


def valuation(policy_threshold, engine, prepare, n, coverage=True, expiry=None):
    m, flows = model(policy_threshold, coverage)
    members = product.portfolio(n)
    if expiry is not None:
        members["expiry"] = jnp.full(n, expiry, members["age"].dtype)
    initial = m.state_space.initial_distribution(
        {
            "active": {"mass": 1.0 - members["claim_share"], "duration": 0.0},
            "disabled": {
                "mass": members["claim_share"],
                "duration": members["claim_duration"],
            },
        },
        normalise=False,
    )
    data = {
        k: v for k, v in members.items() if k not in ("claim_duration", "claim_share")
    }
    if policy_threshold:
        data["deferred"] = jnp.full(n, product.DEFERRED, members["age"].dtype)
    solver = pointwise_solver(m, engine=engine, prepare=prepare)
    discount = pointwise(lambda t: jnp.exp(-0.025 * t))

    def run(scale):
        return solver.solve(
            initial=initial,
            horizon=30,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            cashflow_views={"pv": cf.Raw(weight=discount, terminal=True)},
            rates=Shared(
                {**product.tables(), "recovery": product.tables()["recovery"] * scale}
            ),
            **data,
        )

    return run


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    engines = [("jax", False), ("jax", True)]
    if jax.default_backend() == "gpu":
        engines.append(("pallas", True))
    scale = jnp.asarray(1.0, jnp.float32)
    for engine, prepare in engines:
        result = compare(
            {
                "constant": valuation(False, engine, prepare, n),
                "policy": valuation(True, engine, prepare, n),
            },
            (scale,),
            n,
            10,
            atol=1e-3,
        )
        record = dict(engine=engine, prepare=prepare, case="deferred", forward=result)
        print(json.dumps(record), flush=True)
        result = compare(
            {
                "coverage": valuation(False, engine, prepare, n, True, 1000.0),
                "fixed": valuation(False, engine, prepare, n, False, 1000.0),
            },
            (scale,),
            n,
            10,
            atol=1e-3,
        )
        record = dict(engine=engine, prepare=prepare, case="coverage", forward=result)
        print(json.dumps(record), flush=True)

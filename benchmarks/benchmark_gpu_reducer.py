"""Measure full Pallas snapshots followed by a full-context JAX reducer."""

import argparse
import json

import jax
import jax.numpy as jnp
from benchmark_gpu import workload
from compare_solvers import compare, environment

import jact
from jact import _pallas
from jact._planning import prepare_solve, seed_point_mass
from jact.experimental import _unsupported
from jact.probability import Full, StateCarry, _PointMass, _TailProbability
from jact.solver import _format_result


def hybrid(model, **kwargs):
    plan, inputs, placement = prepare_solve(model, **kwargs)
    assert plan.probability_leaves() is None
    full = plan._replace(output=Full)
    reason = _unsupported(full, inputs, placement)
    if reason:
        raise ValueError(reason)
    snapshots, _ = _pallas.solve(full, inputs, record_logs=True)
    seeds = {
        state: seed_point_mass(mass, d, inputs.batch_size, inputs.dtype)
        for state, mass, d in zip(
            inputs.initial.states, inputs.initial.masses, inputs.initial.durations
        )
    }

    def reduce(snapshot):
        state = []
        for i, name in enumerate(plan.reduced.reachable_states):
            point = None
            if name in seeds:
                point = _PointMass(
                    snapshot["point_mass"][name],
                    seeds[name].d_0,
                    seeds[name].initial_value,
                    snapshot["logs"][name],
                )
            tail = None
            if "tail" in snapshot:
                tail = _TailProbability(
                    snapshot["tail"]["mass"][:, i],
                    snapshot["tail"]["duration"][:, i],
                )
            state.append(StateCarry(snapshot["density"][:, i], point, tail))
        return plan.probability(tuple(state))

    reduced = jax.lax.map(reduce, snapshots.probability)
    return _format_result(plan, snapshots._replace(probability=reduced))


def inspect_state(state):
    """Inspect other policies, all durations, point metadata and tail state."""
    points = {}
    regular = []
    tails = []
    for i, carry in enumerate(state):
        regular.append((carry.density.sum(-1), carry.density.mean(axis=0)))
        if carry.point_mass is not None:
            p = carry.point_mass
            points[i] = (p.value, p.initial_value, p.d_0, p.log_survival)
        if carry.tail is not None:
            tails.append(carry.tail)
    return {"regular": regular, "points": points, "tails": tails}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[17, 1024])
    options = parser.parse_args()
    print(json.dumps(environment()), flush=True)
    model, base, _ = workload("disability", "probability")
    for n in options.batches:
        for limit in (None, 2.0):
            kwargs = dict(
                base,
                probability=inspect_state,
                probability_duration_limit=limit,
                record_every=12,
            )
            ages = jnp.linspace(35, 75, n)
            solver = jact.experimental.pointwise_solver(model)
            assert solver.explain(age=ages, **kwargs).engine == "jax"
            row = compare(
                {
                    "jax": lambda age: model.solve(age=age, **kwargs),
                    "hybrid": lambda age: hybrid(model, age=age, **kwargs),
                },
                (ages,),
                n,
                transfers=True,
            )
            assert row["variants"]["hybrid"]["triton_calls"] == 1
            print(json.dumps(dict(profile="reducer", limit=limit, **row)), flush=True)


if __name__ == "__main__":
    main()

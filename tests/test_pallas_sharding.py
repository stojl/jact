"""Explicit device order, padding and restoration of every kind of batch axis."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact._planning import prepare_solve


def workload(n, pointwise=False):
    def rate(t, d, **kw):
        x = kw["policy"]
        return x["scale"] * (x["features"][:, :1] + d)

    if pointwise:
        # A shared table must stay whole on every shard.
        @jact.experimental.pointwise
        def local(t, d, *, policy, table):
            return policy["scale"] * (policy["features"][0] + d) * table[1]

        rate = local

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): rate, ("b", "a"): rate}
    )
    kwargs: dict[str, Any] = dict(
        initial=jact.InitialDistribution(
            {"a": {"mass": jnp.linspace(1.0, 1.5, n), "duration": 0.1}},
            normalise=False,
        ),
        horizon=1,
        steps_per_unit=6,
        record_every=2,
        policy={"features": jnp.arange(n * 2).reshape(n, 2) + 1, "scale": 0.1},
        probability_duration_limit=0.25,
        probability=jact.probability.Full(),
        cashflows=model.state_space.cashflows({"rate": cf.StateRate({"b": rate})}),
        cashflow_views={"raw": cf.Raw(), "pv": cf.Total(terminal=True)},
    )
    if pointwise:
        kwargs["table"] = jact.experimental.Shared(jnp.array([2.0, 1.0, 3.0]))
    return model, kwargs


def check(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_allclose(x, y, atol=1e-6, rtol=3e-5)


@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("n", [1, 5])
def test_valid_padding(n, pointwise):
    from jact._gpu_sharding import partition

    model, kwargs = workload(n, pointwise)
    plan, inputs, _ = prepare_solve(model, **kwargs)
    masses, durations, values, axes, tree = partition(inputs, 3, plan.fields.shared)
    policy = tree.unflatten(values)["policy"]
    features = policy["features"].reshape(-1, 2)
    assert axes == ((0, None, None) if pointwise else (0, None))
    assert policy["scale"].shape == ()
    if pointwise:
        assert tree.unflatten(values)["table"].shape == (3,)
    np.testing.assert_array_equal(features[:n], kwargs["policy"]["features"])
    np.testing.assert_array_equal(features[-1], features[n - 1])
    np.testing.assert_array_equal(masses[0].reshape(-1)[n:], 0)
    np.testing.assert_allclose(durations[0], 0.1)


@pytest.mark.skipif(
    jax.default_backend() != "cpu"
    or jax.local_device_count() < 2
    or jax.__version__ not in ("0.4.38", "0.7.2"),
    reason="requires multiple CPU devices and a tested Pallas interpreter",
)
@pytest.mark.parametrize("n", [1, 5])
@pytest.mark.parametrize(
    "queries,pointwise", [(False, False), (True, False), (False, True)]
)
def test_interpreted_policy_shards(n, monkeypatch, queries, pointwise):
    # Exercise the actual kernel and pmap on logical CPU devices. This does
    # not establish Triton support on a machine with multiple physical GPUs.
    from jact import _gpu_compat, _pallas
    from jact._queries import Exposure, Occupancy, Payments, prepare_queries
    from jact.solver import _format_result, _run_jax

    pl, _ = _gpu_compat.pallas_api()
    monkeypatch.setattr(pl, "pallas_call", partial(pl.pallas_call, interpret=True))
    model, kwargs = workload(n, pointwise)
    if queries:
        del kwargs["probability"], kwargs["cashflow_views"]
        plan, inputs, placement = prepare_queries(
            model,
            **kwargs,
            occupancy=Occupancy(minimum_steps=1),
            payments={"monthly": Payments(every=1), "pv": Payments(terminal=True)},
            measures={"time": Exposure("b", every=3)},
        )
        expected = _format_result(plan, _run_jax(plan, inputs, placement))
    else:
        plan, inputs, _ = prepare_solve(model, **kwargs)
        expected = model.solve(**kwargs)
    devices = tuple(reversed(jax.local_devices()))
    result = _pallas.run(plan, inputs, devices=devices)
    check(_format_result(plan, result), expected)
    if pointwise and not queries:
        # The ordinary JAX solver also replicates shared inputs on shards.
        check(model.solve(**kwargs, devices=devices), expected)
        reference, legacy = workload(n)
        check(expected, reference.solve(**legacy))


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires CUDA")
@pytest.mark.native_pallas
@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("n", [1, 5])
def test_native_policy_shards(n, pointwise):
    model, kwargs = workload(n, pointwise)
    solver = jact.experimental.pointwise_solver(model, engine="pallas")
    devices = tuple(reversed(jax.local_devices()))
    expected = model.solve(**kwargs)
    for request in (devices[:1], len(devices), devices):
        decision = solver.explain(devices=request, **kwargs)
        assert decision.engine == "pallas"
        assert decision.devices == (
            devices[::-1] if isinstance(request, int) else request
        )
        result = solver.solve(devices=request, **kwargs)
        check(result, expected)
        if request == devices[:1]:
            assert result.cashflows["pv"].devices() == {devices[0]}
    with pytest.raises(ValueError, match="distinct local"):
        solver.explain(devices=(devices[0], devices[0]), **kwargs)

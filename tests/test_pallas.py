"""Run with JAX_PLATFORMS=cuda,cpu and pytest --require-cuda on GPU jobs."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact.experimental import pointwise_solver

cuda = pytest.mark.skipif(
    jax.default_backend() != "gpu"
    or "cuda" not in jax.local_devices()[0].client.platform_version.lower(),
    reason="requires CUDA",
)


def _check(actual, expected, mass: float | list[float] = 1.0):
    assert actual.states == expected.states
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == jnp.float32
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=3e-5)
    if actual.probability is not None:
        totals = actual.probability.sum(axis=-1)
        np.testing.assert_allclose(
            totals, np.broadcast_to(mass, totals.shape), rtol=0, atol=1e-5
        )
        assert np.min(actual.probability) >= 0


@pytest.fixture(params=["jax", "auto", pytest.param("pallas", marks=cuda)])
def compare(request, monkeypatch):
    """Run each model through the public API and check the executed path."""
    engine = request.param
    expected = "pallas" if engine == "pallas" else "jax"
    calls = observe_dispatch(monkeypatch)

    def compare_model(model, mass: float | list[float] = 1.0, **kwargs):
        solver = pointwise_solver(model, engine=engine)
        assert solver.explain(**kwargs).engine == expected
        calls.clear()
        _check(solver.solve(**kwargs), model.solve(**kwargs), mass)
        assert calls == [expected]

    return compare_model


def observe_dispatch(monkeypatch):
    calls = []

    def spy(module, name, engine):
        original = getattr(module, name)

        def run(*args, **kwargs):
            calls.append(engine)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, run)

    spy(jact.experimental, "_run_jax", "jax")
    if jax.default_backend() == "gpu":
        from jact import _pallas

        spy(_pallas, "run", "pallas")
    return calls


@pytest.mark.parametrize(
    "steps,record",
    [
        (1, 1),
        (63, 7),
        (64, 64),
        (65, 5),
        (127, 1),
        (128, 16),
        (129, 3),
        (255, 17),
        (256, 128),
        (360, 12),
        (720, 15),
    ],
)
def test_stages_and_waiting_boundaries(compare, steps, record):
    def hazard(t, d, **kw):
        return kw["scale"][:, None] * jnp.where(d >= kw["wait"], 1.2, 0.3)

    def pay(t, d, **kw):
        return jnp.where(d >= kw["wait"], 1 + t, 0.0)

    model = jact.Model(
        states=("up", "down", "out"),
        transitions={
            ("up", "down"): hazard,
            ("down", "up"): hazard,
            ("up", "out"): lambda t, d, **kw: 0.1,
            ("down", "out"): lambda t, d, **kw: 0.4,
        },
    )
    space = model.state_space
    # Deliberately put the threshold on an actual, non-binary grid sample.
    grid = jnp.linspace(0, 1, steps + 1)
    k = steps // 4
    compare(
        model,
        initial=jnp.array([0, 1, 2, 1, 0]),
        initial_duration=jnp.array([0.0, 0.3, 0.0, 1.0, 0.45]),
        scale=jnp.array([0.0, 0.3, 1.0, 0.5, 2.0]),
        wait=(grid[k] + grid[k + 1]) / 2,
        horizon=1,
        steps_per_unit=steps,
        record_every=record,
        cashflows=space.cashflows(
            {
                "state": cf.StateRate({"down": pay}),
                "exit": cf.TransitionLump({("down", "out"): pay}),
            }
        ),
        cashflow_views={
            "pv": cf.Total(terminal=True, weight=lambda t, **kw: jnp.exp(-t))
        },
    )


@pytest.mark.parametrize("seed", [4, 17, 91])
def test_sparse_models_with_nonunit_mass(compare, seed):
    rng = np.random.default_rng(seed)
    states = ("z", "a", "m", "b", "unreachable")
    edges = [("z", "a"), ("a", "m"), ("m", "z"), ("a", "b")]
    edges.extend(
        (s, t)
        for s in states[:3]
        for t in states[:4]
        if s != t and (s, t) not in edges and rng.random() < 0.4
    )

    def hazard(rate):
        return lambda t, d, **kw: rate * (1.0 + jnp.exp(-d) + 0.1 * t)

    model = jact.Model(
        states=states,
        transitions={edge: hazard(float(rng.uniform(0.0, 4.0))) for edge in edges},
    )
    initial = model.state_space.initial_distribution(
        {
            "m": {"mass": jnp.array([0.0, 0.5, 1.0]), "duration": 2.0},
            "a": {"mass": jnp.array([0.0, 1.5, 0.0]), "duration": 0.5},
        },
        normalise=False,
    )
    compare(
        model,
        initial=initial,
        horizon=3,
        steps_per_unit=24,
        record_every=9,
        mass=[0.0, 2.0, 1.0],
    )


def test_grouped_fields_cores_and_terminal_only(compare):
    def grouped(t, d, **kw):
        return jnp.stack([kw["rate"], 0.5 * kw["rate"]])

    def benefit(t, d, **kw):
        return kw["feature"][:, None] * (1 + d * d)

    space = jact.StateSpace(("a", "b", "c"), [("a", "b"), ("a", "c"), ("b", "c")])
    model = space.build(
        groups={grouped: [("a", "b"), ("a", "c")]},
        transitions={("b", "c"): lambda t, d, **kw: 1.5},
        derived={
            "feature": lambda policy: policy["x"].sum(-1) * policy["scale"],
            "rate": lambda t, d, feature: (1 + d + t) * feature[:, None],
        },
    )
    payments = space.cashflows(
        {
            "a": cf.StateRate({"b": cf.Scaled("income", weight=2.0)}),
            "b": cf.StateRate(
                {"b": cf.Scaled("income", weight=lambda t, **kw: kw["feature"])}
            ),
            "c": cf.TransitionLump({("b", "c"): benefit, ("a", "c"): benefit}),
            "d": cf.StateRate({"c": benefit}),
        },
        cores={"income": benefit},
    )
    compare(
        model,
        initial="a",
        horizon=3,
        steps_per_unit=24,
        probability=None,
        cashflows=payments,
        cashflow_views={
            "pv": cf.Total(terminal=True, weight=lambda t, **kw: 1.0 / (1 + t)),
            "gross": cf.Total(terminal=True),
        },
        policy={"x": jnp.arange(15, dtype=jnp.float32).reshape(5, 3), "scale": 0.02},
    )


def test_large_hazards_chained_exit_and_midpoint(compare):
    space = jact.StateSpace(("a", "b", "out"), [("a", "b"), ("b", "out")])
    model = space.build(
        transitions={
            ("a", "b"): lambda t, d, **kw: 1e4,
            ("b", "out"): lambda t, d, **kw: 2.0,
        }
    )
    # At step one the b payment and b->out lump are both on new entrants.
    compare(
        model,
        initial="a",
        initial_duration=1.5,
        horizon=1,
        steps_per_unit=1,
        cashflows=space.cashflows(
            {
                "b": cf.StateRate({"b": lambda t, d, **kw: 1 + d}),
                "jump": cf.TransitionLump(
                    {
                        ("a", "b"): lambda t, d, **kw: t + d,
                        ("b", "out"): lambda t, d, **kw: 1 + 4 * d,
                    }
                ),
            }
        ),
        cashflow_views={"total": cf.Total(terminal=True)},
    )


@pytest.mark.parametrize("rate", [0.0, 10.0, 5000.0])
def test_compact_chain_and_empty_row(compare, rate):
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: rate}
    )
    compare(model, initial="a", horizon=1, steps_per_unit=64, record_every=2)
    compare(model, initial="b", horizon=1, steps_per_unit=1)


@cuda
def test_reuse_and_forward_only():
    traces = []

    def build(x):
        return jact.Model(
            states=("a", "b"),
            transitions={
                ("a", "b"): lambda t, d, **kw: x * kw["age"][:, None] * (1 + d)
            },
        )

    ages = jnp.array([2.0, 3.0])

    @jax.jit
    def f(x, initial, duration):
        traces.append(1)
        solver = pointwise_solver(build(x), engine="pallas")
        return solver.solve(initial, 1, 4, initial_duration=duration, age=ages)

    a = jnp.array([0, 1])
    d = jnp.array([1.0, 0.0])
    for x, initial, duration in ((0.1, a, d), (0.3, 1 - a, d + 1)):
        expected = build(x).solve(initial, 1, 4, initial_duration=duration, age=ages)
        _check(f(x, initial, duration), expected)
    assert len(traces) == 1
    with pytest.raises(ValueError, match="model.solve"):
        jax.grad(lambda x: f(x, a, d).probability.sum())(0.3)
    with pytest.raises(ValueError, match="model.solve"):
        jax.vmap(lambda x: f(x, a, d))(jnp.array([0.3, 0.4]))


@cuda
def test_unsupported_operation_and_invalid_shape():
    def solve(rate):
        model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
        return pointwise_solver(model, engine="pallas").solve("a", 1, 4)

    with pytest.raises(ValueError, match="operation"):
        solve(lambda t, d, **kw: jnp.arctan(d))
    with pytest.raises(ValueError, match="broadcast"):
        solve(lambda t, d, **kw: jnp.ones((2, 3)))


@cuda
def test_auto_uses_only_validated_forward_envelope(monkeypatch):
    calls = observe_dispatch(monkeypatch)

    def rate(t, d, **kw):
        return 0.02 + kw["x"][:, None] * jnp.exp(-d)

    edges = [("a", "b"), ("a", "c"), ("b", "a"), ("b", "c")]
    model = jact.Model(states=("a", "b", "c"), transitions=dict.fromkeys(edges, rate))
    initial = model.state_space.initial_distribution(
        {
            "a": {"mass": 0.9, "duration": 0.0},
            "b": {"mass": 0.1, "duration": 1.5},
        }
    )
    solver = pointwise_solver(model)
    x = jnp.linspace(0.01, 0.1, 8192)
    eligible = (
        jax.devices()[0].device_kind == "NVIDIA RTX A4000"
        and jax.__version__ == "0.4.38"
    )
    assert solver.explain(initial, 30, 12, x=x[:17]).engine == "jax"
    assert solver.explain(initial, 30, 12, x=x).engine == (
        "pallas" if eligible else "jax"
    )
    expected = model.solve(initial, 30, 12, x=x)
    _check(solver.solve(initial, 30, 12, x=x), expected)
    assert calls == ["pallas" if eligible else "jax"]

    @jax.jit
    def transformed(x):
        assert solver.explain(initial, 30, 12, x=x).engine == "jax"
        return solver.solve(initial, 30, 12, x=x)

    _check(transformed(x), expected)
    assert calls[-1] == "jax"
    unsupported = jact.Model(
        states=("a", "b", "c"),
        transitions={e: lambda t, d, **kw: jnp.arctan(rate(t, d, **kw)) for e in edges},
    )
    auto = pointwise_solver(unsupported)
    assert auto.explain(initial, 30, 12, x=x).engine == "jax"
    _check(auto.solve(initial, 30, 12, x=x), unsupported.solve(initial, 30, 12, x=x))
    assert calls[-1] == "jax"


def test_illness_death_discontinuous_clock_and_points(compare):
    def hazard(t, d, **kw):
        return jnp.where(
            (t >= kw["clock"][:, None]) & (d >= kw["cutoff"][:, None]), 0.25, 0.01
        )

    model = jact.Model(
        states=("a", "b", "c", "unused"),
        transitions={
            ("a", "b"): hazard,
            ("a", "c"): hazard,
            ("b", "c"): hazard,
        },
    )
    steps = jnp.arange(360)
    clock = (steps // 9) * (9 / 12) + (steps % 9) * (1 / 12)
    d = jnp.linspace(0, 3, 360)
    compare(
        model,
        initial="a",
        horizon=30,
        steps_per_unit=12,
        record_every=9,
        clock=clock + 1 / 24,
        cutoff=d + clock + 1 / 24,
        initial_duration=d,
    )


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("scenario", ["probability", "combined", "terminal"])
def test_native_compiled_reuse(scenario):
    @jax.jit
    def hazard(t, d, *, rate):
        return rate[:, None] * jnp.where(d >= 0.5, 0.25, 1.0)

    model = jact.Model(
        states=("a", "b", "out"),
        transitions={("a", "b"): hazard, ("b", "a"): hazard, ("b", "out"): hazard},
    )
    kwargs: dict[str, Any] = dict(
        initial="a", horizon=1, steps_per_unit=65, record_every=5
    )
    if scenario != "probability":
        kwargs.update(
            cashflows=model.state_space.cashflows(
                {
                    "benefit": cf.StateRate({"b": hazard}),
                    "lump": cf.TransitionLump({("b", "out"): hazard}),
                }
            ),
            cashflow_views={"total": cf.Total(terminal=True)},
        )
    if scenario == "terminal":
        kwargs.update(probability=None)
    solver = pointwise_solver(model, engine="pallas")
    x = jnp.linspace(0.1, 0.9, 17)
    lowered = jax.jit(lambda rate: solver.solve(rate=rate, **kwargs)).lower(x)
    # Both stages must be native custom calls in the very program we execute.
    assert lowered.as_text().count("stablehlo.custom_call @__gpu$xla.gpu.triton") == 2
    run = lowered.compile()
    for rate in (x, x * 2):
        actual = jax.block_until_ready(run(rate))
        _check(actual, model.solve(rate=rate, **kwargs))


@cuda
@pytest.mark.parametrize(
    "failure,reason",
    [
        ("unvalidated", "matching JAX"),
        ("mismatched", "matching JAX"),
        ("missing", "Missing jax-cuda12-plugin"),
        ("triton", "Missing Pallas Triton API"),
    ],
)
def test_incompatible_stack(monkeypatch, failure, reason):
    from importlib.metadata import PackageNotFoundError

    from jact import _gpu_compat as compat

    def missing():
        raise PackageNotFoundError("jax-cuda12-plugin")

    def no_triton():
        raise ImportError("Triton unavailable")

    if failure == "unvalidated":
        monkeypatch.setattr(compat, "_VALIDATED", ())
    elif failure == "mismatched":
        monkeypatch.setattr(compat, "_cuda_packages", lambda: (jax.__version__, "0"))
    elif failure == "missing":
        monkeypatch.setattr(compat, "_cuda_packages", missing)
    else:
        monkeypatch.setattr(compat, "pallas_api", no_triton)
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: 0.1}
    )
    calls = observe_dispatch(monkeypatch)
    auto = pointwise_solver(model)
    explicit = pointwise_solver(model, engine="pallas")
    decision = auto.explain("a", 1, 2)
    assert decision.engine == "jax" and reason in decision.reason
    _check(auto.solve("a", 1, 2), model.solve("a", 1, 2))
    assert calls == ["jax"]
    for fn in (explicit.solve, explicit.explain):
        with pytest.raises(ValueError, match=reason):
            fn("a", 1, 2)


def test_seeded_dense_cycle(compare):
    rng = np.random.default_rng(42)
    states = ("b", "c", "a")

    def hazard(scale):
        return lambda t, d, **kw: scale * (1.0 + d) * kw["rate"][:, None]

    model = jact.Model(
        states=states,
        transitions={
            (i, j): hazard(float(rng.uniform(0.1, 2.0)))
            for i in states
            for j in states
            if i != j
        },
    )
    compare(
        model,
        initial="b",
        horizon=1,
        steps_per_unit=1025,
        record_every=41,
        rate=jnp.array([0.0, 1e-8, 1.0]),
    )

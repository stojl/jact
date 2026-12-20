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


def _check(actual, expected, mass: float | list[float] | None = 1.0):
    assert actual.states == expected.states
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == jnp.float32
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=3e-5)
    if actual.probability is not None and mass is not None:
        totals = actual.probability.sum(axis=-1)
        np.testing.assert_allclose(
            totals, np.broadcast_to(mass, totals.shape), rtol=0, atol=1e-5
        )
        assert np.min(actual.probability) >= 0


@pytest.fixture(
    params=[
        "jax",
        "auto",
        pytest.param("pallas", marks=[cuda, pytest.mark.native_pallas]),
    ]
)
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
        return jnp.asarray(jnp.where(d >= kw["wait"], 1 + t, 0.0))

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
        _check(f(jnp.float32(x), initial, duration), expected)
    assert len(traces) == 1
    with pytest.raises(ValueError, match="model.solve"):
        jax.grad(lambda x: f(x, a, d).probability.sum())(jnp.float32(0.3))
    xs = jnp.array([0.3, 0.4])
    result = jax.vmap(lambda x: f(x, a, d))(xs)
    for i, x in enumerate(xs):
        _check(jax.tree.map(lambda y: y[i], result), f(x, a, d))
    assert len(traces) == 1


@cuda
def test_unsupported_operation_and_invalid_shape():
    def solve(rate):
        model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
        return pointwise_solver(model, engine="pallas").solve("a", 1, 4)

    with pytest.raises(ValueError, match="Intensity .*operation .*atan"):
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
        and jax.local_device_count() == 1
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


@pytest.mark.parametrize("record", [1, 2, 3, 4, 6, 12, 72, 144])
def test_stream_intervals(compare, record):
    def rate(t, d, **kw):
        return 0.1 + t + d

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    payments = model.state_space.cashflows({"income": cf.StateRate({"b": rate})})
    args = dict(
        initial="a",
        horizon=1,
        steps_per_unit=12 if record <= 12 else 144,
        record_every=record,
        cashflows=payments,
    )
    compare(model, **args)
    compare(
        model,
        **args,
        probability=None,
        cashflow_views={
            "raw": cf.Raw(),
            "total": cf.Total(),
            "pv": cf.Total(terminal=True),
        },
    )


@pytest.mark.parametrize("probability", [None, jact.probability.StateProbability()])
def test_mixed_cashflow_views(compare, probability):
    def rate(t, d, **kw):
        return 0.3 + d * d

    def pay(t, d, **kw):
        return 1.0 + t + d

    def weight(t, **kw):
        return (1 + t) * kw["factor"]

    model = jact.Model(
        states=("b", "unused", "a", "out"),
        transitions={("a", "b"): rate, ("b", "a"): rate, ("b", "out"): rate},
    )
    payments = model.state_space.cashflows(
        {
            "income": cf.StateRate({"b": cf.Scaled("shared", weight=weight)}),
            "fee": cf.StateRate({"b": cf.Scaled("shared", weight=-0.25)}),
            "claim": cf.TransitionLump({("b", "out"): pay, ("a", "b"): pay}),
            "absent": cf.StateRate({"unused": pay}),
        },
        cores={"shared": pay},
    )
    args = dict(
        initial="a",
        horizon=3,
        steps_per_unit=48,
        record_every=36,
        probability=probability,
        cashflows=payments,
        factor=jnp.array([-1.0, 0.0, 1.0]),
    )
    views = {}
    for terminal in (True, False):
        options: dict[str, Any] = dict(weight=weight, terminal=terminal)
        for key, view in (
            ("single", cf.Raw("fee", **options)),
            ("raw", cf.Raw(**options)),
            ("sum", cf.Total(**options)),
            ("group", cf.Group(["claim", "income"], **options)),
            ("other", cf.Group(["income", "fee"], **options)),
            ("states", cf.ByState(**options)),
            ("kinds", cf.ByKind(**options)),
        ):
            views[key + ("_end" if terminal else "")] = view
    compare(model, **args, cashflow_views=views)
    compare(model, **args, cashflow_views={})


def _events() -> tuple[jact.Model, dict[str, Any]]:
    def hazard(t, d, **kw):
        return 0.3 + kw["adjusted"]

    def pay(t, d, **kw):
        return 1.0 + kw["adjusted"] + t

    def weight(t, **kw):
        return (2.0 - t) * kw["factor"]

    def when(**kw):
        return kw["date"]

    model = jact.Model(
        states=("a", "b", "out"),
        transitions={("a", "b"): hazard, ("b", "a"): hazard, ("a", "out"): hazard},
        derived={"adjusted": lambda t, d: (0.25 + t) * d, "date": lambda clock: clock},
    )
    shared = cf.Scaled("pay", weight=weight)
    payments = model.state_space.cashflows(
        {
            "income": cf.StateRate({"b": shared}),
            "jump": cf.TransitionLump({("b", "a"): shared}),
            "bonus": cf.ScheduledEvent(when=when, payments={"a": shared, "b": pay}),
            "fee": cf.ScheduledEvent(
                when=when, payments={"a": cf.Scaled("pay", weight=-0.25)}
            ),
            "wait": cf.DurationEvent(
                at_durations={"a": when, "b": 0.125},
                payments={"a": shared, "b": shared},
            ),
        },
        cores={"pay": pay},
    )
    args = dict(
        initial="a",
        horizon=1,
        steps_per_unit=128,
        record_every=32,
        initial_duration=jnp.array([0.0, 0.125, 0.126, 0.122, 0.0, 0.0, 0.0, 0.0, 0.0]),
        clock=jnp.array([0.0, 0.125, 0.125, 0.125, -0.1, 0.5 - 1e-7, 0.499, 1.0, 1.1]),
        factor=jnp.linspace(-1.0, 1.0, 9),
        cashflows=payments,
        cashflow_views=dict(
            raw=cf.Raw(weight=weight),
            total=cf.Total(weight=weight),
            kinds=cf.ByKind(weight=weight),
            states=cf.ByState(weight=weight),
            events=cf.Group(["bonus", "fee", "wait"], weight=weight),
            terminal=cf.Total(terminal=True, weight=weight),
        ),
    )
    return model, args


@pytest.mark.parametrize("probability", [None, jact.probability.StateProbability()])
def test_all_kinds_at_stage_boundary(compare, probability):
    model, args = _events()
    compare(model, **args, probability=probability)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("probability", [None, jact.probability.StateProbability()])
def test_native_event_reconciliation(probability):
    model, args = _events()
    args["probability"] = probability
    solver = pointwise_solver(model, engine="pallas")
    c: Any = solver.solve(**args).cashflows
    assert c is not None
    for name in ("raw", "kinds", "states"):
        np.testing.assert_allclose(
            sum(c[name].values()), c["total"], atol=1e-6, rtol=3e-5
        )
    np.testing.assert_allclose(c["total"].sum(0), c["terminal"], atol=1e-6, rtol=3e-5)
    del args["cashflow_views"]
    default = solver.solve(**args)
    _check(default, model.solve(**args))
    _check(solver.solve(**args, cashflow_views={"raw": cf.Raw()}), default)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "steps,cutoff",
    [(1, None), (2, None), (65, None), (128, 0.0), (128, 0.35), (128, 1.25)],
)
def test_native_probability_grids(steps, cutoff):
    pr = jact.probability
    model, args = _events()
    args.update(
        steps_per_unit=steps,
        record_every=1 if steps < 3 else steps // 2 if steps == 128 else 5,
        probability_duration_limit=cutoff,
    )
    solver = pointwise_solver(model, engine="pallas")

    def check(output):
        kwargs = dict(args, probability=output)
        result = solver.solve(**kwargs)
        _check(
            result,
            model.solve(**kwargs),
            1.0 if isinstance(output, pr.StateProbability) else None,
        )
        return result.probability

    full = check(pr.Full())
    occupancy = check(pr.StateProbability())
    reconstructed = full["density"].sum(-1)
    if cutoff is not None:
        reconstructed += full["tail"]["mass"]
    for s, mass in full["point_mass"].items():
        reconstructed = reconstructed.at[:, :, ("a", "b", "out").index(s)].add(mass)
    np.testing.assert_allclose(reconstructed, occupancy, atol=1e-6, rtol=3e-5)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "output,limits",
    [
        (jact.probability.Full(), {}),
        (jact.probability.Full(), {"probability_duration_limit": 0.35}),
        (jact.probability.Full(), {"probability_duration_limit": 0.0}),
        (jact.probability.StateProbability(), {}),
        (jact.probability.StateProbability(), {"probability_duration_limit": 0.35}),
        (
            jact.probability.Tail(),
            {
                "intensity_duration_limit": 0.1,
                "payment_duration_limit": 0.2,
                "probability_duration_limit": 0.15,
            },
        ),
        (None, {}),
    ],
    ids=["full", "ring", "one-cell", "state", "state-ring", "limits", "payments"],
)
def test_chunked_hazards(monkeypatch, output, limits):
    """Cohorts in memory across stages, events on grids and ring tails."""
    from jact import _pallas

    model, args = _events()
    args.update(probability=output, **limits)
    solver = pointwise_solver(model, engine="pallas")
    calls = []

    def chunked(*args, **kwargs):
        calls.append(kwargs.setdefault("chunk_hazards", True))
        return original(*args, **kwargs)

    original = _pallas.solve
    monkeypatch.setattr(_pallas, "solve", chunked)
    # Trace under jit, so the patched solve is not hidden by a cached executable.
    actual = jax.jit(lambda: solver.solve(**args))()
    assert calls and all(calls)
    _check(actual, model.solve(**args), None)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "output",
    [jact.probability.StateProbability(), None],
    ids=["state", "payments"],
)
def test_chunked_hazards_by_stage(monkeypatch, output):
    """The first stage keeps its cohorts in registers, the later in memory.

    Density output runs in one stage and is covered by forced chunking.
    """
    from functools import partial

    from jact import _pallas

    model, args = _events()
    args["probability"] = output
    solver = pointwise_solver(model, engine="pallas")
    stages = []

    def kernel(fn, *args, **kwargs):
        if "in_memory" in kwargs:
            stages.append((kwargs["width"], kwargs["in_memory"]))
        return partial(fn, *args, **kwargs)

    monkeypatch.setattr(_pallas, "partial", kernel)
    monkeypatch.setattr(_pallas, "CHUNKED_HAZARDS", 1)
    monkeypatch.setattr(_pallas, "CHUNKED_ELEMENTS", 4)
    actual = jax.jit(lambda: solver.solve(**args))()
    assert stages[-3:] == [(64, False), (128, True), (256, True)]
    _check(actual, model.solve(**args), None)


@cuda
@pytest.mark.native_pallas
def test_chunked_hazards_share_one_kernel(monkeypatch):
    """With every stage's cohorts in memory, one kernel runs all steps."""
    from functools import partial

    from jact import _pallas

    model, args = _events()
    solver = pointwise_solver(model, engine="pallas")
    monkeypatch.setattr(_pallas, "CHUNKED_HAZARDS", 1)
    decision = solver.explain(**args)
    assert decision.stage_widths == (256,)
    assert decision.checkpoint_bytes == 0
    stages = []

    def kernel(fn, *args, **kwargs):
        if "in_memory" in kwargs:
            stages.append(
                (kwargs["start"], kwargs["end"], kwargs["width"], kwargs["in_memory"])
            )
        return partial(fn, *args, **kwargs)

    monkeypatch.setattr(_pallas, "partial", kernel)
    actual = jax.jit(lambda: solver.solve(**args))()
    assert set(stages) == {(0, 128, 256, True)}
    _check(actual, model.solve(**args), None)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "output",
    [
        jact.probability.Density(),
        jact.probability.DensityProbability(),
        jact.probability.MarginalComponents(),
        jact.probability.PointMass(),
        jact.probability.Tail(),
        None,
    ],
)
def test_native_reducers(output):
    model, args = _events()
    args.update(
        probability=output,
        intensity_duration_limit=0.1,
        payment_duration_limit=0.2,
        probability_duration_limit=0.15,
    )
    solver = pointwise_solver(model, engine="pallas")
    _check(solver.solve(**args), model.solve(**args), None)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("assignment", ["groups", "exits"])
def test_compiled_fitted_parameters(assignment):
    traces = []

    def features(t, d, *, policy):
        x = policy["features"][:, :1] + t + d
        return jnp.stack((x, x * x), axis=-1)

    def apply(variables, x, *, scale):
        product = jnp.matmul(x, variables["params"]["w"], precision="highest")
        values = (product + variables["bias"]) * scale
        return values if assignment == "groups" else jnp.moveaxis(values, -1, 0)

    def project(params, policy, *, native):
        if native:
            traces.append(1)
        bind = (
            jact.wrappers.bind_grouped_intensity
            if assignment == "groups"
            else jact.wrappers.bind_exit_intensity
        )
        group = bind(
            apply,
            params,
            features,
            output_count=2,
            output_axis=-1 if assignment == "groups" else 0,
            model_state={"bias": jnp.array([-0.5, 0.1])},
            apply_kwargs={"scale": 0.2},
        )
        single = jact.wrappers.bind_intensity(
            lambda p, x: jnp.matmul(x, p["v"], precision="highest"), params, features
        )
        space = jact.StateSpace(("a", "b", "c"), [("a", "b"), ("a", "c"), ("b", "a")])
        model = space.build(
            transitions={("b", "a"): single},
            groups={group: [("a", "b"), ("a", "c")]}
            if assignment == "groups"
            else None,
            exits={"a": group} if assignment == "exits" else None,
        )
        solve = (
            pointwise_solver(model, engine="pallas").solve if native else model.solve
        )
        return solve("a", 1, 8, policy=policy)

    run = jax.jit(lambda params, policy: project(params, policy, native=True))
    policy = {"features": jnp.linspace(-0.2, 0.7, 18).reshape(9, 2)}
    for factor in (0.25, 0.75):
        params = {
            "w": jnp.array([[1.0, -0.5], [0.2, 0.3]]) * factor,
            "v": jnp.array([0.1, 0.5]) * factor,
        }
        _check(run(params, policy), project(params, policy, native=False))
    assert len(traces) == 1


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "intensity,payment,probability",
    [
        (0.0, None, None),
        (None, 0.0, None),
        (None, None, 0.125),
        (0.13, 0.27, 0.45),
        (0.13, 0.45, 0.27),
        (0.27, 0.13, 0.45),
        (0.27, 0.45, 0.13),
        (0.45, 0.27, 0.13),
        (0.45, 0.13, 0.27),
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0),
    ],
)
def test_independent_limits(intensity, payment, probability):
    model, args = _events()
    args.update(
        steps_per_unit=16,
        record_every=4,
        intensity_duration_limit=intensity,
        payment_duration_limit=payment,
        probability_duration_limit=probability,
        probability=jact.probability.Full(),
    )
    solver = pointwise_solver(model, engine="pallas")
    assert pointwise_solver(model).explain(**args).engine == "jax"
    result = solver.solve(**args)
    _check(result, model.solve(**args), None)
    if payment is not None and intensity is None:
        del args["payment_duration_limit"]
        expected = solver.solve(**args)
        for a, b in zip(
            jax.tree.leaves(result.probability),
            jax.tree.leaves(expected.probability),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)


@cuda
@pytest.mark.native_pallas
def test_native_initial_order_and_zero_points():
    model = jact.Model(
        states=("b", "unused", "a", "out"),
        transitions={
            ("b", "a"): lambda t, d, **kw: 0.1 + d,
            ("a", "out"): lambda t, d, **kw: 0.5,
        },
    )
    solver = pointwise_solver(model, engine="pallas")
    duration = jnp.array([0.0, 0.2, 0.5])
    for initial in (
        jact.InitialDistribution.at("b", duration),
        jact.InitialDistribution.per_individual(
            jnp.array([1, 0, 0]), duration, ("a", "b")
        ),
        jact.InitialDistribution.per_individual(jnp.array([0, 2, 2]), duration),
        jact.InitialDistribution(
            components={
                "a": {"mass": 0.0, "duration": duration},
                "b": {"mass": 2.0, "duration": 1.0},
            },
            normalise=True,
        ),
    ):
        for output in (jact.probability.PointMass(), jact.probability.Tail()):
            kwargs: dict[str, Any] = dict(
                initial=initial, horizon=1, steps_per_unit=4, probability=output
            )
            _check(solver.solve(**kwargs), model.solve(**kwargs), None)
    _check(
        solver.solve("b", 1, 4, probability=None),
        model.solve("b", 1, 4, probability=None),
    )


@cuda
def test_decision_matches_native_checkpoint_and_failure(monkeypatch):
    from jact import _pallas

    model, args = _events()
    solver = pointwise_solver(model, engine="pallas")
    decision = solver.explain(**args)
    assert decision.storage == ("grid", "grid", "marginal")
    assert decision.stage_widths == (64, 128, 256)
    result = solver.solve(**args)
    leaves = jax.tree.leaves(result.cashflows)
    assert decision.checkpoint_bytes == 4 * 9 * (128 * 2 + 2 + 1 + len(leaves))
    assert decision.output_bytes == sum(x.nbytes for x in jax.tree.leaves(result))

    def fail(*args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(_pallas, "run", fail)
    with pytest.raises(RuntimeError, match="launch failed"):
        solver.solve(**args)


def test_structured_inputs_and_optional_fields(compare):
    from typing import NamedTuple

    class Contract(NamedTuple):
        factor: jax.Array
        empty: dict[str, Any]

    @jax.tree_util.register_pytree_node_class
    class Portfolio:
        def __init__(self, ages):
            self.ages = ages

        def tree_flatten(self):
            return (self.ages,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(*children)

    def inputs(portfolio, contract, multiplier=0.01):
        return {"age": portfolio.ages, "rate": multiplier * contract.factor}

    def rate(t, d, *, fields, **kw):
        return fields["rate"] * (fields["age"][:, None] + t + d)

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): rate}, derived={"fields": inputs}
    )
    compare(
        model,
        initial="a",
        horizon=1,
        steps_per_unit=8,
        portfolio=Portfolio(jnp.array([25.0, 35.0, 55.0])),
        contract=Contract(jnp.array(0.5), {}),
        weights=[1.0, 0.0, -1.0],
    )


@cuda
def test_invalid_indices_and_fitted_output_count():
    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: 0.1}
    )
    solver = pointwise_solver(model, engine="pallas")

    def project(x):
        return solver.solve(x, 1, 2).probability

    with pytest.raises(ValueError, match="initial-state set"):
        project(jnp.array([0, 2]))
    with pytest.raises(RuntimeError, match="initial-state set"):
        jax.block_until_ready(jax.jit(project)(jnp.array([0, 2])))

    grouped = jact.wrappers.bind_grouped_intensity(
        lambda p, x: jnp.stack([x]), {}, lambda t, d: d, output_count=2, output_axis=0
    )
    invalid = jact.Model(
        states=("a", "b", "c"), groups={grouped: [("a", "b"), ("a", "c")]}
    )
    forced = pointwise_solver(invalid, engine="pallas")
    for fn in (forced.explain, forced.solve):
        with pytest.raises(ValueError, match="output_count"):
            fn("a", 1, 4)


@cuda
@pytest.mark.native_pallas
def test_point_cutoff_reuses_discontinuous_grid_value():
    limit = 2.5 * (1 / 12)

    def jump(t, d, **kw):
        return jnp.where(d > limit, 0.5, 0.1)

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): jump})
    cashflows = model.state_space.cashflows({"income": cf.StateRate({"a": jump})})
    args: dict[str, Any] = dict(
        initial="a",
        initial_duration=1.0,
        horizon=1,
        steps_per_unit=12,
        intensity_duration_limit=limit,
        payment_duration_limit=limit,
        cashflows=cashflows,
    )
    solver = pointwise_solver(model, engine="pallas")
    _check(solver.solve(**args), model.solve(**args))


@cuda
def test_reject_reduced_precision_dot():
    def rate(t, d, **kw):
        return jnp.matmul(jnp.stack((d, d), -1), jnp.ones(2), precision="default")

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    forced = pointwise_solver(model, engine="pallas")
    for fn in (forced.explain, forced.solve):
        with pytest.raises(ValueError, match="Intensity .*precision='highest'"):
            fn("a", 1, 4)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("axis", ["steps", "states", "features"])
def test_forward_capacity_boundary(axis):
    def rate(t, d, **kw):
        return 0.001 * kw["features"].sum(-1, keepdims=True)

    def case(extra):
        n = 8 + extra if axis == "states" else 2
        states = tuple(f"s{i}" for i in range(n))
        model = jact.Model(
            states=states,
            transitions={("s0", s): rate for s in states[1:]},
        )
        steps = 4095 + extra if axis == "steps" else 8
        width = 64 + extra if axis == "features" else 2
        options: dict[str, Any] = dict(
            initial="s0",
            horizon=1,
            steps_per_unit=steps,
            record_every=steps,
            features=jnp.ones((3, width)),
        )
        return model, pointwise_solver(model, engine="pallas"), options

    for extra in (0, 1):
        model, solver, args = case(extra)
        assert pointwise_solver(model).explain(**args).engine == "jax"
        decision = solver.explain(**args)
        assert decision.engine == "pallas"
        assert decision.callback_bytes_per_cell > 0
        assert decision.carry_bytes_per_policy > 0
        assert decision.register_words_per_thread > 0
        _check(solver.solve(**args), model.solve(**args))


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("cutoff,width", [(None, 8192), (0.01, 64)])
def test_long_moving_cohorts(cutoff, width):
    def rate(t, d, **kw):
        return 0.125 + d * 0.25

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): rate, ("b", "a"): rate}
    )
    solver = pointwise_solver(model, engine="pallas")
    kwargs: dict[str, Any] = dict(
        initial="a",
        horizon=1,
        steps_per_unit=4096,
        record_every=1024,
        probability_duration_limit=cutoff,
    )
    decision = solver.explain(**kwargs)
    assert decision.stage_widths[-1] == width
    assert decision.carry_bytes_per_policy == (width * 2 + 1) * 4
    _check(solver.solve(**kwargs), model.solve(**kwargs))


@cuda
@pytest.mark.parametrize("resource", ["index", "expansion"])
def test_resource_rejection(resource):
    def rate(t, d, **kw):
        return kw["x"].sum(-1, keepdims=True)

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    forced = pointwise_solver(model, engine="pallas")
    kwargs: dict[str, Any]
    # Reject an oversized Full output while all operands are still small.
    if resource == "index":
        kwargs = dict(
            steps_per_unit=1024,
            x=jnp.ones((1024, 1)),
            probability=jact.probability.Full(),
        )
        reason = "32-bit indexing"
    else:
        kwargs = dict(steps_per_unit=2, x=jnp.ones((3, 4096)))
        reason = "scalar expansion"
    for fn in (forced.explain, forced.solve):
        with pytest.raises(ValueError, match=reason):
            fn("a", 1, **kwargs)


def test_duration_target_vector_and_contexts(compare):
    # A target is a policy vector, even when batch and grid widths differ.
    def amount(t, d, **kw):
        return kw["surface"]

    def target_amount(t, d, **kw):
        return kw["surface"][:, 0]

    model = jact.Model(
        states=("live", "out"),
        transitions={("live", "out"): lambda t, d, **kw: kw["surface"] * 0.1},
        derived={"base": lambda contract: contract["scale"][:, None]},
    )
    declaration = model.state_space.cashflows(
        {
            "rate": cf.StateRate({"live": amount}),
            "scheduled": cf.ScheduledEvent(
                when=lambda **kw: 0.25, payments={"live": amount}
            ),
            **{
                name: cf.DurationEvent(
                    at_durations={"live": duration},
                    payments={"live": target_amount},
                )
                for name, duration in (("early", 0.25), ("late", 0.625))
            },
        },
        derived={"surface": lambda basis, time_factor: basis * time_factor},
    )
    compare(
        model,
        initial="live",
        horizon=1,
        steps_per_unit=8,
        initial_duration=jnp.array([0.0, 0.125, 0.5]),
        cashflows=declaration,
        intensity_duration_limit=0.125,
        payment_duration_limit=0.4,
        probability_duration_limit=0.3,
        contract={"scale": jnp.array([1.0, 2.0, 3.0])},
        derived={"basis": lambda d, base: base + d, "time_factor": lambda t: 1 + t},
    )


def test_midpoint_point_matches_derived_and_inline_duration(compare):
    def hazard(t, d, **kw):
        return 0.1 + kw["jump"]

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): hazard},
        derived={"jump": lambda d: jnp.where(d > 0.225, 1.0, 0.0)},
    )
    declaration = model.state_space.cashflows(
        {
            "derived": cf.StateRate({"a": hazard}),
            "inline": cf.StateRate({"a": lambda t, d, **kw: 0.1 + (d > 0.225)}),
        }
    )
    args: dict[str, Any] = dict(
        initial="a",
        horizon=1,
        steps_per_unit=12,
        initial_duration=0.1,
        cashflows=declaration,
    )
    raw: Any = model.solve(**args).cashflows
    np.testing.assert_array_equal(raw["raw"]["derived"], raw["raw"]["inline"])
    compare(model, **args)


@cuda
@pytest.mark.parametrize("limit", [None, 0.1])
def test_invalid_point_and_compact_grid_broadcasts(limit):
    # With no cutoff the grid passes and the point fails. With a cutoff
    # even the grid cannot broadcast. A singleton trace accepts both.
    def rate(t, d, **kw):
        return kw["x"][None, :]

    model = jact.Model(states=("a", "b"), transitions={("a", "b"): rate})
    forced = pointwise_solver(model, engine="pallas")
    for solve in (model.solve, forced.explain, forced.solve):
        with pytest.raises(ValueError, match="broadcast"):
            solve("a", 1, 4, x=jnp.ones(4), intensity_duration_limit=limit)


@cuda
@pytest.mark.parametrize("declared", [None, ("b", "a")])
def test_negative_and_out_of_range_indices_under_jit(declared):
    model = jact.Model(
        states=("a", "b", "c"), transitions={("a", "b"): lambda t, d, **kw: 0.1}
    )
    solver = pointwise_solver(model, engine="pallas")

    def project(x):
        initial = jact.InitialDistribution.per_individual(x, initial_states=declared)
        return solver.solve(initial, 1, 2).probability

    compiled = jax.jit(project)
    for invalid in (-1, len(declared or model.state_space.states)):
        indices = jnp.array([0, invalid])
        with pytest.raises(ValueError, match="initial-state set"):
            project(indices)
        with pytest.raises(RuntimeError, match="initial-state set"):
            jax.block_until_ready(compiled(indices))


@pytest.mark.parametrize("declared", [None, ("a", "b")])
@pytest.mark.parametrize("names", [True, False])
def test_per_policy_starts_in_author_order(compare, declared, names):
    space = jact.StateSpace(
        ("out", "b", "unused", "a"),
        [("a", "b"), ("a", "out"), ("b", "out")],
    )

    def exits(t, d, **kw):
        return jnp.stack((0.2 + d, 0.4 + d))

    model = space.build(
        exits={"a": exits}, transitions={("b", "out"): lambda t, d, **kw: 0.5}
    )
    duration = jnp.array([0.0, 0.5, 0.25])
    indices = jnp.array([3, 1, 3] if declared is None else [0, 1, 0])
    initial = space.initial_per_individual(
        state_names=("a", "b", "a") if names else None,
        state_indices=None if names else indices,
        initial_states=declared,
        duration=duration,
    )
    expected = model.solve(initial, 1, 4)
    assert expected.states == (space.states if declared is None else ("b", "a", "out"))
    np.testing.assert_array_equal(
        expected.probability[0, :, expected.states.index("a")], [1, 0, 1]
    )
    compare(model, initial=initial, horizon=1, steps_per_unit=4)
    if declared is None and not names:
        compare(
            model,
            initial=indices,
            initial_duration=duration,
            horizon=1,
            steps_per_unit=4,
        )


@pytest.mark.parametrize("normalise", [True, False])
def test_grouped_mixture_mass_and_reduction(compare, normalise):
    def rates(t, d, **kw):
        return jnp.stack((0.5 + d, 0.1 + d, 0.3 + d))

    model = jact.Model(
        states=("out", "b", "unused", "a"),
        groups={rates: [("a", "out"), ("b", "out"), ("a", "b")]},
    )
    initial = model.state_space.initial_distribution(
        {
            "a": {"mass": jnp.array([0.0, 0.4, 1.5]), "duration": 0.125},
            "b": {"mass": jnp.array([0.5, 0.6, 0.0]), "duration": 0.25},
        },
        normalise=normalise,
    )
    compare(
        model,
        mass=1.0 if normalise else [0.5, 1.0, 1.5],
        initial=initial,
        horizon=1,
        steps_per_unit=8,
    )


def test_input_trees_and_broadcast_axes(compare):
    # Scalar, singleton vector, singleton matrix, duration vector, duration row,
    # policy column and full surface are all legal on the logical grid.
    rates = [
        lambda t, d, **kw: kw["config"]["rate"],
        lambda t, d, **kw: jnp.ones(1) * 0.1,
        lambda t, d, **kw: jnp.ones((1, 1)) * 0.1,
        lambda t, d, **kw: 0.1 + d[0],
        lambda t, d, **kw: 0.1 + d,
        lambda t, d, **kw: kw["scale"][:, None],
        lambda t, d, **kw: kw["scale"][:, None] + d,
    ]
    # A duration vector applies to the grid only. The source has no point.
    model = jact.Model(
        states=("start", "a", *(str(i) for i in range(1, len(rates)))),
        transitions={
            ("start", "a"): lambda t, d, **kw: 0.3,
            **{("a", str(i) if i else "start"): fn for i, fn in enumerate(rates)},
        },
    )
    compare(
        model,
        initial="start",
        horizon=1,
        steps_per_unit=5,
        config={"rate": 0.1, "empty": {}},
        scale=(0.2, 0.3, 0.4),
    )


def test_scalar_and_empty_trees_do_not_define_batch(compare):
    model = jact.Model(
        states=("a", "out"),
        transitions={("a", "out"): lambda t, d, **kw: kw["risk"] + d},
        derived={"risk": lambda params, factor=0.5: params["rate"] * factor},
    )
    for extra in ({}, {"factor": 0.125}):
        compare(
            model,
            initial="a",
            horizon=1,
            steps_per_unit=4,
            params={"rate": 0.1, "empty": {}},
            **extra,
        )


def test_nested_fitted_activations_and_policy_matrices(compare):
    bias = jnp.array([-0.25, 0.125], dtype=jnp.float32)

    @jax.jit
    def network(x, matrices):
        y = jnp.matmul(x, matrices, precision="highest") + bias
        return jax.nn.softplus(y[..., 0]) + jax.nn.relu(y[..., 1])

    def rate(t, d, **kw):
        base = kw["age"][:, None] + t + d
        return network(jnp.stack([base, jnp.square(base)], -1), kw["matrices"])

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): rate, ("b", "a"): rate},
    )
    compare(
        model,
        initial="a",
        horizon=1,
        steps_per_unit=8,
        age=jnp.array([-1.0, 0.1, 0.8]),
        matrices=jnp.linspace(-0.25, 0.35, 12).reshape(3, 2, 2),
    )


def test_feature_reductions_dynamic_windows_and_clock_branches(compare):
    table = jnp.array([0.25, 0.75, 0.5, 0.125])

    @jax.jit
    def tariff(t):
        # The solver clock is scalar and shared by all policies.
        offset = jnp.floor(8 * t).astype(jnp.int32) - 2
        window = jax.lax.dynamic_slice(table, (offset,), (2,))
        return jax.lax.cond(
            t < 0.5,
            lambda x: (x.min(), 2 * x.max()),
            lambda x: (x.max(), x.prod()),
            window,
        )

    def rate(t, d, **kw):
        x = kw["features"]
        lo, hi = tariff(t)
        mask = (x > 0).any(-1) & (x < 3).all(-1)
        spread = x.max(-1) - x.min(-1)
        value = jnp.where(mask, lo + spread, hi + x.prod(-1))
        return 0.01 * (value[:, None] + jnp.ceil(d))

    model = jact.Model(
        states=("a", "b"),
        transitions={("a", "b"): rate, ("b", "a"): rate},
    )
    compare(
        model,
        initial="a",
        horizon=1,
        steps_per_unit=8,
        features=jnp.array([[1.0, 0.5, 2.0], [0.0, 0.0, 0.0], [2.0, 3.0, 4.0]]),
    )


@cuda
def test_nested_failure_names_payment_before_launch():
    @jax.jit
    def bad(t, d):
        return jax.lax.cond(t < 0.5, lambda x: x, jnp.arctan, d)

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): lambda t, d, **kw: 0.1}
    )
    declaration = model.state_space.cashflows({"bonus": cf.StateRate({"a": bad})})
    solver = pointwise_solver(model, engine="pallas")
    for run in (solver.explain, solver.solve):
        with pytest.raises(ValueError, match="StateRate.*bonus.*operation 'atan'"):
            run("a", 1, 4, cashflows=declaration)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("mode", ["eager", "jit_map", "map_jit", "nested"])
def test_mapped_forward_solves(mode):
    # The scenario dimension is independent of the three policies. Mapping
    # captures, scalar fields and nonleading policy axes exercises both
    # batched and shared operands in the same multi-stage executable.
    def project(x, initial, factor, engine):
        def rate(t, d, **kw):
            return factor * jnp.exp(-d) + kw["x"][:, None]

        model = jact.Model(
            states=("a", "b"), transitions={("a", "b"): rate, ("b", "a"): rate}
        )
        solver = pointwise_solver(model, engine=engine)
        return solver.solve(
            initial,
            1,
            65,
            record_every=5,
            x=x,
            initial_duration=jnp.arange(3) / 4,
            cashflows=model.state_space.cashflows({"rate": cf.StateRate({"b": rate})}),
            cashflow_views={"raw": cf.Raw(), "total": cf.Total(terminal=True)},
        )

    def mapped(engine):
        def one(x, initial, factor):
            return project(x, initial, factor, engine)

        fn = jax.jit(one) if mode == "map_jit" else one
        batch = jax.vmap(fn, in_axes=(1, 0, None))
        if mode == "nested":
            batch = jax.vmap(batch, in_axes=(None, None, 0))
        return jax.jit(batch) if mode in ("jit_map", "nested") else batch

    x = jnp.arange(6, dtype=jnp.float32).reshape(3, 2) / 8
    initial = jnp.array([[0, 0, 1], [1, 0, 1]])
    scale = jnp.array([0.3, 0.1]) if mode == "nested" else jnp.float32(0.3)
    args = x, initial, scale
    run = mapped("pallas")
    _check(run(*args), mapped("jax")(*args))
    if mode == "jit_map":
        assert (
            "stablehlo.custom_call @__gpu$xla.gpu.triton"
            in jax.jit(run).lower(*args).as_text()
        )

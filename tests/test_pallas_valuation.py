"""Reconcile one recurrent disability valuation before changing output planning."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact import probability as pr
from jact.experimental import pointwise_solver

STATES = ("healthy", "disabled", "dead")
DURATIONS = np.array([0.0, 0.25, 0.07, 0.58], dtype=np.float32)
DISABLED = np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32)
DATES = np.array([0.0, 64 / 12 + 0.02, 6.0, -1.0], dtype=np.float32)


def discount(t, **kw):
    return jnp.exp(-0.03 * t)


@pytest.fixture(scope="module", params=[None, 0.5], ids=["full_history", "compressed"])
def valuation(request):
    model = jact.Model(
        states=("dead", "healthy", "unused", "disabled"),
        transitions={
            ("healthy", "disabled"): lambda t, d, **kw: 0.24,
            ("disabled", "healthy"): lambda t, d, **kw: 0.35 + 0.2 * d,
            ("disabled", "dead"): lambda t, d, **kw: 0.08,
        },
    )
    space = model.state_space
    initial = space.initial_distribution(
        {
            "disabled": {"mass": DISABLED, "duration": DURATIONS},
            "healthy": {"mass": 1 - DISABLED, "duration": 0.17},
        }
    )

    def unit(t, d, **kw):
        return 1.0

    payments = space.cashflows(
        {
            "income": cf.StateRate({"disabled": cf.Scaled("exposure")}),
            "fee": cf.StateRate(
                {"disabled": cf.Scaled("exposure", weight=lambda t, **kw: -0.1 * t)}
            ),
            "death": cf.TransitionLump({("disabled", "dead"): unit}),
            "bonus": cf.ScheduledEvent(
                when=lambda **kw: kw["date"],
                payments={"healthy": lambda t, d, **kw: 1 + t},
            ),
            "wait": cf.DurationEvent(
                at_durations={"disabled": 0.25}, payments={"disabled": unit}
            ),
            "unused": cf.StateRate({"unused": unit}),
        },
        cores={"exposure": unit},
    )
    # With uncompressed marginal output the last year spans two GPU stages.
    args = dict(
        initial=initial,
        horizon=6,
        steps_per_unit=12,
        probability_duration_limit=request.param,
    )
    return model, args, payments


@pytest.fixture(scope="module")
def monthly(valuation):
    """Use only the probability path. Reconstruct payments from pre-step mass."""
    model, args, _ = valuation
    result = jax.device_get(model.solve(**args, probability=pr.Full()))
    assert result.states == STATES and result.cashflows is None
    full = result.probability
    grid, points = full["density"], full["point_mass"]
    compressed = args["probability_duration_limit"] is not None
    width = 7 if compressed else 72
    assert grid.shape == (73, 4, 3, width)
    assert set(points) == {"healthy", "disabled"}
    continuous = grid.sum(-1)
    if compressed:
        assert np.any(full["tail"]["mass"][-1, :, 1] > 0)
        np.testing.assert_array_equal(full["tail"]["duration"], 0.5)
        continuous += full["tail"]["mass"]
    else:
        assert "tail" not in full
    occupancy = continuous.copy()
    for i, state in enumerate(STATES[:2]):
        occupancy[:, :, i] += points[state]
    np.testing.assert_allclose(occupancy.sum(-1), 1, atol=1e-5, rtol=0)

    # The linear recovery hazard integrates exactly along each initial point.
    time = np.arange(73)[:, None] / 12
    survival = np.exp(-(0.43 + 0.2 * DURATIONS) * time - 0.1 * time**2)
    np.testing.assert_allclose(points["disabled"], DISABLED * survival, rtol=3e-5)
    left = time[:-1]
    mid = left + 1 / 24

    def half_survival(duration):
        return np.exp(-(0.43 + 0.2 * duration) / 24)

    # Existing cohorts contribute a whole step at midpoint survival.
    # Entrants contribute half a step after competing exits from disability.
    exposure = (grid[:-1, :, 1] * half_survival((np.arange(width) + 0.5) / 12)).sum(-1)
    if compressed:
        exposure += full["tail"]["mass"][:-1, :, 1] * half_survival(0.5)
    exposure += points["disabled"][:-1] * half_survival(DURATIONS + mid)
    arrivals = occupancy[:-1, :, 0] * -np.expm1(-0.24 / 12)
    exposure += 0.5 * arrivals * half_survival(1 / 24)
    income = exposure / 12

    # Only disability leads to death. This includes deaths of new entrants.
    death = np.diff(occupancy[:, :, 2], axis=0)
    assert death[0, 0] > 0
    bonus = np.zeros_like(income)
    bonus[0, 0] = 1
    bonus[64, 1] = occupancy[64, 1, 0] * (1 + 64 / 12)
    wait = grid[:-1, :, 1, 3].copy()
    # Starts exactly at the target, below it off-grid, and already past it.
    wait[0, 1] += points["disabled"][0, 1]
    wait[2, 2] += points["disabled"][2, 2]
    raw = dict(
        income=income,
        fee=-0.1 * mid * income,
        death=death,
        bonus=bonus,
        wait=wait,
        unused=np.zeros_like(income),
    )
    pv = (
        (income + raw["fee"] + death) * np.exp(-0.03 * mid)
        + (bonus + wait) * np.exp(-0.03 * left)
    ).sum(0)
    return full, continuous, occupancy, raw, pv


def annual(values):
    return values.reshape(6, 12, 4).sum(1)


def check(result, probability, cashflows):
    assert result.states == STATES
    expected = jact.ModelResult(STATES, probability, cashflows)
    assert jax.tree.structure(result) == jax.tree.structure(expected)
    for actual, reference in zip(
        jax.tree.leaves(result), jax.tree.leaves(expected), strict=True
    ):
        assert actual.shape == reference.shape and actual.dtype == jnp.float32
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference, rtol=3e-5, atol=1e-6)


@pytest.fixture(
    params=[
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu"
                    or "cuda"
                    not in jax.local_devices()[0].client.platform_version.lower(),
                    reason="requires CUDA",
                ),
            ],
        ),
    ]
)
def project(request, valuation):
    model, args, _ = valuation

    def solve(**kwargs):
        options: dict[str, Any] = dict(args, record_every=12, **kwargs)
        if request.param == "jax":
            return model.solve(date=DATES, **options)
        forced = pointwise_solver(model, engine="pallas")
        decision = forced.explain(date=DATES, **options)
        assert decision.engine == "pallas"
        lowered = jax.jit(lambda date: forced.solve(date=date, **options)).lower(DATES)
        result = lowered.compile()(DATES)
        leaves = jax.tree.leaves(result)
        assert decision.output_bytes == sum(x.nbytes for x in leaves)
        # A solve without leaves can be elided by the compiler.
        if leaves:
            calls = lowered.as_text().count(
                "stablehlo.custom_call @__gpu$xla.gpu.triton"
            )
            assert calls == len(decision.stage_widths) > 0
        return result

    return solve


@pytest.mark.parametrize(
    "output",
    [
        pr.StateProbability,
        pr.DensityProbability,
        pr.Density,
        pr.PointMass,
        pr.MarginalComponents,
        pr.Tail,
        pr.Full,
    ],
)
def test_annual_valuation(valuation, monthly, project, output):
    _, _, payments = valuation
    full, continuous, occupancy, raw, pv = monthly
    snapshots = {
        pr.StateProbability: occupancy,
        pr.DensityProbability: continuous,
        pr.Density: full["density"],
        pr.PointMass: full["point_mass"],
        pr.MarginalComponents: dict(density=continuous, point_mass=full["point_mass"]),
        pr.Tail: full.get(
            "tail",
            dict(mass=np.zeros_like(occupancy), duration=np.zeros_like(occupancy)),
        ),
        pr.Full: full,
    }
    views = dict(
        benefits=cf.Group(["income", "wait"]),
        fee=cf.Raw("fee"),
        absent=cf.Group(["unused"]),
        states=cf.ByState(),
        kinds=cf.ByKind(terminal=True),
        pv=cf.Total(weight=discount, terminal=True),
    )
    result = project(probability=output(), cashflows=payments, cashflow_views=views)
    rates = raw["income"] + raw["fee"]
    expected = dict(
        benefits=annual(raw["income"] + raw["wait"]),
        fee=annual(raw["fee"]),
        absent=np.zeros((6, 4)),
        states=dict(
            healthy=annual(raw["bonus"]),
            disabled=annual(rates + raw["death"] + raw["wait"]),
            dead=np.zeros((6, 4)),
        ),
        kinds=dict(
            state_rate=rates.sum(0),
            transition_lump=raw["death"].sum(0),
            scheduled_event=raw["bonus"].sum(0),
            duration_event=raw["wait"].sum(0),
        ),
        pv=pv,
    )
    check(result, jax.tree.map(lambda x: x[::12], snapshots[output]), expected)


def test_output_defaults_and_disabled(valuation, monthly, project):
    _, _, payments = valuation
    _, _, occupancy, raw, _ = monthly
    snapshots = occupancy[::12]
    default = {"raw": jax.tree.map(annual, raw)}
    check(project(), snapshots, None)
    check(project(cashflows=payments), snapshots, default)
    check(project(cashflows=payments, cashflow_views=None), snapshots, default)
    check(project(cashflows=payments, probability=None), None, default)
    check(project(cashflows=payments, cashflow_views={}), snapshots, {})
    check(project(cashflows=payments, cashflow_views={}, probability=None), None, {})
    check(project(probability=None), None, None)


def test_custom_reducer_sees_full_context(valuation, monthly):
    model, args, payments = valuation
    full, _, _, _, pv = monthly

    def inspect(state):
        disabled = state[1]
        return disabled.density, {
            "start": disabled.point_mass.d_0,
            "tail": None if disabled.tail is None else disabled.tail.mass,
        }

    options: dict[str, Any] = dict(
        args,
        probability=inspect,
        record_every=12,
        date=DATES,
        cashflows=payments,
        cashflow_views={"pv": cf.Total(weight=discount, terminal=True)},
    )
    expected = (
        full["density"][::12, :, 1],
        {
            "start": np.broadcast_to(DURATIONS, (7, 4)),
            "tail": full["tail"]["mass"][::12, :, 1] if "tail" in full else None,
        },
    )
    auto = pointwise_solver(model)
    assert auto.explain(**options).engine == "jax"
    check(model.solve(**options), expected, {"pv": pv})
    check(auto.solve(**options), expected, {"pv": pv})
    with pytest.raises(ValueError, match="Custom probability"):
        pointwise_solver(model, engine="pallas").solve(**options)


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_private_queries(valuation, monthly, engine):
    from jact._queries import (
        Exposure,
        Occupancy,
        Payments,
        TransitionCount,
        prepare_queries,
    )

    model, args, declaration = valuation
    _, _, occupancy, raw, pv = monthly
    selected = ("income", "bonus", "unused")
    queries = {
        "states": Payments(selected, "state"),
        "components": Payments(selected, "component"),
        "kinds": Payments(("death", "wait"), "kind", terminal=True),
        "weighted": Payments(weight=discount),
        "pv": Payments(weight=discount, terminal=True),
        "benefits": Payments(("income", "wait"), every=3),
    }
    solver = pointwise_solver(model, engine=engine)

    def solve(date):
        return solver._execute(
            *prepare_queries(
                model,
                **args,
                record_every=12,
                date=date,
                occupancy=Occupancy(),
                cashflows=declaration,
                payments=queries,
                measures={
                    "death": TransitionCount(("disabled", "dead"), every=8),
                    "deaths": TransitionCount(("disabled", "dead"), terminal=True),
                    "time": Exposure("disabled", every=72),
                },
            )
        )

    lowered = jax.jit(solve).lower(DATES)
    if engine == "pallas":
        assert "stablehlo.custom_call @__gpu$xla.gpu.triton" in lowered.as_text()
    executable = lowered.compile()
    result = executable(DATES)
    zero = np.zeros((6, 4))
    reference = model.solve(
        **args,
        record_every=12,
        date=DATES,
        cashflows=declaration,
        cashflow_views={"weighted": cf.Total(weight=discount)},
    )
    check(
        result,
        occupancy[::12],
        dict(
            states=dict(
                healthy=annual(raw["bonus"]), disabled=annual(raw["income"]), dead=zero
            ),
            components=dict(
                income=annual(raw["income"]), bonus=annual(raw["bonus"]), unused=zero
            ),
            kinds=dict(
                state_rate=zero[0],
                transition_lump=raw["death"].sum(0),
                scheduled_event=zero[0],
                duration_event=raw["wait"].sum(0),
            ),
            death=raw["death"].reshape(9, 8, 4).sum(1),
            deaths=raw["death"].sum(0),
            time=raw["income"].sum(0, keepdims=True),
            weighted=reference.cashflows["weighted"],
            pv=pv,
            benefits=(raw["income"] + raw["wait"]).reshape(24, 3, 4).sum(1),
        ),
    )
    np.testing.assert_allclose(
        result.cashflows["weighted"].sum(0), pv, rtol=3e-5, atol=1e-6
    )
    changed = executable(np.ones_like(DATES))
    np.testing.assert_array_equal(changed.probability, result.probability)
    assert not np.allclose(changed.cashflows["pv"], pv)


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_duration_occupancy(valuation, monthly, engine):
    from jact._queries import Occupancy, prepare_queries

    model, args, _ = valuation
    full = monthly[0]
    solver = pointwise_solver(model, engine=engine)
    plan = prepare_queries(model, **args, occupancy=Occupancy(minimum_steps=6))
    result = solver._execute(*plan)
    expected = full["density"][..., 6:].sum(-1)
    if "tail" in full:
        expected += full["tail"]["mass"]
        with pytest.raises(ValueError, match="tail"):
            prepare_queries(model, **args, occupancy=Occupancy(minimum_steps=7))
    for name, duration in (("healthy", 0.17), ("disabled", DURATIONS)):
        eligible = duration >= (6 - np.arange(73)[:, None]) / 12
        expected[..., STATES.index(name)] += full["point_mass"][name] * eligible
    check(result, expected, None)


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_occupancy_schedules(valuation, monthly, engine):
    """Coprime intervals lower the base to one step without moving streams."""
    from jact._planning import OccupancySet
    from jact._queries import Occupancy, Payments, prepare_queries

    model, args, declaration = valuation
    full, _, occupancy, raw, _ = monthly
    restricted = full["density"][..., 6:].sum(-1)
    if "tail" in full:
        restricted += full["tail"]["mass"]
    for name, duration in (("healthy", 0.17), ("disabled", DURATIONS)):
        eligible = duration >= (6 - np.arange(73)[:, None]) / 12
        restricted[..., STATES.index(name)] += full["point_mass"][name] * eligible
    requests = {
        "annual": Occupancy(every=12),
        "eight": Occupancy(every=8),
        "settled": Occupancy(minimum_steps=6, every=3),
    }
    plan, inputs, placement = prepare_queries(
        model,
        **args,
        record_every=12,
        date=DATES,
        occupancy=requests,
        cashflows=declaration,
        payments={"income": Payments(("income",))},
    )
    assert isinstance(plan.probability, OccupancySet) and plan.record_every == 1
    assert [r.record_every for r in plan.probability_requirements() or ()] == [
        12,
        8,
        3,
    ]
    assert plan.views[0].every == 12
    assert plan.output_sizes(4) == (7 * 4 * 3, 10 * 4 * 3, 25 * 4 * 3, 6 * 4)
    solver = pointwise_solver(model, engine=engine)
    result = jax.jit(lambda: solver._execute(plan, inputs, placement))()
    check(
        result,
        dict(
            annual=occupancy[::12], eight=occupancy[::8], settled=restricted[::3]
        ),
        dict(income=annual(raw["income"])),
    )

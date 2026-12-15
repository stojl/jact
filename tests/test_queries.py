"""Private query semantics independent of the public output syntax."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import cashflows as cf
from jact._queries import Occupancy, Payments, prepare_queries
from jact.experimental import pointwise_solver


def unit(t, d, **kw):
    return 1.0


def unused(*args, **kwargs):
    raise AssertionError("Unselected payment or event clock evaluated")


@pytest.fixture
def case():
    model = jact.Model(states=("a", "b", "c"), transitions={("a", "b"): unit})
    payments = model.state_space.cashflows(
        {
            "skip": cf.ScheduledEvent(when=unused, payments={"a": unused}),
            "duration": cf.DurationEvent(
                at_durations={"b": unused}, payments={"b": unused}
            ),
            "rate": cf.StateRate({"a": unit, "b": lambda t, d, **kw: 2.0}),
            "exit": cf.TransitionLump({("a", "b"): unit}),
            "zero": cf.StateRate({"c": unused}),
        }
    )
    return model, dict(
        initial="a", horizon=2, steps_per_unit=4, record_every=2, cashflows=payments
    )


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
def test_pruning_and_attribution(case, engine):
    model, options = case
    solver = pointwise_solver(model, engine=engine)
    plan, inputs, placement = prepare_queries(
        model,
        **options,
        occupancy=Occupancy(),
        payments={
            "rate": Payments(("rate",), "state"),
            "exit": Payments(("exit",), "state"),
            "all": Payments(("rate", "exit"), "component"),
        },
    )
    assert len(plan.components) == 3
    assert all(not row.duration_targets for row in plan.rows)
    result = solver._execute(plan, inputs, placement)
    declaration = options["cashflows"]
    reference = model.solve(
        **dict(
            options,
            cashflows=model.state_space.cashflows(
                {name: declaration.component(name) for name in ("rate", "exit")}
            ),
        ),
        cashflow_views={"states": cf.ByState(), "raw": cf.Raw()},
    )
    assert result.states == reference.states
    np.testing.assert_allclose(result.probability, reference.probability, atol=1e-6)
    values = result.cashflows
    assert values is not None
    for name in ("rate", "exit"):
        np.testing.assert_allclose(
            values["all"][name], reference.cashflows["raw"][name], atol=1e-6
        )
    for state in result.states:
        np.testing.assert_allclose(
            values["rate"][state] + values["exit"][state],
            reference.cashflows["states"][state],
            atol=1e-6,
        )
    np.testing.assert_array_equal(values["exit"]["b"], 0)
    zero = solver._execute(
        *prepare_queries(
            model,
            **options,
            payments={
                "zero": Payments(("zero",), "state"),
            },
        )
    )
    assert zero.probability is None
    assert zero.cashflows is not None
    for value in jax.tree.leaves(zero.cashflows):
        np.testing.assert_array_equal(value, np.zeros((4, 1)))


def test_validation(case):
    model, options = case
    for selection in [("bad",), (), ("rate", "rate")]:
        with pytest.raises(ValueError):
            prepare_queries(model, **options, payments={"bad": Payments(selection)})
    with pytest.raises(ValueError, match="model.state_space"):
        prepare_queries(
            jact.Model(states=("a", "b"), transitions={("a", "b"): unit}),
            **options,
            occupancy=Occupancy(),
        )


@pytest.mark.parametrize("every", [None, 1, 4])
def test_gradient(case, every):
    model, options = case
    solver = pointwise_solver(model, engine="jax")

    def legacy(x):
        result = model.solve(
            **options,
            probability=None,
            cashflow_views={
                "x": cf.Raw(
                    "rate", weight=lambda t, **kw: kw["scale"] * t, terminal=True
                )
            },
            scale=x,
        )
        return jnp.sum(result.cashflows["x"])

    def combined(x):
        result = solver._execute(
            *prepare_queries(
                model,
                **options,
                payments={
                    "x": Payments(
                        ("rate",),
                        "state",
                        weight=lambda t, **kw: kw["scale"] * t,
                        terminal=every is None,
                        every=every,
                    )
                },
                scale=x,
            )
        )
        return sum(jnp.sum(leaf) for leaf in jax.tree.leaves(result.cashflows))

    np.testing.assert_allclose(
        jax.grad(combined)(2.0), jax.grad(legacy)(2.0), rtol=1e-6
    )


def test_measures_without_declaration():
    from jact._queries import Exposure, TransitionCount

    model = jact.Model(
        states=("a", "b", "out"),
        transitions={
            ("a", "b"): lambda t, d, **kw: 1e4,
            ("b", "out"): lambda t, d, **kw: 2.0,
        },
    )
    plan = prepare_queries(
        model,
        initial="a",
        horizon=1,
        steps_per_unit=1,
        measures={
            "entry": TransitionCount(("a", "b")),
            "jump": TransitionCount(("b", "out")),
            "time": Exposure("b", terminal=True),
        },
    )
    result = pointwise_solver(model, engine="jax")._execute(*plan)
    assert result.probability is None
    assert result.cashflows is not None
    assert isinstance(result.cashflows["entry"], jax.Array)
    assert isinstance(result.cashflows["jump"], jax.Array)
    assert isinstance(result.cashflows["time"], jax.Array)
    np.testing.assert_allclose(result.cashflows["entry"], [[1.0]])
    np.testing.assert_allclose(result.cashflows["jump"], [[-np.expm1(-1.0)]], rtol=1e-6)
    np.testing.assert_allclose(
        result.cashflows["time"], [0.5 * np.exp(-1.0)], rtol=1e-6
    )


def test_independent_shapes_and_invalid_schedules(case):
    from jact._queries import Exposure

    model, options = case
    plan, inputs, placement = prepare_queries(
        model,
        **options,
        occupancy=Occupancy(),
        payments={
            "rate": Payments(("rate",), every=1),
            "terminal": Payments(("rate",), terminal=True),
        },
        measures={"exposure": Exposure("b", every=4)},
    )
    assert plan.output_sizes(1) == (10, 8, 1, 2)
    result = pointwise_solver(model, engine="jax")._execute(plan, inputs, placement)
    assert sorted(x.size for x in jax.tree.leaves(result)) == [1, 2, 8, 10]
    for query in (
        Payments(every=0),
        Payments(every=3),
        Payments(terminal=True, every=2),
    ):
        with pytest.raises(ValueError, match="every"):
            prepare_queries(model, **options, payments={"invalid": query})
    with pytest.raises(ValueError, match="distinct"):
        prepare_queries(
            model, **options, payments={"x": Payments()}, measures={"x": Exposure("a")}
        )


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
def test_duration_threshold_precision(engine):
    from jax.experimental import enable_x64

    with enable_x64():
        cutoff = 1.0 / 12
        model = jact.Model(states=("a", "b"), transitions={("a", "b"): unit})
        initial = model.state_space.initial_at(
            "a",
            duration=jnp.array(
                [np.nextafter(cutoff, 0.0), cutoff, np.nextafter(cutoff, 1.0)]
            ),
        )
        plan = prepare_queries(
            model,
            initial=initial,
            horizon=1,
            steps_per_unit=12,
            occupancy=Occupancy(minimum_steps=2),
        )
        result = pointwise_solver(model, engine=engine)._execute(*plan)
        np.testing.assert_allclose(
            result.probability[1, :, 0],
            [0.0, np.exp(-cutoff), np.exp(-cutoff)],
            rtol=1e-12,
        )


def test_recurrent_count_is_not_first_exit_probability():
    from jact._queries import TransitionCount

    model = jact.Model(
        states=("a", "b"), transitions={("a", "b"): unit, ("b", "a"): unit}
    )
    plan = prepare_queries(
        model,
        initial="a",
        horizon=6,
        steps_per_unit=12,
        record_every=12,
        occupancy=Occupancy(),
        measures={
            "forward": TransitionCount(("a", "b"), every=3),
            "back": TransitionCount(("b", "a")),
            "total": TransitionCount(("a", "b"), terminal=True),
        },
    )
    result = pointwise_solver(model, engine="jax")._execute(*plan)
    assert result.cashflows is not None
    forward = result.cashflows["forward"]
    back = result.cashflows["back"]
    total = result.cashflows["total"]
    assert isinstance(forward, jax.Array)
    assert isinstance(back, jax.Array)
    assert isinstance(total, jax.Array)
    assert total.item() > 1
    np.testing.assert_allclose(forward.sum(0), total, rtol=2e-6)
    delta = forward.reshape(6, 4, 1).sum(1) - back
    np.testing.assert_allclose(
        delta,
        np.diff(result.probability[..., result.states.index("b")], axis=0),
        atol=1e-6,
    )

"""Private compiler experiment and payment selection invariants."""

from typing import Any

import jax
import numpy as np
import pytest

import jact
from benchmarks.benchmark_disability import automatic, errors, inputs, prepare, value
from jact import cashflows as cf
from jact._physical import storage
from jact._planning import prepare_solve


def test_scalar_and_prepared_valuation_gradients():
    data = inputs(3)

    def evaluate(mode):
        def objective(*args):
            result = value(mode, "jax", *args)
            assert result.cashflows is not None
            pv = result.cashflows["pv"]
            assert isinstance(pv, jax.Array)
            return pv.sum(), result

        return jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True))(
            *data
        )

    (_, reference), grads = evaluate("ordinary")
    for mode in ("pointwise", "manual", "automatic"):
        (_, result), actual = evaluate(mode)
        errors(reference, result)
        for expected, observed in zip(
            jax.tree.leaves(grads), jax.tree.leaves(actual), strict=True
        ):
            np.testing.assert_allclose(observed, expected, rtol=5e-5, atol=1e-3)


@pytest.mark.native_pallas
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA required")
def test_prepared_executable_reuse():
    x, prior, tables = inputs(17)
    lowered = jax.jit(lambda *args: value("automatic", "pallas", *args)).lower(
        x, prior, tables
    )
    assert "stablehlo.custom_call @__gpu$xla.gpu.triton" in lowered.as_text()
    exe = lowered.compile()
    outputs = []
    for rates in (tables, (*tables[:3], tables[3] + 0.3)):
        result = exe(x, prior, rates)
        errors(value("ordinary", "jax", x, prior, rates), result)
        outputs.append(result.cashflows["pv"])
    assert np.all(outputs[1] < outputs[0])


@pytest.mark.parametrize(
    "engine",
    [
        "jax",
        pytest.param(
            "pallas",
            marks=[
                pytest.mark.native_pallas,
                pytest.mark.skipif(
                    jax.default_backend() != "gpu", reason="CUDA required"
                ),
            ],
        ),
    ],
)
def test_retirement_payment_selection(engine):
    model = jact.Model(
        states=("working", "retired"),
        transitions={("working", "retired"): lambda t, d, **kw: 0.2},
    )
    space = model.state_space
    payments = space.cashflows(
        {
            "premium": cf.StateRate({"working": lambda t, d, **kw: 1.0}),
            "benefit": cf.DurationEvent(
                at_durations={"retired": 0.5},
                payments={"retired": lambda t, d, **kw: 10.0},
            ),
        }
    )
    args: dict[str, Any] = dict(
        initial="working", horizon=2, steps_per_unit=4, cashflows=payments
    )
    solver = jact.experimental.pointwise_solver(model, engine=engine)
    premium = {"premium": cf.Raw("premium")}
    selected = {**premium, "benefit": cf.Raw("benefit")}

    def run(views):
        kwargs = dict(**args, cashflow_views=views)
        plan, _, _ = prepare_solve(model, **kwargs)
        assert bool(plan.rows[1].duration_targets) == ("benefit" in views)
        assert (1 in storage(plan).marginal_states) == ("benefit" not in views)
        return solver.solve(**kwargs)

    before = run(premium)
    after = run(selected)
    np.testing.assert_allclose(before.probability, after.probability, atol=1e-6)
    np.testing.assert_allclose(before.cashflows["premium"], after.cashflows["premium"])
    # The first half of each new inflow ages by one cell immediately.
    flow = np.exp(-0.05 * np.arange(8)) * (-np.expm1(-0.05))
    expected = np.convolve(flow, [0.5, 0.5])
    np.testing.assert_allclose(
        after.cashflows["benefit"][:, 0], 10 * np.r_[0.0, 0.0, expected[:6]], rtol=2e-6
    )
    with pytest.raises(ValueError):
        solver.solve(**args, cashflow_views={"bad": cf.Raw("missing")})


def test_preparation_domains():
    data = inputs(5)
    operands = automatic(*data).operands
    assert tuple(x.shape for x in operands) == ((5,), (5, 360), (360,), (5, 360))
    for actual, expected in zip(operands, prepare(*data), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

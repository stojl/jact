"""Payment layouts of forced Pallas against the JAX reference.

The private ``reassociate`` hook of ``_pallas.solve`` sums eligible grid,
initial point and arrival terms over steps before applying their rates.
Eligibility is read from the traced program, so the same model mixes
projected tasks with tasks that must stay in the step loop. The private
``chunk_payments`` hook evaluates grid payment rates a few lanes at a time;
``chunk_hazards`` keeps the cohorts in memory and evaluates every grid output
that way.
"""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jact
from jact import _pallas
from jact import cashflows as cf
from jact._projection import clock_outputs
from jact.experimental import pointwise_solver
from jact.queries import Occupancy, Payments

cuda = pytest.mark.skipif(
    jax.default_backend() != "gpu"
    or "cuda" not in jax.local_devices()[0].client.platform_version.lower(),
    reason="requires CUDA",
)


# Follow JAX_ENABLE_X64, so the same tests cover both precisions.
DTYPE = jax.dtypes.canonicalize_dtype(np.float64)
DURATIONS = np.array([0.0, 0.25, 0.07, 0.58], dtype=DTYPE)
DISABLED = np.array([0.0, 0.25, 0.5, 1.0], dtype=DTYPE)
DATES = np.array([0.0, 64 / 12 + 0.02, 6.0, -1.0], dtype=DTYPE)


def discount(t, **kw):
    return jnp.exp(-0.03 * t)


def unit(t, d, **kw):
    return 1.0


def benefit(t, d, **kw):
    return 1.0 + 0.2 * jnp.exp(-d)


def model():
    # Healthy leaves at a constant rate, so it keeps no duration grid.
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
    payments = space.cashflows(
        {
            "benefit": cf.StateRate({"disabled": benefit}),
            "policy": cf.StateRate(
                {"disabled": lambda t, d, **kw: (1.0 + 0.1 * kw["date"][:, None]) * d}
            ),
            "indexed": cf.StateRate({"disabled": lambda t, d, **kw: 1.0 + 0.02 * t}),
            "income": cf.StateRate({"disabled": cf.Scaled("exposure")}),
            "fee": cf.StateRate(
                {"disabled": cf.Scaled("exposure", weight=lambda t, **kw: -0.1 * t)}
            ),
            "premium": cf.StateRate({"healthy": lambda t, d, **kw: -0.3}),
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
    return model, initial, payments


# Disabled starts at exact initial points and receives arrivals, so the
# projected rate and lump also sum point and entry exposure.
PROJECTED = {"benefit", "policy", "death"}
REJECTED = {
    "indexed": "The rate reads the clock.",
    "income": "A component weight reads the clock.",
    "premium": "The state has no duration grid.",
    "bonus": "Event payments are sampled once, not on the grid.",
    "wait": "Event payments are sampled once, not on the grid.",
}
# The unreachable state's payment is pruned before tracing.


def run(payments, reassociate, chunk=None, hazards=None, rows=1, **options):
    """Query on forced Pallas or JAX. Return the result and the projection.

    ``rows`` is the number of projected rates from which an exposure row
    pays in a sweep with the cohorts in memory.
    """
    model_, initial, flows = model()
    engine = "jax" if reassociate is None else "pallas"
    solver = pointwise_solver(model_, engine=engine)
    found = []

    def solve(date):
        result = solver.query(
            initial=initial,
            horizon=6,
            steps_per_unit=12,
            record_every=12,
            cashflows=flows,
            occupancy=Occupancy(),
            payments=payments,
            date=date,
            **options,
        )
        return result.occupancy, result.payments

    hook = partial(
        _pallas.solve,
        reassociate=bool(reassociate),
        diagnostics=found,
        chunk_payments=chunk,
        chunk_hazards=hazards,
    )
    with (
        patch.object(_pallas, "solve", hook),
        patch.object(_pallas, "PROJECTED_TASKS", rows),
    ):
        result = jax.device_get(jax.jit(solve)(DATES))
    return result, (found[-1] if found else None)


def by_label(projection):
    """Component name of each task, from its payment label."""
    names = {}
    for task, label in projection.labels.items():
        matches = [name for name in (*PROJECTED, *REJECTED) if repr(name) in label]
        assert len(matches) == 1, label
        names[task] = matches[0]
    return names


def check(expected, actual):
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        assert np.isfinite(b).all()
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=1e-6)


BY_COMPONENT = {
    "pv": Payments(weight=discount, terminal=True, group_by="component"),
}


def test_clock_outputs_follow_traced_dependencies():
    """Inputs are (t, d, *prepared, *policy). Clock layouts count as time."""

    def cell(t, d, prepared, age):
        inner = jax.jit(lambda x, y: x * y)
        return (
            d * age,
            inner(t, d),
            prepared[0] + d,
            prepared[1] * age,
            jnp.where(t > 1.0, d, 0.0),
            jnp.float32(1.0),
        )

    expr = jax.make_jaxpr(cell)(0.0, 0.0, (0.0, 0.0), 0.0)
    assert clock_outputs(expr.jaxpr, ("duration", "policy_time")) == (
        False,
        True,
        False,
        True,
        True,
        False,
    )


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"probability_duration_limit": 0.5},
        {"payment_duration_limit": 1.0},
        {"intensity_duration_limit": 2.0, "probability_duration_limit": 0.5},
    ],
    ids=["full", "compressed", "payment-limit", "both-limits"],
)
def test_projection_matches_reference(limits):
    expected, _ = run(BY_COMPONENT, None, **limits)
    ordinary, none = run(BY_COMPONENT, False, **limits)
    actual, projection = run(BY_COMPONENT, True, **limits)
    assert none is None
    check(expected, ordinary)
    check(expected, actual)
    assert projection is not None
    names = by_label(projection)
    assert {names[task] for task in projection.tasks} == PROJECTED
    assert {names[task]: reason for task, reason in projection.rejected.items()} == (
        REJECTED
    )


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("reassociate", [False, True], ids=["strict", "projected"])
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"probability_duration_limit": 0.5},
        {"payment_duration_limit": 1.0},
        {"intensity_duration_limit": 2.0, "probability_duration_limit": 0.5},
    ],
    ids=["full", "compressed", "payment-limit", "both-limits"],
)
def test_chunked_payments_match_reference(limits, reassociate):
    # Grid rates, transition lumps and events, with or without projection.
    payments = dict(
        BY_COMPONENT, kinds=Payments(weight=discount, terminal=True, group_by="kind")
    )
    expected, _ = run(payments, None, **limits)
    actual, _ = run(payments, reassociate, chunk=True, **limits)
    check(expected, actual)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize("reassociate", [False, True], ids=["strict", "projected"])
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"probability_duration_limit": 0.5},
        {"payment_duration_limit": 1.0},
        {"intensity_duration_limit": 2.0, "probability_duration_limit": 0.5},
    ],
    ids=["full", "compressed", "payment-limit", "both-limits"],
)
def test_chunked_hazards_match_reference(limits, reassociate):
    # Cohorts in memory: grid rates, lumps, both events and projected exposure.
    payments = dict(
        BY_COMPONENT, kinds=Payments(weight=discount, terminal=True, group_by="kind")
    )
    expected, _ = run(payments, None, **limits)
    actual, projection = run(payments, reassociate, hazards=True, **limits)
    check(expected, actual)
    if reassociate:
        assert projection is not None
        assert {by_label(projection)[task] for task in projection.tasks} == PROJECTED


@cuda
@pytest.mark.native_pallas
def test_sweep_keeps_rates_of_rows_that_do_not_pay():
    # Each disabled row serves at most two rates, below the default.
    expected, _ = run(BY_COMPONENT, None)
    actual, projection = run(
        BY_COMPONENT, True, hazards=True, rows=_pallas.PROJECTED_TASKS
    )
    check(expected, actual)
    assert projection is not None and not projection.tasks
    reason = "Too few rates share the exposure row to pay for its traffic."
    names = by_label(projection)
    assert {names[t] for t, r in projection.rejected.items() if r == reason} == (
        PROJECTED
    )


@cuda
@pytest.mark.native_pallas
def test_projection_shares_one_view_weight():
    # Several terminal views share the same weight object.
    payments = dict(
        BY_COMPONENT,
        total=Payments(weight=discount, terminal=True),
        kinds=Payments(weight=discount, terminal=True, group_by="kind"),
    )
    expected, _ = run(payments, None)
    actual, projection = run(payments, True)
    check(expected, actual)
    assert projection is not None and len(projection.tasks) == len(PROJECTED)


@cuda
@pytest.mark.native_pallas
@pytest.mark.parametrize(
    "payments, reason",
    [
        (
            dict(BY_COMPONENT, annual=Payments(weight=discount, group_by="component")),
            "A streamed view needs the payment in every interval.",
        ),
        (
            dict(BY_COMPONENT, plain=Payments(terminal=True)),
            "Views do not share one weight.",
        ),
    ],
    ids=["streamed", "weights"],
)
def test_projection_rejects_views(payments, reason):
    expected, _ = run(payments, None)
    actual, projection = run(payments, True)
    check(expected, actual)
    assert projection is not None and not projection.tasks
    assert set(projection.rejected.values()) == {reason}

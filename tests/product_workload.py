"""Group income protection, in array-aware and pointwise form.

The structure follows a common group income protection product: a
13-week deferred period, a replacement benefit of 75% of escalating salary
less a state offset, a premium waived during claims, a lump sum on death in
service and cover ceasing at each member's expiry age. Recovery falls
steeply with claim duration and the disabled carry a mortality loading that
runs off with duration.

The parameters are illustrative. They are shaped like published claim
inception and termination experience but are not fitted to any insurer's
data.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import jact
from jact import cashflows as cf
from jact.experimental import Shared, pointwise

DEFERRED = 0.25
REPLACEMENT = 0.75
ESCALATION = 0.03
STATE_OFFSET = 0.12
PREMIUM_RATE = 0.012
DEATH_MULTIPLE = 4.0

AGES = jnp.array([20.0, 30.0, 40.0, 50.0, 55.0, 60.0, 65.0, 70.0])
# Claim inception per year by age, before occupation loading.
INCEPTION = jnp.array([0.0020, 0.0028, 0.0045, 0.0080, 0.0115, 0.0160, 0.0220, 0.0300])
CLAIM_DURATIONS = jnp.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
# Recovery per year by claim duration.
RECOVERY = jnp.array([4.0, 2.2, 1.1, 0.45, 0.18, 0.06, 0.03])
OCCUPATION = jnp.array([0.85, 1.0, 1.35, 1.9])

STATES = ("active", "disabled", "dead")


def tables(dtype=jnp.float32) -> dict[str, jnp.ndarray]:
    return {
        "inception": INCEPTION.astype(dtype),
        "recovery": RECOVERY.astype(dtype),
        "occupation": OCCUPATION.astype(dtype),
    }


def portfolio(n: int, dtype=jnp.float32, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    age = rng.uniform(22.0, 60.0, n)
    classes = rng.integers(0, 4, n)
    return dict(
        age=jnp.asarray(age, dtype),
        expiry=jnp.asarray(np.where(rng.uniform(size=n) < 0.7, 65.0, 67.0), dtype),
        salary=jnp.asarray(rng.lognormal(10.6, 0.35, n), dtype),
        female=jnp.asarray(rng.uniform(size=n) < 0.45, dtype),
        occupation=jnp.asarray(np.eye(4)[classes], dtype),
        claim_duration=jnp.asarray(rng.uniform(0.0, 3.0, n), dtype),
        claim_share=jnp.asarray(rng.uniform(0.0, 0.08, n), dtype),
    )


def _gompertz(age, female):
    return 0.00022 * jnp.exp(0.085 * (age - 20.0)) * (1.0 - 0.35 * female)


# --- pointwise form: one member at one time and claim duration -------------


@pointwise
def _attained(t, age):
    return age + t


@pointwise
def _covered(t, age, expiry):
    return (age + t < expiry).astype(jnp.result_type(age))


@pointwise
def _benefit(t, salary):
    return REPLACEMENT * salary * jnp.exp(ESCALATION * t) - STATE_OFFSET * salary


@pointwise
def _inception(t, d, *, attained, covered, occupation, female, rates):
    load = jnp.sum(occupation * rates["occupation"]) * (1.0 + 0.25 * female)
    return covered * load * jnp.interp(attained, AGES, rates["inception"])


@pointwise
def _recovery(t, d, *, attained, covered, rates):
    age_effect = jnp.exp(-0.02 * (attained - 40.0))
    return covered * age_effect * jnp.interp(d, CLAIM_DURATIONS, rates["recovery"])


@pointwise
def _active_death(t, d, *, attained, female):
    return _gompertz(attained, female)


@pointwise
def _disabled_death(t, d, *, attained, female):
    return _gompertz(attained, female) * (1.0 + 4.0 * jnp.exp(-1.5 * d))


def pointwise_model() -> tuple[jact.Model, cf.CashflowDeclaration]:
    model = jact.Model(
        states=STATES,
        transitions={
            ("active", "disabled"): _inception,
            ("disabled", "active"): _recovery,
            ("active", "dead"): _active_death,
            ("disabled", "dead"): _disabled_death,
        },
        derived={"attained": _attained, "covered": _covered},
    )
    flows = model.state_space.cashflows(
        {
            "benefit": cf.StateRate(
                {
                    "disabled": pointwise(
                        lambda t, d, *, benefit, covered: (
                            benefit * covered * (d >= DEFERRED)
                        )
                    )
                }
            ),
            "premium": cf.StateRate(
                {
                    "active": pointwise(
                        lambda t, d, *, salary, covered: (
                            -PREMIUM_RATE * salary * covered
                        )
                    )
                }
            ),
            "death": cf.TransitionLump(
                {
                    ("active", "dead"): pointwise(
                        lambda t, d, *, salary, covered: (
                            DEATH_MULTIPLE * salary * covered
                        )
                    )
                }
            ),
        },
        derived={"benefit": _benefit},
    )
    return model, flows


# --- array-aware form: the same model written for whole arrays -------------


def _array_inception(t, d, *, attained, covered, occupation, female, **kw):
    load = (occupation @ OCCUPATION) * (1.0 + 0.25 * female)
    return (covered * load * jnp.interp(attained, AGES, INCEPTION))[:, None]


def _array_recovery(t, d, *, attained, covered, **kw):
    age_effect = jnp.exp(-0.02 * (attained - 40.0))
    return (covered * age_effect)[:, None] * jnp.interp(d, CLAIM_DURATIONS, RECOVERY)


def _array_active_death(t, d, *, attained, female, **kw):
    return _gompertz(attained, female)[:, None]


def _array_disabled_death(t, d, *, attained, female, **kw):
    return _gompertz(attained, female)[:, None] * (1.0 + 4.0 * jnp.exp(-1.5 * d))


def array_model() -> tuple[jact.Model, cf.CashflowDeclaration]:
    model = jact.Model(
        states=STATES,
        transitions={
            ("active", "disabled"): _array_inception,
            ("disabled", "active"): _array_recovery,
            ("active", "dead"): _array_active_death,
            ("disabled", "dead"): _array_disabled_death,
        },
        derived={
            "attained": lambda t, age: age + t,
            "covered": lambda t, age, expiry: (age + t < expiry).astype(age.dtype),
        },
    )
    flows = model.state_space.cashflows(
        {
            "benefit": cf.StateRate(
                {
                    "disabled": lambda t, d, *, benefit, covered, **kw: (
                        (benefit * covered)[:, None] * (d >= DEFERRED)
                    )
                }
            ),
            "premium": cf.StateRate(
                {
                    "active": lambda t, d, *, salary, covered, **kw: (
                        -PREMIUM_RATE * salary * covered
                    )[:, None]
                }
            ),
            "death": cf.TransitionLump(
                {
                    ("active", "dead"): lambda t, d, *, salary, covered, **kw: (
                        DEATH_MULTIPLE * salary * covered
                    )[:, None]
                }
            ),
        },
        derived={
            "benefit": lambda t, salary: (
                REPLACEMENT * salary * jnp.exp(ESCALATION * t) - STATE_OFFSET * salary
            )
        },
    )
    return model, flows


def solve(
    form: str,
    inputs: dict[str, Any],
    rates: dict[str, Any] | None = None,
    *,
    horizon: int = 10,
    steps_per_unit: int = 12,
    engine: str | None = None,
    prepare: bool = False,
    **options: Any,
):
    """Value the portfolio. ``rates`` are the shared tables of the pointwise form.

    ``engine`` solves through ``pointwise_solver`` with that engine and
    ``prepare``; by default the pointwise form uses ``model.solve``.
    """
    pw = form == "pointwise"
    model, flows = pointwise_model() if pw else array_model()
    dtype = inputs["age"].dtype
    initial = model.state_space.initial_distribution(
        {
            "active": {"mass": 1.0 - inputs["claim_share"], "duration": 0.0},
            "disabled": {
                "mass": inputs["claim_share"],
                "duration": inputs["claim_duration"],
            },
        },
        normalise=False,
    )
    discount = (
        pointwise(lambda t: jnp.exp(-0.025 * t))
        if pw
        else (lambda t, **kw: jnp.exp(-0.025 * t))
    )
    data = {
        k: v for k, v in inputs.items() if k not in ("claim_duration", "claim_share")
    }
    if pw:
        data["rates"] = Shared(rates if rates is not None else tables(dtype))
    solve = (
        model.solve
        if engine is None
        else jact.experimental.pointwise_solver(
            model,
            engine=engine,  # type: ignore[arg-type]
            prepare=prepare,
        ).solve
    )
    return solve(
        initial=initial,
        horizon=horizon,
        steps_per_unit=steps_per_unit,
        record_every=steps_per_unit,
        cashflows=flows,
        cashflow_views={
            "pv": cf.Raw(weight=discount, terminal=True),
            "annual": cf.ByState(),
        },
        **data,
        **options,
    )

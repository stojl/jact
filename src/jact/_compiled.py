"""Minimal compiled plans: one executable for fixed-size policy batches."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ._local import Shared
from ._planning import _canonicalize_initial
from ._schema import InputSchema
from .cashflows import CashflowDeclaration, CashflowView
from .initial_distribution import InitialDistribution
from .model import Model
from .probability import ProbabilityOutput, StateProbability
from .result import ModelResult

_COMPILE_TIME = frozenset(
    {
        "horizon",
        "steps_per_unit",
        "probability",
        "cashflows",
        "cashflow_views",
        "record_every",
        "devices",
        "derived",
        "initial_duration",
        "intensity_duration_limit",
        "payment_duration_limit",
        "probability_duration_limit",
    }
)


@dataclass(frozen=True)
class PortfolioResult:
    """Per-policy results in input order and terminal totals over the portfolio.

    ``totals`` sums every terminal cashflow leaf over all policies. Batches
    combine these sufficient statistics before any nonlinear result.
    """

    result: ModelResult[Any]
    totals: Any
    batches: int


class CompiledPlan:
    """A model, output request, schema and grid bound to one executable.

    The executable takes ``batch_size`` policies. ``run`` streams any number
    of policies through it in order, padding the final batch with copies of
    its last policy at zero initial mass and dropping the padded rows.
    Runtime inputs, policy and shared, can change without recompiling.
    Structure cannot: a different initial-state set, input shape, dtype or
    PyTree structure is rejected.
    """

    def __init__(
        self,
        model: Model,
        schema: InputSchema,
        *,
        horizon: int,
        steps_per_unit: int,
        batch_size: int,
        dtype: Any = None,
        engine: str = "jax",
        probability: Any = StateProbability(),
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        **options: Any,
    ):
        from .experimental import pointwise_solver

        if not isinstance(schema, InputSchema):
            raise TypeError("schema must be an InputSchema.")
        if schema.initial_states is None:
            raise ValueError("A compiled plan needs schema initial_states.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if probability is not None and not isinstance(probability, ProbabilityOutput):
            raise TypeError("Compiled plans need a built-in probability output.")
        for name in ("initial", "initial_duration", "devices"):
            if name in options:
                raise TypeError(f"Compiled plans do not take {name!r} at compile time.")
        model.state_space  # noqa: B018 - fail early on an invalid model
        for state in schema.initial_states:
            if state not in model.state_space.states:
                raise ValueError(f"Unknown initial state {state!r}.")
        self.model = model
        self.schema = schema
        self.batch_size = batch_size
        self.dtype = jnp.dtype(dtype if dtype is not None else jnp.result_type(float))
        self.states = schema.initial_states
        self.horizon = horizon
        self.steps_per_unit = steps_per_unit
        views = cashflow_views
        if cashflows is not None and views is None:
            from .cashflows import Raw

            views = {"raw": Raw()}
        self._terminal = {
            name: bool(getattr(view, "terminal", False))
            for name, view in (views or {}).items()
        }
        solver = pointwise_solver(model, engine=engine)  # type: ignore[arg-type]
        states = self.states

        def execute(masses, durations, inputs):
            initial = InitialDistribution(
                {
                    s: {"mass": m, "duration": d}
                    for s, m, d in zip(states, masses, durations, strict=True)
                },
                normalise=False,
            )
            return solver.solve(
                initial=initial,
                horizon=horizon,
                steps_per_unit=steps_per_unit,
                probability=probability,
                cashflows=cashflows,
                cashflow_views=views,
                record_every=record_every,
                **inputs,
                **options,
            )

        vector = jax.ShapeDtypeStruct((batch_size,), self.dtype)
        abstract = (
            (vector,) * len(states),
            (vector,) * len(states),
            schema.abstract(batch_size),
        )
        self.compilations = 0
        self.executions = 0
        lowered = jax.jit(execute).lower(*abstract)
        self._executable = lowered.compile()
        self.compilations += 1
        self._structure = jax.tree.structure(abstract)
        self._shapes = [(x.shape, x.dtype) for x in jax.tree.leaves(abstract)]

    def _batches(self, initial: Any, inputs: Mapping[str, Any]):
        bound, batch = self.schema.bind(inputs)
        # Transfer every input once per run. Batches slice on the device and
        # shared values stay resident for all batches.
        bound = jax.device_put(bound)
        canonical = _canonicalize_initial(initial, 0.0).canonicalize(
            self.model.state_space.states
        )
        if canonical.states != self.states:
            raise ValueError(
                f"Initial states {canonical.states} differ from the compiled "
                f"{self.states}."
            )
        sizes = {n for n in (canonical.batch_size, batch) if n is not None}
        if len(sizes) > 1:
            raise ValueError("Initial distribution and inputs have different sizes.")
        n = sizes.pop() if sizes else 1

        def policy_vector(x):
            x = jnp.asarray(x, self.dtype)
            return jnp.broadcast_to(x, (n,)) if x.ndim == 0 else x

        masses = [policy_vector(m) for m in canonical.masses]
        durations = [policy_vector(d) for d in canonical.durations]
        spec = dict(self.schema.inputs)
        b = self.batch_size
        count = -(-n // b)
        for k in range(count):
            start, stop = k * b, min((k + 1) * b, n)
            take = np.minimum(np.arange(start, start + b), stop - 1)
            valid = jnp.asarray(np.arange(start, start + b) < stop)

            def rows(x, take=take):
                return jnp.take(jnp.asarray(x), take, axis=0)

            batch_inputs = {}
            for name, value in bound.items():
                if isinstance(value, Shared):
                    batch_inputs[name] = value
                    continue
                leaves, structure = jax.tree.flatten(value)
                batched = spec[name].batched
                batch_inputs[name] = structure.unflatten(
                    [
                        rows(x) if flag else x
                        for x, flag in zip(leaves, batched, strict=True)
                    ]
                )
            yield (
                (
                    tuple(jnp.where(valid, rows(m), 0) for m in masses),
                    tuple(rows(d) for d in durations),
                    batch_inputs,
                ),
                stop - start,
            )

    def run(self, initial: Any, **inputs: Any) -> PortfolioResult:
        """Value every policy on the compiled executable, in input order."""
        fixed = _COMPILE_TIME.intersection(inputs)
        if fixed:
            raise TypeError(
                f"{', '.join(sorted(fixed))} are fixed when the plan is compiled."
            )
        outputs = []
        for arguments, valid in self._batches(initial, inputs):
            if jax.tree.structure(arguments) != self._structure:
                raise ValueError("Inputs differ in structure from the compiled plan.")
            shapes = [
                (jnp.shape(x), jnp.result_type(x)) for x in jax.tree.leaves(arguments)
            ]
            if shapes != self._shapes:
                raise ValueError(
                    "Inputs differ in shape or dtype from the compiled plan."
                )
            result = self._executable(*arguments)
            self.executions += 1
            outputs.append((result, valid))
        return self._combine(outputs)

    def _combine(self, outputs):
        first = outputs[0][0]

        def policy_axis(path) -> int:
            # ModelResult flattens to (probability, cashflows). Time leads
            # every leaf except terminal cashflow views.
            if path and getattr(path[0], "key", None) == 1:
                view = str(getattr(path[1], "key", ""))
                return 0 if self._terminal.get(view, False) else 1
            return 1

        def join(path, *leaves):
            axis = policy_axis(path)
            parts = [
                jax.lax.slice_in_dim(leaf, 0, valid, axis=axis)
                for leaf, (_, valid) in zip(leaves, outputs, strict=True)
            ]
            return jnp.concatenate(parts, axis=axis)

        combined = jax.tree_util.tree_map_with_path(
            join, first, *(result for result, _ in outputs[1:])
        )
        flows = combined.cashflows
        totals = None
        if flows is not None:
            totals = {
                name: jax.tree.map(lambda x: x.sum(0), flows[name])
                for name, terminal in self._terminal.items()
                if terminal
            }
        return PortfolioResult(combined, totals, len(outputs))


def compile_plan(model: Model, schema: InputSchema, **request: Any) -> CompiledPlan:
    """Compile once for fixed-size batches. See ``CompiledPlan``."""
    return CompiledPlan(model, schema, **request)

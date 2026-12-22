"""Minimal compiled plans: one executable for fixed-size policy batches."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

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
        "occupancy",
        "payments",
        "measures",
        "checkpoint_every",
        "record_every",
        "devices",
        "derived",
        "initial_duration",
        "intensity_duration_limit",
        "payment_duration_limit",
        "probability_duration_limit",
    }
)


_LEGACY = object()
# Placement candidates: name -> (prepare, placement rule).
CANDIDATES: dict[str, tuple[bool, str | None]] = {
    "ordinary": (False, None),
    "prepared": (True, None),
    "prepared-jax-rule": (True, "jax"),
    "prepared-pallas-rule": (True, "pallas"),
}
# Tuning compares no preparation (the fused baseline) with both rules.
TUNED_CANDIDATES = ("ordinary", "prepared-jax-rule", "prepared-pallas-rule")
# Winners of tuning by structural key, reused by later plans.
_TUNED: dict[Any, str] = {}


@dataclass(frozen=True)
class PortfolioResult:
    """Results over a portfolio, combined batch by batch.

    ``result`` holds every policy in input order: a ``ModelResult`` for
    legacy outputs, a ``QueryResult`` for queries, or ``None`` for a plan
    compiled with ``policy_results=False``. ``sums`` has the same structure
    with every leaf summed over valid policies: occupancy per time and state,
    interval flows per interval and terminal flows as scalars. ``totals``
    holds the terminal payments, measures and cashflow views of ``sums`` by
    name. Batches combine these sufficient statistics before any nonlinear
    result.
    """

    result: Any
    totals: Any
    batches: int
    sums: Any = None


def _policy_axes(result: Any, terminal: Mapping[str, bool]) -> Any:
    """The policy axis of every leaf: time leads all but terminal flows."""

    def flows(values: Any) -> Any:
        return {
            name: jax.tree.map(lambda _: int(not terminal[name]), value)
            for name, value in values.items()
        }

    def ones(tree: Any) -> Any:
        return jax.tree.map(lambda _: 1, tree)

    if isinstance(result, ModelResult):
        cashflows = None if result.cashflows is None else flows(result.cashflows)
        return ModelResult(result.states, ones(result.probability), cashflows)
    return replace(
        result,
        occupancy=ones(result.occupancy),
        payments=flows(result.payments),
        measures=flows(result.measures),
    )


def _host_bytes(tree: Any) -> int:
    """Bytes of the leaves that are not already device arrays."""
    return sum(
        int(np.asarray(x).nbytes)
        for x in jax.tree.leaves(tree)
        if not isinstance(x, jax.Array)
    )


def _device_bytes(tree: Any) -> int:
    return sum(int(x.nbytes) for x in jax.tree.leaves(tree))


def _named_flows(result: Any) -> Mapping[str, Any]:
    if isinstance(result, ModelResult):
        return result.cashflows or {}
    return {**result.payments, **result.measures}


class CompiledPlan:
    """A model, output request, schema and grid bound to one executable.

    The request is either a query (``occupancy``, ``payments``, ``measures``)
    or legacy ``probability`` and ``cashflow_views``. The executable takes
    ``batch_size`` policies and a valid-row mask, and sums every output over
    valid rows on the device; with ``policy_results=False`` it returns only
    these sums. ``run`` values a portfolio held in memory and ``stream`` one
    supplied in chunks, in order, padding the final batch of each with copies
    of its last policy at zero initial mass and dropping the padded rows.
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
        probability: Any = _LEGACY,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        occupancy: Any = None,
        payments: Mapping[str, Any] | None = None,
        measures: Mapping[str, Any] | None = None,
        checkpoint_every: int | None = None,
        policy_results: bool = True,
        prepare: bool = False,
        reassociate: bool = True,
        tune: bool = False,
        **options: Any,
    ):
        from .experimental import pointwise_solver

        query = occupancy is not None or bool(payments) or bool(measures)
        if query and (probability is not _LEGACY or cashflow_views is not None):
            raise TypeError(
                "Queries replace 'probability' and 'cashflow_views'; pass one form."
            )
        if checkpoint_every is not None and not query:
            raise TypeError("checkpoint_every requires a query.")
        if probability is _LEGACY:
            probability = StateProbability()

        if not isinstance(schema, InputSchema):
            raise TypeError("schema must be an InputSchema.")
        if schema.initial_states is None:
            raise ValueError("A compiled plan needs schema initial_states.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if (
            not query
            and probability is not None
            and not isinstance(probability, ProbabilityOutput)
        ):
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
        if query:
            outputs = {**(payments or {}), **(measures or {})}
            self._terminal = {n: bool(q.terminal) for n, q in outputs.items()}
        else:
            if cashflows is not None and views is None:
                from .cashflows import Raw

                views = {"raw": Raw()}
            self._terminal = {
                name: bool(getattr(view, "terminal", False))
                for name, view in (views or {}).items()
            }
        states = self.states
        terminal = self._terminal

        def executable(prepared: bool, rule: str | None = None):
            solver = pointwise_solver(
                model,
                engine=engine,  # type: ignore[arg-type]
                prepare=prepared,
                reassociate=reassociate,
            )
            if rule is not None:
                solver._rule = None if rule == "pallas" else rule  # type: ignore[attr-defined]
            return partial(execute, solver)

        def initial_of(masses, durations) -> InitialDistribution:
            return InitialDistribution(
                {
                    s: {"mass": m, "duration": d}
                    for s, m, d in zip(states, masses, durations, strict=True)
                },
                normalise=False,
            )

        def every_payment(masses, durations, inputs, valid):
            # Selects every declared component, so nothing is pruned.
            from .cashflows import Raw

            return (
                pointwise_solver(model, engine="jax")
                .solve(
                    initial=initial_of(masses, durations),
                    horizon=horizon,
                    steps_per_unit=steps_per_unit,
                    probability=None,
                    cashflows=cashflows,
                    cashflow_views={"raw": Raw()},
                    record_every=record_every,
                    **inputs,
                    **options,
                )
                .cashflows
            )

        def execute(solver, masses, durations, inputs, valid):
            initial = initial_of(masses, durations)
            request: dict[str, Any] = dict(
                initial=initial,
                horizon=horizon,
                steps_per_unit=steps_per_unit,
                cashflows=cashflows,
                record_every=record_every,
                **inputs,
                **options,
            )
            if query:
                result: Any = solver.query(
                    occupancy=occupancy,
                    payments=payments,
                    measures=measures,
                    checkpoint_every=checkpoint_every,
                    **request,
                )
            else:
                result = solver.solve(
                    probability=probability, cashflow_views=views, **request
                )

            def masked_sum(axis: int, x: jax.Array) -> jax.Array:
                # Padded rows carry zero mass; the mask also keeps them out.
                shape = [1] * x.ndim
                shape[axis] = -1
                return jnp.sum(jnp.where(valid.reshape(shape), x, 0), axis=axis)

            sums = jax.tree.map(masked_sum, _policy_axes(result, terminal), result)
            return (result if policy_results else None), sums

        vector = jax.ShapeDtypeStruct((batch_size,), self.dtype)
        abstract = (
            (vector,) * len(states),
            (vector,) * len(states),
            schema.abstract(batch_size),
            jax.ShapeDtypeStruct((batch_size,), jnp.bool_),
        )
        if cashflows is not None:
            # Product validation does not depend on the requested outputs:
            # trace every declared payment once, including those the request
            # prunes. Solves outside compiled plans stay lazy.
            try:
                jax.eval_shape(every_payment, *abstract)
            except Exception as exc:
                raise ValueError(
                    f"Cashflow declaration failed validation: {exc}"
                ) from exc
        self.policy_results = policy_results
        self.compilations = 0
        self.executions = 0
        # Cumulative bytes moved by run and stream, for diagnostics.
        self._to_device = 0
        self._to_host = 0
        self._structure = jax.tree.structure(abstract)
        self._shapes = [(x.shape, x.dtype) for x in jax.tree.leaves(abstract)]
        self.tuning: list[dict[str, Any]] = []
        self.selected: str | None = None
        self._candidates: dict[str, Any] = {}
        key = (
            id(model),
            id(cashflows),
            repr(schema),
            batch_size,
            str(self.dtype),
            engine,
            horizon,
            steps_per_unit,
            record_every,
            repr((probability, views, occupancy, payments, measures)),
            repr(sorted(options)),
            reassociate,
            jax.devices()[0].device_kind,
            jax.__version__,
        )
        if tune and key in _TUNED:
            self.selected = _TUNED[key]
            self.tuning.append(dict(candidate=self.selected, status="cached"))
        if not tune or self.selected is not None:
            name = self.selected or ("prepared" if prepare else "ordinary")
            plans = {name: CANDIDATES[name]}
        else:
            plans = {name: CANDIDATES[name] for name in TUNED_CANDIDATES}
        for name, (prepared, rule) in plans.items():
            start = time.perf_counter()
            try:
                compiled = (
                    jax.jit(executable(prepared, rule)).lower(*abstract).compile()
                )
            except Exception as exc:  # A candidate that cannot lower is excluded.
                if not tune:
                    raise
                self.tuning.append(
                    dict(candidate=name, status="rejected", reason=str(exc)[:200])
                )
                continue
            self.compilations += 1
            self._candidates[name] = compiled
            if len(plans) > 1:
                self.tuning.append(
                    dict(
                        candidate=name,
                        status="compiled",
                        compile_s=time.perf_counter() - start,
                    )
                )
        if not self._candidates:
            raise ValueError("No candidate plan compiled; see plan.tuning.")
        self._key = key if tune else None
        self._executable = next(iter(self._candidates.values()))
        if len(self._candidates) == 1:
            self.selected = next(iter(self._candidates))

    def _batches(self, initial: Any, inputs: Mapping[str, Any], host: bool = False):
        """Fixed-size argument tuples and their valid row counts.

        Without ``host`` every input moves to the device once and batches
        slice there. With ``host`` policy rows are sliced on the host and only
        one batch at a time is transferred; values already on the device,
        such as resident shared inputs, stay there.
        """
        bound, batch = self.schema.bind(inputs)
        if not host:
            self._to_device += _host_bytes(bound)
            bound = jax.device_put(bound)
        xp = np if host else jnp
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
            if not host and not isinstance(x, jax.Array):
                self._to_device += int(np.asarray(x, self.dtype).nbytes)
            x = xp.asarray(x, self.dtype)
            return xp.broadcast_to(x, (n,)) if x.ndim == 0 else x

        masses = [policy_vector(m) for m in canonical.masses]
        durations = [policy_vector(d) for d in canonical.durations]
        spec = dict(self.schema.inputs)
        b = self.batch_size
        for start in range(0, n, b):
            stop = min(start + b, n)
            take = np.minimum(np.arange(start, start + b), stop - 1)
            valid = np.arange(start, start + b) < stop
            self._to_device += int(valid.nbytes)

            def rows(x, take=take):
                return xp.take(xp.asarray(x), take, axis=0)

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
                    tuple(xp.where(valid, rows(m), 0) for m in masses),
                    tuple(rows(d) for d in durations),
                    batch_inputs,
                    jnp.asarray(valid),
                ),
                stop - start,
            )

    def _check(self, inputs: Mapping[str, Any]) -> None:
        fixed = _COMPILE_TIME.intersection(inputs)
        if fixed:
            raise TypeError(
                f"{', '.join(sorted(fixed))} are fixed when the plan is compiled."
            )

    def _execute(self, batches: Iterable[tuple[Any, int]], host: bool):
        outputs = []
        sums = None
        count = 0
        for arguments, valid in batches:
            if any(isinstance(x, Tracer) for x in jax.tree.leaves(arguments)):
                raise TypeError(
                    "Compiled plans run concrete batches and cannot be "
                    "differentiated or traced; differentiate Model.query or "
                    "jact.query on a batch instead."
                )
            if jax.tree.structure(arguments) != self._structure:
                raise ValueError("Inputs differ in structure from the compiled plan.")
            shapes = [
                (np.shape(x), jnp.result_type(x)) for x in jax.tree.leaves(arguments)
            ]
            if shapes != self._shapes:
                raise ValueError(
                    "Inputs differ in shape or dtype from the compiled plan."
                )
            if len(self._candidates) > 1:
                self._select(arguments)
            # Host leaves move to the device with the call.
            self._to_device += _host_bytes(arguments)
            result, batch_sums = self._executable(*arguments)
            self.executions += 1
            count += 1
            if self.policy_results:
                if host:
                    # Fetch one batch behind: this one runs while the host
                    # collects the previous result and prepares the next batch.
                    self._to_host += _device_bytes(result)
                    for leaf in jax.tree.leaves(result):
                        leaf.copy_to_host_async()
                    if outputs:
                        previous, rows = outputs[-1]
                        outputs[-1] = jax.device_get(previous), rows
                outputs.append((result, valid))
            sums = (
                batch_sums if sums is None else jax.tree.map(jnp.add, sums, batch_sums)
            )
        if sums is None:
            raise ValueError("No policies to value.")
        if host and outputs:
            last, rows = outputs[-1]
            outputs[-1] = jax.device_get(last), rows
        flows = _named_flows(sums)
        totals = (
            None
            if isinstance(sums, ModelResult) and sums.cashflows is None
            else {name: flows[name] for name, flag in self._terminal.items() if flag}
        )
        combined = self._combine(outputs, np if host else jnp) if outputs else None
        return PortfolioResult(combined, totals, count, sums)

    def _select(self, arguments: Any, repeats: int = 5) -> None:
        """Time every candidate on the first batch and keep the fastest.

        Each candidate must reproduce the reference (no preparation, or the
        first that compiled) before it is timed. Candidates run in alternating
        order and each run is synchronized.
        """
        outputs = {
            name: jax.block_until_ready(exe(*arguments))
            for name, exe in self._candidates.items()
        }
        reference = jax.tree.leaves(next(iter(outputs.values())))
        valid = {}
        for name, output in outputs.items():
            error = max(
                (
                    float(jnp.max(jnp.abs(a - b)) / (1.0 + jnp.max(jnp.abs(a))))
                    for a, b in zip(reference, jax.tree.leaves(output), strict=True)
                ),
                default=0.0,
            )
            record = next(r for r in self.tuning if r["candidate"] == name)
            record["max_scaled_error"] = error
            if error > 1e-4:
                record.update(status="rejected", reason="differs from the reference")
            else:
                valid[name] = []
        names = list(valid)
        for i in range(repeats):
            for name in names[i % len(names) :] + names[: i % len(names)]:
                start = time.perf_counter()
                jax.block_until_ready(self._candidates[name](*arguments))
                valid[name].append((time.perf_counter() - start) * 1e3)
        for name, samples in valid.items():
            record = next(r for r in self.tuning if r["candidate"] == name)
            record.update(median_ms=float(np.median(samples)), samples_ms=samples)
        selected = min(valid, key=lambda n: float(np.median(valid[n])))
        for record in self.tuning:
            if record["candidate"] == selected:
                record.update(status="selected", reason="fastest measured median")
        self.selected = selected
        self._executable = self._candidates[selected]
        self._candidates = {selected: self._executable}
        if self._key is not None:
            _TUNED[self._key] = selected

    @property
    def diagnostics(self) -> dict[str, Any]:
        """Reuse, sizes and transfers of this plan.

        ``argument_bytes``, ``output_bytes`` and ``temporary_bytes`` describe
        one batch of the selected executable as compiled. Transfer counts
        accumulate over every ``run`` and ``stream``. ``peak_device_bytes`` is
        the allocator peak of the first device for the whole process, or
        ``None`` where the backend does not report one.
        """
        memory = None
        try:
            memory = self._executable.memory_analysis()
        except Exception:  # Not every backend reports compiled sizes.
            pass
        stats = None
        try:
            stats = jax.local_devices()[0].memory_stats()
        except Exception:
            pass

        def size(name: str) -> int | None:
            value = getattr(memory, name, None)
            return None if value is None else int(value)

        return dict(
            compilations=self.compilations,
            executions=self.executions,
            selected=self.selected,
            batch_size=self.batch_size,
            argument_bytes=size("argument_size_in_bytes"),
            output_bytes=size("output_size_in_bytes"),
            temporary_bytes=size("temp_size_in_bytes"),
            host_to_device_bytes=self._to_device,
            device_to_host_bytes=self._to_host,
            peak_device_bytes=(stats or {}).get("peak_bytes_in_use"),
        )

    def run(self, initial: Any, **inputs: Any) -> PortfolioResult:
        """Value every policy on the compiled executable, in input order."""
        self._check(inputs)
        return self._execute(self._batches(initial, inputs), host=False)

    def stream(
        self, chunks: Iterable[tuple[Any, Mapping[str, Any]]], **shared: Any
    ) -> PortfolioResult:
        """Value a portfolio supplied as ``(initial, policy_inputs)`` chunks.

        Shared inputs are passed once as keywords and stay resident on the
        device. Each chunk holds any number of policies on the host; batches
        are sliced from it and transferred one at a time, so device memory
        depends on the batch size, not the portfolio. Per-policy results, if
        compiled, are gathered on the host in input order, one batch behind
        the solve.
        """
        self._check(shared)
        roles = dict(self.schema.inputs)
        if any(roles[n].role != "shared" for n in shared if n in roles):
            raise ValueError("stream takes policy inputs only in chunks.")
        # Each chunk's binding still checks these against the schema.
        self._to_device += _host_bytes([Shared(v).value for v in shared.values()])
        resident = {
            n: Shared(jax.device_put(Shared(v).value)) for n, v in shared.items()
        }

        def batches():
            for initial, inputs in chunks:
                self._check(inputs)
                yield from self._batches(initial, {**inputs, **resident}, host=True)

        return self._execute(batches(), host=True)

    def _combine(self, outputs, xp):
        first = outputs[0][0]

        def join(axis, *leaves):
            parts = [
                leaf[(slice(None),) * axis + (slice(0, valid),)]
                for leaf, (_, valid) in zip(leaves, outputs, strict=True)
            ]
            return xp.concatenate(parts, axis=axis)

        return jax.tree.map(
            join, _policy_axes(first, self._terminal), *(r for r, _ in outputs)
        )


def compile_plan(model: Model, schema: InputSchema, **request: Any) -> CompiledPlan:
    """Compile once for fixed-size batches. See ``CompiledPlan``."""
    return CompiledPlan(model, schema, **request)

# pyright: strict, reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Model definition: a StateSpace bound to intensity callables."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar, cast, overload

import jax
import jax.numpy as jnp

from .cashflows import (
    CashflowDeclaration,
    CashflowView,
)
from .initial_distribution import InitialDistribution
from .probability import (
    CallbackFn,
    ComponentsResult,
    Density,
    DensityProbability,
    Full,
    MarginalComponents,
    PointMass,
    PointMassResult,
    ProbabilityOutput,
    StateProbability,
    Tail,
    TailResult,
)
from .result import ModelResult
from .state_space import StateSpace
from .typing import ArrayLike, Derived, GroupedIntensity, Intensity

if TYPE_CHECKING:
    from .queries import Exposure, Occupancy, Payments, QueryResult, TransitionCount

__all__ = ["Model", "ReducedModel", "TransitionInfo"]


Transition: TypeAlias = tuple[str, str]
Assignment: TypeAlias = Literal["transitions", "exits", "groups"]
SolverRow: TypeAlias = tuple[Intensity | None, ...]
SolverMatrix: TypeAlias = tuple[SolverRow, ...]
ProbabilityT = TypeVar("ProbabilityT")


@dataclass(frozen=True)
class TransitionInfo:
    """Metadata about how a transition's intensity is provided."""

    source: str
    target: str
    assignment: Assignment
    callable: Intensity | GroupedIntensity
    index: int | None  # index into multi-output callable, None for single


@dataclass(frozen=True)
class ReducedModel:
    """A solver-ready representation reduced to reachable states.

    Created internally by :meth:`Model.reduce` when preparing a solve
    from a specific initial state. Users do not create this directly.

    Attributes
    ----------
    initial_states : tuple[str, ...]
        The declared initial-state set.
    reachable_states : tuple[str, ...]
        States reachable from ``initial``, with ``initial`` first.
    solver_matrix : tuple[tuple[callable or None, ...], ...]
        Reduced intensity matrix over reachable states only.
    n_states : int
        Number of reachable states.
    """

    initial_states: tuple[str, ...]
    reachable_states: tuple[str, ...]
    solver_matrix: SolverMatrix
    n_states: int


class Model:
    """A multi-state model with intensity callables assigned to transitions.

    Pass ``states`` and intensity assignments to create the topology and model
    together, or use :meth:`StateSpace.build` with an existing topology.

    Parameters
    ----------
    state_space : StateSpace
        An existing topology. Supply either ``state_space`` or ``states``.
    states : Iterable[str], keyword-only
        Ordered state names for direct construction. The transitions in
        ``transitions`` and ``groups`` define the underlying topology.
    transitions : dict, optional
        ``{(source, target): callable}`` for single-transition assignments.
    exits : dict, optional
        ``{source_state: callable}`` for all-exits-from-a-state assignments.
        Requires an existing ``state_space`` to identify the targets.
    groups : dict, optional
        ``{callable: [(src, tgt), ...]}`` for arbitrary transition groups.
    derived : Derived, optional
        Shared derived fields contributed by the model.
    """

    @overload
    def __init__(
        self,
        state_space: StateSpace,
        transitions: Mapping[Transition, Intensity] | None = None,
        exits: Mapping[str, GroupedIntensity] | None = None,
        groups: Mapping[GroupedIntensity, Sequence[Transition]] | None = None,
        derived: Derived | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        states: Iterable[str],
        transitions: Mapping[Transition, Intensity] | None = None,
        groups: Mapping[GroupedIntensity, Sequence[Transition]] | None = None,
        derived: Derived | None = None,
    ) -> None: ...

    def __init__(
        self,
        state_space: StateSpace | None = None,
        transitions: Mapping[Transition, Intensity] | None = None,
        exits: Mapping[str, GroupedIntensity] | None = None,
        groups: Mapping[GroupedIntensity, Sequence[Transition]] | None = None,
        derived: Derived | None = None,
        *,
        states: Iterable[str] | None = None,
    ) -> None:
        if (state_space is None) == (states is None):
            raise TypeError("Provide exactly one of state_space or states.")

        if states is not None:
            if exits is not None:
                raise TypeError("exits requires an existing state_space.")
            edges = set(transitions or {})
            for group_edges in (groups or {}).values():
                edges.update(group_edges)
            state_space = StateSpace(states=states, transitions=edges)

        assert state_space is not None
        self._state_space = state_space
        self.derived: Derived = dict(derived or {})
        self._transitions_map: Mapping[Transition, Intensity] = transitions or {}
        self._exits_map: Mapping[str, GroupedIntensity] = exits or {}
        self._groups_map: Mapping[GroupedIntensity, Sequence[Transition]] = groups or {}
        self._transition_info: dict[Transition, TransitionInfo] = {}

        self._validate_and_register()
        self._build_full_solver_matrix()

    # ------------------------------------------------------------------ #
    # Validation                                                          #
    # ------------------------------------------------------------------ #

    def _validate_and_register(self) -> None:
        """Check that every transition is covered exactly once."""
        covered: dict[Transition, Assignment] = {}

        # Single transitions
        for (src, tgt), fn in self._transitions_map.items():
            self._register_transition(
                src, tgt, "transitions", fn, index=None, covered=covered
            )

        # Exits
        for src, fn in self._exits_map.items():
            self._state_space._check_state(src)
            exit_transitions = self._state_space.exits(src)
            if not exit_transitions:
                raise ValueError(
                    f"State '{src}' has no outgoing transitions — cannot assign exits."
                )
            for output_index, (source, target) in enumerate(exit_transitions):
                self._register_transition(
                    source, target, "exits", fn, index=output_index, covered=covered
                )

        # Groups
        for fn, transitions in self._groups_map.items():
            if not transitions:
                raise ValueError(
                    "Group assignments must cover at least one transition."
                )
            for output_index, (source, target) in enumerate(transitions):
                self._register_transition(
                    source, target, "groups", fn, index=output_index, covered=covered
                )

        # Check all transitions are covered
        uncovered = self._state_space.transitions - set(covered.keys())
        if uncovered:
            uncovered_str = ", ".join(f"'{s}' -> '{t}'" for s, t in sorted(uncovered))
            raise ValueError(
                f"The following transitions are not covered by any model: "
                f"{uncovered_str}"
            )

    def _register_transition(
        self,
        src: str,
        tgt: str,
        assignment: Assignment,
        fn: Intensity | GroupedIntensity,
        index: int | None,
        covered: dict[Transition, Assignment],
    ) -> None:
        """Register a single transition, checking for conflicts."""
        if not callable(fn):
            raise TypeError(
                f"{assignment} assignment for '{src}' -> '{tgt}' must be callable."
            )
        if not self._state_space.has_transition(src, tgt):
            raise ValueError(
                f"Transition '{src}' -> '{tgt}' is not declared in the StateSpace."
            )
        if (src, tgt) in covered:
            raise ValueError(
                f"Transition '{src}' -> '{tgt}' is assigned multiple times "
                f"(via '{covered[(src, tgt)]}' and '{assignment}')."
            )
        covered[(src, tgt)] = assignment
        self._transition_info[(src, tgt)] = TransitionInfo(
            source=src,
            target=tgt,
            assignment=assignment,
            callable=fn,
            index=index,
        )

    # ------------------------------------------------------------------ #
    # Full solver matrix (all states)                                     #
    # ------------------------------------------------------------------ #

    def _build_full_solver_matrix(self) -> None:
        """Build the J×J matrix of callables over all states.

        Used as the basis for building reduced matrices per initial state.
        """
        state_count = self._state_space.n_states

        self._full_solver_matrix: list[list[Intensity | None]] = [
            [None for _ in range(state_count)] for _ in range(state_count)
        ]

        for (source, target), info in self._transition_info.items():
            source_index = self._state_space.state_index(source)
            target_index = self._state_space.state_index(target)
            if info.index is None:
                intensity = info.callable
            else:
                intensity = _make_slice_wrapper(info.callable, info.index)
            self._full_solver_matrix[source_index][target_index] = intensity

    # ------------------------------------------------------------------ #
    # Reduction to reachable states                                       #
    # ------------------------------------------------------------------ #

    def reduce(
        self,
        initial: str | Iterable[str],
    ) -> ReducedModel:
        """Build a reduced solver matrix for a declared initial-state set.

        Computes the union of the reachable subgraphs from the declared
        initial states and extracts only the relevant rows and columns
        from the full solver matrix. Initial states appear first in
        state-space ordering, followed by the remaining reachable states
        in the same ordering.

        Parameters
        ----------
        initial : str or iterable[str]
            The starting state name or declared initial-state set.

        Returns
        -------
        ReducedModel
            A solver-ready object with the reduced intensity matrix
            and reachable state metadata.
        """
        declared_initial = _normalise_initial_states(initial)
        for state in declared_initial:
            self._state_space._check_state(state)
        if len(declared_initial) != len(set(declared_initial)):
            raise ValueError("initial state set must not contain duplicates.")

        reachable_set: set[str] = set()
        for state in declared_initial:
            reachable_set.update(self._state_space.reachable_from(state))

        initial_ordered = tuple(
            state for state in self._state_space.states if state in declared_initial
        )
        reachable_tail = tuple(
            state
            for state in self._state_space.states
            if state in reachable_set and state not in declared_initial
        )
        reachable = initial_ordered + reachable_tail
        n_reachable = len(reachable)

        # Map reachable state names to their indices in the full matrix
        full_indices: tuple[int, ...] = tuple(
            self._state_space.state_index(state) for state in reachable
        )

        # Keep the original callable wrappers, including their output slots.
        reduced_matrix: SolverMatrix = tuple(
            tuple(
                self._full_solver_matrix[source_index][target_index]
                for target_index in full_indices
            )
            for source_index in full_indices
        )
        return ReducedModel(
            initial_states=initial_ordered,
            reachable_states=reachable,
            solver_matrix=reduced_matrix,
            n_states=n_reachable,
        )

    # ------------------------------------------------------------------ #
    # Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def state_space(self) -> StateSpace:
        """The underlying StateSpace."""
        return self._state_space

    # ------------------------------------------------------------------ #
    # Queries                                                             #
    # ------------------------------------------------------------------ #

    def info(self, source: str, target: str) -> TransitionInfo:
        """Get metadata about a transition's intensity assignment.

        Parameters
        ----------
        source : str
            Source state name.
        target : str
            Target state name.

        Returns
        -------
        TransitionInfo
        """
        key = (source, target)
        if key not in self._transition_info:
            raise ValueError(f"No transition '{source}' -> '{target}' in this model.")
        return self._transition_info[key]

    # ------------------------------------------------------------------ #
    # Solver entry point                                                  #
    # ------------------------------------------------------------------ #

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        probability: (
            StateProbability | DensityProbability | Density
        ) = StateProbability(),
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[jax.Array]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike,
        probability: PointMass,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[PointMassResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike,
        probability: Tail,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[TailResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike,
        probability: MarginalComponents | Full,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[ComponentsResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike,
        probability: None,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[None]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike,
        probability: Callable[..., ProbabilityT],
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[ProbabilityT]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        *,
        probability: PointMass,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[PointMassResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        *,
        probability: Tail,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[TailResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        *,
        probability: MarginalComponents | Full,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[ComponentsResult]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        *,
        probability: None,
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[None]: ...

    @overload
    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        *,
        probability: Callable[..., ProbabilityT],
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: Mapping[str, CashflowView] | None = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[ProbabilityT]: ...

    def solve(
        self,
        initial: str | ArrayLike | InitialDistribution,
        horizon: int,
        steps_per_unit: int,
        initial_duration: ArrayLike = 0.0,
        probability: None | ProbabilityOutput | CallbackFn = StateProbability(),
        cashflows: CashflowDeclaration | None = None,
        cashflow_views: (Mapping[str, CashflowView] | None) = None,
        record_every: int = 1,
        devices: int | Sequence[Any] | None = None,
        *,
        intensity_duration_limit: float | None = None,
        payment_duration_limit: float | None = None,
        probability_duration_limit: float | None = None,
        derived: Derived | None = None,
        **kwargs: Any,
    ) -> ModelResult[Any]:
        """Compute transition probabilities from a documented initial condition.

        Parameters
        ----------
        initial : str, (batch,) int array, or InitialDistribution
            Initial condition. ``str`` is shorthand for one declared
            structural initial state with all mass there and duration
            ``initial_duration``. A ``(batch,)`` integer array is
            shorthand for per-individual initial-state indices into the
            full model state list. An ``InitialDistribution`` separates
            the structural initial-state declaration from the runtime
            mass and duration values within it; model reduction follows
            the declared structural set, not runtime mass support.
        horizon : int
            Positive integer number of time units to solve over. Fractional
            horizons are not accepted.
        steps_per_unit : int
            Positive integer discretization resolution per time unit.
        initial_duration : float or (batch,) array, optional
            Per-individual ``d_0`` for the ``str`` and ``(batch,)``
            shorthand forms of ``initial``. Default is ``0.0``.
        probability : ProbabilityOutput, callable, or None, optional
            Probability output reducer. Default is
            ``jact.probability.StateProbability()``, which returns a
            ``(T, batch, S)`` tensor of per-state occupancy with state-name
            order given by ``result.states``. Other built-in choices are
            ``jact.probability.Density()``, ``DensityProbability()``,
            ``PointMass()``, ``MarginalComponents()``, ``Tail()``, and ``Full()``; see
            ``docs/api_spec.md`` for the full output-shape table. Custom
            callables receive ``tuple[StateCarry, ...]`` and may return any
            PyTree, which is stacked along the leading time axis. ``None``
            disables probability output entirely.
        cashflows : CashflowDeclaration, optional
            Cashflow declaration to evaluate.
        cashflow_views : dict, optional
            Solve-time cashflow aggregation views.
        record_every : int, optional
            Positive integer record stride. Record probability output every
            ``record_every``-th solver step. Must divide
            ``horizon * steps_per_unit``. Default is ``1``.
        devices : int or sequence of jax.Device, optional
            Select multiple local devices for batch-sharded execution.
            ``None`` keeps the single-device JIT path. ``1`` explicitly
            selects one device and also uses the single-device path.
        intensity_duration_limit, payment_duration_limit : float or None
            Keyword-only static cutoffs: evaluate the corresponding functions
            at the cutoff for older durations. Defaults are ``None``.
        probability_duration_limit : float or None
            Keyword-only static cutoff for the regular continuous-probability
            grid. Older mass enters a fixed-duration tail; initial point masses
            remain separate. Defaults to ``None``. Duration events never trigger
            from the tail. See ``docs/api_spec.md`` for approximation semantics.
        derived : mapping, optional
            Named exogenous fields. Callable parameter names declare dependencies
            on solve inputs, ``t``, ``d``, or other derived fields.
        **kwargs
            Scalar constants or covariate arrays of shape ``(batch, ...)``
            passed to intensity and cashflow callables. Scalar covariates do
            not define batch size.

        Returns
        -------
        ModelResult
            Dataclass with ``.states`` (always set), ``.probability``
            (``None`` when ``probability=None``), and ``.cashflows``
            (``None`` when ``cashflows=None``). Time is the leading axis
            of every probability leaf and every streamed cashflow leaf.
        """
        from .solver import solve

        return cast(
            ModelResult[Any],
            solve(
                model=self,
                initial=initial,
                horizon=horizon,
                steps_per_unit=steps_per_unit,
                initial_duration=initial_duration,
                intensity_duration_limit=intensity_duration_limit,
                payment_duration_limit=payment_duration_limit,
                probability_duration_limit=probability_duration_limit,
                derived=derived,
                probability=cast(Any, probability),
                cashflows=cashflows,
                cashflow_views=cashflow_views,
                record_every=record_every,
                devices=devices,
                **kwargs,
            ),
        )

    def query(
        self,
        *,
        occupancy: Occupancy | Mapping[str, Occupancy] | None = None,
        payments: Mapping[str, Payments] | None = None,
        measures: Mapping[str, TransitionCount | Exposure] | None = None,
        checkpoint_every: int | None = None,
        **solve_arguments: Any,
    ) -> QueryResult:
        """Compute only the requested measures in one fused solve.

        Takes the keyword arguments of ``solve`` except ``probability`` and
        ``cashflow_views``, which queries replace. See ``jact.queries``.
        """
        from .queries import query

        return query(
            self,
            occupancy=occupancy,
            payments=payments,
            measures=measures,
            checkpoint_every=checkpoint_every,
            **solve_arguments,
        )

    # ------------------------------------------------------------------ #
    # Display                                                             #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        assignments: list[str] = []
        for (src, tgt), info in sorted(self._transition_info.items()):
            assignments.append(f"  {src}->{tgt}: {info.assignment}")
        if self.derived:
            assignments.append(f"  derived: {', '.join(sorted(self.derived))}")
        body = "\n".join(assignments)
        return f"Model(\n{body}\n)"


@dataclass(frozen=True, eq=False)
class _GroupedSlice:
    """Retain group identity so compatible evaluations share the full result."""

    group: GroupedIntensity
    index: int

    def select(self, values: jnp.ndarray) -> jnp.ndarray:
        if not values.ndim or self.index >= values.shape[0]:
            raise ValueError(
                "Multi-output assignment returned too few transition "
                f"outputs: expected at least {self.index + 1}, got "
                f"{values.shape[0] if values.ndim else 0}."
            )
        return values[self.index]

    def __call__(
        self, t: jnp.ndarray, grid: jnp.ndarray, /, **kwargs: Any
    ) -> ArrayLike:
        return self.select(jnp.asarray(self.group(t, grid, **kwargs)))


def _make_slice_wrapper(fn: GroupedIntensity, index: int) -> Intensity:
    return _GroupedSlice(fn, index)


def _normalise_initial_states(initial: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(initial, str):
        return (initial,)
    states = tuple(initial)
    if not states:
        raise ValueError("initial must contain at least one state.")
    return states

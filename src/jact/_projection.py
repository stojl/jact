"""Exposure projection of state rates that do not read the clock (opt-in).

A terminal payment from a moving state's duration grid is

    sum_i W_i * sum_j dt * m_ij * exp(-h_ij / 2) * c_k(d_j) * w_k

with view weight ``W``, cell mass ``m``, total hazard ``h``, rate ``c_k``
and component weight ``w_k``. When neither ``c_k`` nor ``w_k`` reads the
clock, the sum over steps can be taken first. One exposure row per state

    E_j = sum_i dt * W_i * m_ij * exp(-h_ij / 2)

then serves every such component: ``w_k * sum_j E_j * c_k(d_j)``. The two
orders round differently, so the projection requires explicit permission.
Exact initial points and half-step arrivals stay in the step loop.

Eligibility is read from the traced cell program, never from the model.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from jax.extend import core

from ._analysis import dependencies

# Prepared operand layouts loaded by step index (see ``_pallas.solve``).
CLOCK_LAYOUTS = frozenset(("time", "time_clocks", "clocks", "policy_time"))


class Projection(NamedTuple):
    """Projected payment tasks and the moving states that hold an exposure row."""

    tasks: frozenset[int]
    states: tuple[int, ...]
    rejected: dict[int, str]
    labels: dict[int, str]

    def row(self, state: int) -> int:
        return self.states.index(state)


def clock_outputs(program: Any, layouts: tuple[str, ...]) -> tuple[bool, ...]:
    """For each output of the cell program, whether it reads the clock.

    Program inputs are ``(t, d, *prepared, *policy_leaves)``.
    """
    clock = {0} | {2 + j for j, kind in enumerate(layouts) if kind in CLOCK_LAYOUTS}
    deps = dependencies(program)
    return tuple(
        isinstance(v, core.Var) and not clock.isdisjoint(deps[v])
        for v in program.outvars
    )


def plan(
    program: Any,
    layouts: tuple[str, ...],
    tasks: dict[int, tuple[int, int | None, int]],
    components: list[tuple[int, list[tuple[int, int]]]],
    weight_start: int,
    views: tuple[Any, ...],
    moving: tuple[int, ...],
    event_tasks: frozenset[int],
    labels: list[str],
) -> Projection:
    """Choose the tasks whose grid term can be summed over steps first."""
    names = {task: labels[k] for task, (_, _, k) in tasks.items()}
    rejected: dict[int, str] = {}
    reason = None
    if not views:
        reason = "No cashflow view requests the payment."
    elif not all(view.terminal for view in views):
        reason = "A streamed view needs the payment in every interval."
    elif any(view.weight is not views[0].weight for view in views[1:]):
        reason = "Views do not share one weight."
    if reason is not None:
        return Projection(frozenset(), (), dict.fromkeys(tasks, reason), names)

    clock = clock_outputs(program, layouts)
    weights: dict[int, list[int]] = {}
    for _, terms in components:
        for task, w in terms:
            weights.setdefault(task, []).append(weight_start + w)
    chosen = set()
    for task, (state, edge, k) in tasks.items():
        if task in event_tasks:
            rejected[task] = "Event payments are sampled once, not on the grid."
        elif edge is not None:
            rejected[task] = "Transition payments are not projected."
        elif state not in moving:
            rejected[task] = "The state has no duration grid."
        elif clock[k]:
            rejected[task] = "The rate reads the clock."
        elif any(clock[w] for w in weights.get(task, ())):
            rejected[task] = "A component weight reads the clock."
        else:
            chosen.add(task)
    states = tuple(sorted({tasks[task][0] for task in chosen}))
    return Projection(frozenset(chosen), states, rejected, names)

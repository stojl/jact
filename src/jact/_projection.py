"""Exposure projection of payment rates that do not read the clock (opt-in).

A terminal state-rate payment from a moving state's duration grid is

    sum_i W_i * sum_j dt * m_ij * exp(-h_ij / 2) * c_k(d_j) * w_k

with view weight ``W``, cell mass ``m``, total hazard ``h``, rate ``c_k``
and component weight ``w_k``. When neither ``c_k`` nor ``w_k`` reads the
clock, the sum over steps can be taken first. One exposure row per state

    E_j = sum_i dt * W_i * m_ij * exp(-h_ij / 2)

then serves every such component: ``w_k * sum_j E_j * c_k(d_j)``. A
transition lump on edge ``e`` pays ``m_ij * h^e_ij * f(h_ij) * c_k(d_j)``
instead, so one row per edge

    E^e_j = sum_i W_i * m_ij * h^e_ij * f(h_ij)

serves the lumps on that edge. The hazards may read the clock; only the
rate and component weights may not. The two orders round differently, so
the projection requires explicit permission. Exact initial points and
half-step arrivals are summed the same way inside the step loop.

Eligibility is read from the traced cell program, never from the model.
Whether a row pays for its memory traffic is a physical choice left to the
solver (``Projection.prune``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

from jax.extend import core

from ._analysis import dependencies

# Prepared operand layouts loaded by step index (see ``_pallas.solve``).
CLOCK_LAYOUTS = frozenset(("time", "time_clocks", "clocks", "policy_time"))


Row = tuple[int, int | None]


class Projection(NamedTuple):
    """Projected payment tasks and their exposure rows.

    Each row is a moving state and either ``None`` for state rates or the
    index of an edge in the state's transition row for transition lumps.
    """

    tasks: frozenset[int]
    rows: tuple[Row, ...]
    rejected: dict[int, str]
    labels: dict[int, str]
    # The row of each projected task.
    of: dict[int, Row]

    def row(self, task: int) -> int:
        return self.rows.index(self.of[task])

    def prune(self, keep, reason: str) -> Projection:
        """Keep the rows for which ``keep(row, tasks)`` holds; reject the rest."""
        served: dict[Row, list[int]] = {}
        for task in sorted(self.tasks):
            served.setdefault(self.of[task], []).append(task)
        rows = tuple(row for row in self.rows if keep(row, served[row]))
        dropped = [task for task in self.tasks if self.of[task] not in rows]
        return self._replace(
            tasks=self.tasks - frozenset(dropped),
            rows=rows,
            rejected={**self.rejected, **dict.fromkeys(dropped, reason)},
            of={task: row for task, row in self.of.items() if row in rows},
        )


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
        return Projection(frozenset(), (), dict.fromkeys(tasks, reason), names, {})

    clock = clock_outputs(program, layouts)
    weights: dict[int, list[int]] = {}
    for _, terms in components:
        for task, w in terms:
            weights.setdefault(task, []).append(weight_start + w)
    chosen = set()
    for task, (state, edge, k) in tasks.items():
        if task in event_tasks:
            rejected[task] = "Event payments are sampled once, not on the grid."
        elif state not in moving:
            rejected[task] = "The state has no duration grid."
        elif clock[k]:
            rejected[task] = "The rate reads the clock."
        elif any(clock[w] for w in weights.get(task, ())):
            rejected[task] = "A component weight reads the clock."
        else:
            chosen.add(task)
    of: dict[int, Row] = {task: tasks[task][:2] for task in chosen}
    # State rows sort before the edges of the same state.
    rows = tuple(
        sorted(set(of.values()), key=lambda r: (r[0], -1 if r[1] is None else r[1]))
    )
    return Projection(frozenset(chosen), rows, rejected, names, of)

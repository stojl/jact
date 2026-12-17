"""Device selection and loop scheduling, independent of model binding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax

from ._cashflow_ir import DurationEventSpec, ScheduledEventSpec

if TYPE_CHECKING:
    from ._analysis import Analysis
    from ._planning import SolverPlan
    from ._sampling import Context


class Placement(NamedTuple):
    devices: tuple[Any, ...]
    pair: bool = False
    grow: bool = False


class Stage(NamedTuple):
    start: int
    end: int
    width: int
    records: int
    warps: int


def state_storage(
    plan: SolverPlan,
    empty: frozenset[int],
    marginal: frozenset[int],
    windows: tuple[tuple[int, int], ...] = (),
) -> tuple[str, ...]:
    grid = "grid+tail" if plan.config.probability_limit is not None else "grid"
    windowed = dict(windows)
    return tuple(
        "empty"
        if i in empty
        else "marginal"
        if i in marginal
        else "window"
        if i in windowed
        else grid
        for i in range(len(plan.rows))
    )


# Benchmark-only control for M2 warp sweeps. None keeps the measured default.
WARPS: int | None = None


def _warps(width: int) -> int:
    return WARPS if WARPS is not None else min(8, max(1, width // 512))


def gpu_stages(plan: SolverPlan, moving: bool) -> tuple[Stage, ...]:
    steps, record = plan.config.n_steps, plan.record_every
    # A ring holds retained cells and one tail / final overflow slot.
    # Grid outputs write all cells (including future zeros) in each snapshot.
    if moving and (plan.config.width < steps or "density" in plan.probability_paths()):
        width = max(64, 1 << plan.config.width.bit_length())
        return (Stage(0, steps, width, plan.records, _warps(width)),)
    stages = []
    start, width = 0, 64
    while start < steps:
        end = min(width - 1, steps) if moving else steps
        count = end // record - start // record
        stages.append(Stage(start, end, width, count, _warps(width)))
        start = end
        width *= 2
    return tuple(stages)


def _local_devices() -> tuple[Any, ...]:
    return tuple(cast(Sequence[Any], jax.local_devices()))


def _resolve_devices(
    devices: int | Sequence[Any] | None,
) -> tuple[Any, ...]:
    if devices is None:
        return ()
    if isinstance(devices, bool):
        raise ValueError("devices must be an integer or a sequence of jax.Device.")
    local_devices = _local_devices()
    if isinstance(devices, int):
        device_count = int(devices)
        if device_count <= 0:
            raise ValueError("devices must select at least one device.")
        if device_count > len(local_devices):
            raise ValueError(
                f"devices={device_count} requested, but only "
                f"{len(local_devices)} local devices are available."
            )
        return local_devices[:device_count]
    selected = tuple(devices)
    if not selected:
        raise ValueError("devices must select at least one device.")
    return selected


class _DurationConfig(NamedTuple):
    """JAX scan configuration after selecting storage and scheduling."""

    n_steps: int
    width: int
    intensity_limit: float | None
    payment_limit: float | None
    probability_limit: float | None
    marginal_states: frozenset[int] = frozenset()
    empty_density_states: frozenset[int] = frozenset()
    allow_uniform_states: bool = False
    uniform_states: frozenset[int] = frozenset()
    pair_steps: bool = False
    progressive: bool = False
    interval_views: tuple[bool, ...] = ()
    # Absorbing states stored as (state, cells): regular cells below the
    # largest requested minimum duration and one exact overflow cell.
    windows: tuple[tuple[int, int], ...] = ()
    # Cells of a state proven uniform in duration while tracing, under
    # minimum-duration occupancy. Zero keeps uniform states marginal.
    uniform_window: int = 0

    @property
    def fixed_states(self) -> frozenset[int]:
        """States whose stored width does not follow the duration grid."""
        return (
            self.marginal_states
            | self.empty_density_states
            | frozenset(i for i, _ in self.windows)
        )


def storage(plan: SolverPlan, *, windows: bool = False) -> _DurationConfig:
    """Choose each state's continuous storage from the requests and dynamics.

    A state without inflow never holds continuous mass unless a request reads
    its cells or tail. A state that no intensity, payment or duration event
    reads by duration (absorbing) keeps only what the requests read: its
    marginal mass, or under minimum-duration occupancy, with ``windows``,
    the cells below the largest minimum and one overflow cell. Without
    outflow, mass only shifts between cells, so the overflow is exact.
    The same window serves a state whose intensities and payments are
    proven independent of duration while tracing: every cell decays at
    one rate. Engines without window storage keep the full grid.
    """
    from ._planning import DurationOccupancy

    grid = plan.config
    requests = plan.probability_requirements()
    # Layouts expose every state's cells or tail.
    layout = requests is None or any(
        isinstance(r.source, str)
        and r.source in ("density", "tail_mass", "tail_duration")
        for r in requests
    )
    restricted = [
        r.source for r in requests or () if isinstance(r.source, DurationOccupancy)
    ]
    cells = 1 + max((r.minimum for r in restricted), default=0)
    windowed = (
        windows
        and restricted
        and not any(r.duration_weighted for r in restricted)
        and cells < grid.width
    )
    empty, marginal, window = set[int](), set[int](), dict[int, int]()
    if not layout:
        for i, row in enumerate(plan.rows):
            if not row.incoming:
                empty.add(i)
            elif not (row.targets or row.payment_tasks or row.duration_targets):
                if not restricted:
                    marginal.add(i)
                elif windowed:
                    window[i] = cells
    compact = not layout and not restricted
    return _DurationConfig(
        *grid,
        marginal_states=frozenset(marginal),
        empty_density_states=frozenset(empty),
        allow_uniform_states=compact or bool(windowed and not layout),
        windows=tuple(sorted(window.items())),
        uniform_window=cells if windowed and not layout else 0,
    )


def scan_config(plan: SolverPlan, placement: Placement) -> _DurationConfig:
    config = storage(plan, windows=True)
    if placement.grow and (
        not (plan.snapshots or plan.probability_disabled)
        or config.intensity_limit is not None
        or config.payment_limit is not None
        or config.probability_limit is not None
        or any(
            isinstance(c, (DurationEventSpec, ScheduledEventSpec))
            for c in plan.components
        )
    ):
        raise ValueError("Requires marginal output without limits or events.")
    # The reference scan uses two cells for a compensated marginal.
    if config.width <= 2:
        config = _DurationConfig(*plan.config)
    return config._replace(
        pair_steps=placement.pair,
        progressive=placement.grow,
        interval_views=plan.streamed(),
    )


def place(
    analysis: Analysis, engine: str | None = None, *, vectors: bool = True
) -> dict[str, dict[Any, str]]:
    """Choose the candidates to prepare outside the loop for each output.

    The baseline heuristic: keep links and cheap arithmetic in the loop. Cut
    at expensive scalar operations, at the sum of expensive terms with one
    dependency class, or at the boundary of a reused policy predictor. With
    ``engine="jax"`` time- and duration-dependent values are prepared only
    when they contain a lookup such as interpolation: measured tree
    ensembles ran faster in the loop on JAX, where prepared storage grew
    with every tree. Global scalar calculations are shared across
    policies and clocks. Simple parameter views stay in place. The JAX
    rule can also prepare global and policy arrays when the target accepts
    them. A scalar kernel can use the same rule with vectors disabled.
    """
    if engine not in (None, "jax", "pallas"):
        raise ValueError("engine must be 'jax', 'pallas' or None.")
    kinds: dict[Any, str] = {}
    upstream_uses: dict[Any, int] = {}
    for a in analysis.annotations:
        v = a.var
        upstream_uses[v] = max((upstream_uses.get(o, 0) for o in a.operands), default=0)
        if not a.candidate:
            continue
        # Only the JAX residual accepts intrinsic axes. Keep sampled tables
        # scalar so their storage cannot grow by a feature dimension.
        if a.shape and (
            not vectors
            or engine != "jax"
            or a.dependencies - {"policy"}
            or a.primitive
            in (
                "broadcast_in_dim",
                "concatenate",
                "reshape",
                "slice",
                "squeeze",
                "transpose",
                "convert_element_type",
            )
        ):
            continue
        axes = a.dependencies
        expensive = a.heavy
        if engine == "jax" and axes != {"policy"}:
            expensive = expensive and a.lookup
        if (
            not axes
            and a.parameters
            and a.primitive
            not in ("slice", "squeeze", "reshape", "convert_element_type")
        ):
            kinds[v] = "global"
        elif axes == {"policy"} and (
            a.depth >= 5
            or expensive
            or (a.shape and a.primitive in ("sin", "cos", "exp", "tanh", "log"))
        ):
            # Prefer the common predictor to cheap consumer-specific
            # transformations of that predictor.
            if upstream_uses[v] <= len(a.consumers):
                kinds[v] = "policy"
                upstream_uses[v] = len(a.consumers)
        elif expensive and a.lookup and axes == {"time"}:
            kinds[v] = "time"
        elif expensive and axes == {"time", "policy"}:
            kinds[v] = "policy_time"
        elif expensive and axes == {"duration"}:
            kinds[v] = "duration"
    # Stop walking at each cut.
    return {
        name: {
            v: kind for v, kind in kinds.items() if v in analysis.needed(output, kinds)
        }
        for name, output in analysis.outputs.items()
    }


class LocalPlacement(NamedTuple):
    """Logical work and storage for a single cut at one sampling clock."""

    cut: Any
    block: int
    evaluations: int
    uses: int
    peak_bytes: int
    write_bytes: int
    read_bytes: int


def local_placements(
    analysis: Analysis,
    label: str,
    rows: int,
    cells: int,
    *,
    shared_grid: bool,
    blocks: Sequence[int] = (0,),
) -> tuple[LocalPlacement, ...]:
    """Enumerate recomputation and per-step cuts, independently of dispatch.

    Count logical traffic before fusion. A duration-only expression on
    exact points reads a different duration for each row. On shared grids
    the same expression is evaluated once outside all policy tiles.
    """
    from math import prod

    if rows <= 0 or cells <= 0 or any(b < 0 for b in blocks):
        raise ValueError("Expected positive rows and cells and nonnegative blocks.")
    uses = rows * cells
    options = [LocalPlacement(None, 0, uses, uses, 0, 0, 0)]
    for a in analysis.candidates():
        if label not in a.consumers:
            continue
        durations = "duration" in a.dependencies
        varying = "policy" in a.dependencies or (durations and not shared_grid)
        width = cells if durations else 1
        samples = width * (rows if varying else 1)
        size = prod(a.shape) * a.dtype.itemsize
        for block in dict.fromkeys(b if b < rows else 0 for b in blocks):
            live = width * ((block or rows) if varying else 1)
            options.append(
                LocalPlacement(
                    a.var,
                    block,
                    samples,
                    uses,
                    live * size,
                    samples * size,
                    uses * size,
                )
            )
    return tuple(options)


class SolveCost(NamedTuple):
    """Logical cost of one intermediate over a complete solve, before fusion."""

    cut: Any
    evaluations: int
    uses: int
    peak_bytes: int
    write_bytes: int
    read_bytes: int


def solve_costs(
    analysis: Analysis,
    rows: int,
    steps: int,
    samples: Sequence[tuple[str, Context, int]],
    *,
    engine: str,
    block: int = 0,
) -> tuple[SolveCost, ...]:
    """Estimate one independently placed cut per candidate.

    Each entry describes a callback, clock/context and sampled width per
    step. Count repeated calls separately. Global and policy values can be
    prepared once and shared by all consumers. Other values stay local to
    one invocation. JAX can broadcast across a tile or a shared grid.
    For Pallas assume scalar recomputation per cell, without spilling.
    Bytes exclude solver state, inputs, outputs and compiler temporaries.
    """
    from math import prod

    if engine not in ("jax", "pallas") or rows <= 0 or steps <= 0 or block < 0:
        raise ValueError("Invalid solve dimensions or engine.")
    if any(label not in analysis.outputs or width <= 0 for label, _, width in samples):
        raise ValueError("Expected known outputs with positive sample widths.")
    costs = []
    for a in analysis.candidates():
        calls = [(c, n) for label, c, n in samples if label in a.consumers]
        if not calls:
            continue
        uses = rows * steps * sum(n for _, n in calls)
        size = prod(a.shape) * a.dtype.itemsize
        axes = a.dependencies
        if axes <= {"policy"}:
            count = rows if axes else 1
            peak = writes = count * size
            reads = uses * size
        elif engine == "pallas":
            count = uses
            peak = writes = reads = 0
        else:
            count = peak = 0
            for context, width in calls:
                durations = "duration" in axes
                varying = "policy" in axes or (
                    durations and context.kind in ("point", "target")
                )
                cells = width if durations else 1
                count += steps * cells * (rows if varying else 1)
                live = min(block or rows, rows) if varying else 1
                peak = max(peak, live * cells * size)
            writes = count * size
            reads = uses * size
        costs.append(SolveCost(a.var, count, uses, peak, writes, reads))
    return tuple(costs)


def policy_cut(analysis: Analysis, costs: Sequence[SolveCost]) -> Any:
    """Rank one reusable policy cut by avoided equation visits per live byte."""
    choices = [
        c
        for c in costs
        if analysis[c.cut].dependencies == {"policy"}
        and c.uses > c.evaluations
        and c.peak_bytes
    ]
    best = max(
        choices,
        key=lambda c: (
            (c.uses - c.evaluations) * analysis[c.cut].operations / c.peak_bytes
        ),
        default=None,
    )
    return best.cut if best is not None else None

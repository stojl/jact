"""Static exogenous field graph and traced per-context evaluation."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from ._cashflow_ir import IdentityCallable
from ._field_values import as_field_value
from ._local import Mode, Pointwise, Role, apply, legacy_view
from ._pointwise import PreparedRate
from ._sampling import Context
from .model import _GroupedSlice
from .typing import Intensity

Derived = Mapping[str, Callable[..., Any]]
_RESERVED = frozenset({"t", "d", "initial", "initial_duration"})


@dataclass(frozen=True, eq=False)
class _Node:
    name: str
    fn: Callable[..., Any]
    dependencies: tuple[str, ...]
    needs_time: bool
    needs_duration: bool

    @property
    def pointwise(self) -> bool:
        return isinstance(self.fn, Pointwise)

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                id(self.fn),
                self.dependencies,
                self.needs_time,
                self.needs_duration,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Node):
            return NotImplemented
        return (
            self.name == other.name
            and self.fn is other.fn
            and self.dependencies == other.dependencies
            and self.needs_time == other.needs_time
            and self.needs_duration == other.needs_duration
        )


@dataclass(frozen=True)
class FieldGraph:
    nodes: tuple[_Node, ...]
    shared: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        model: Derived | None,
        cashflows: Derived | None,
        solve: Derived | None,
        inputs: Mapping[str, Any],
        shared: frozenset[str] = frozenset(),
    ) -> FieldGraph:
        definitions: dict[str, Callable[..., Any]] = {}
        for scope, mapping in (
            ("model", model),
            ("cashflow", cashflows),
            ("solve", solve),
        ):
            if mapping is None:
                continue
            if not isinstance(mapping, Mapping):
                raise TypeError(f"{scope} derived must be a mapping.")
            for name, fn in mapping.items():
                if not isinstance(name, str) or not name.isidentifier():
                    raise ValueError(f"Invalid derived field name {name!r}.")
                if name in _RESERVED:
                    raise ValueError(f"Derived field {name!r} is reserved.")
                if name in definitions:
                    raise ValueError(f"Duplicate derived field name {name!r}.")
                if name in inputs:
                    raise ValueError(
                        f"Derived field {name!r} collides with a solve input."
                    )
                if not callable(fn):
                    raise TypeError(f"Derived field {name!r} must be callable.")
                definitions[name] = fn

        dependencies_by_name: dict[str, tuple[str, ...]] = {}
        for name, fn in definitions.items():
            try:
                signature = inspect.signature(fn)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"Derived field {name!r} needs an inspectable signature."
                ) from exc
            dependencies: list[str] = []
            for parameter in signature.parameters.values():
                if parameter.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                    inspect.Parameter.POSITIONAL_ONLY,
                ):
                    raise TypeError(
                        f"Derived field {name!r} needs named parameters "
                        "without *args or **kwargs."
                    )
                if (
                    parameter.name not in definitions
                    and parameter.name not in inputs
                    and parameter.name not in {"t", "d"}
                ):
                    if parameter.default is inspect.Parameter.empty:
                        raise ValueError(
                            f"Derived field {name!r} has missing dependency "
                            f"{parameter.name!r}."
                        )
                    continue
                dependencies.append(parameter.name)
            dependencies_by_name[name] = tuple(dependencies)

        ordered_nodes: dict[str, _Node] = {}
        visiting: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                raise ValueError(f"Cycle in derived fields involving {name!r}.")
            if name in ordered_nodes:
                return
            visiting.add(name)
            dependencies = dependencies_by_name[name]
            for dependency in dependencies:
                if dependency in definitions:
                    visit(dependency)
            visiting.remove(name)
            derived_dependencies = [
                ordered_nodes[dependency]
                for dependency in dependencies
                if dependency in ordered_nodes
            ]
            ordered_nodes[name] = _Node(
                name=name,
                fn=definitions[name],
                dependencies=dependencies,
                needs_time="t" in dependencies
                or any(node.needs_time for node in derived_dependencies),
                needs_duration="d" in dependencies
                or any(node.needs_duration for node in derived_dependencies),
            )

        for field in definitions:
            visit(field)
        return cls(tuple(ordered_nodes.values()), shared)

    @functools.cached_property
    def by_name(self) -> dict[str, _Node]:
        return {node.name: node for node in self.nodes}

    def call(
        self,
        fn: Any,
        args: tuple[Any, ...],
        values: Mapping[str, Any],
        mode: Mode,
        label: str = "Callable",
    ) -> Any:
        """Call a pointwise or array-aware function with resolved values."""
        nodes = self.by_name
        if isinstance(fn, IdentityCallable):
            fn = fn.fn
        if isinstance(fn, PreparedRate):
            return fn.vector(values)
        if isinstance(fn, Pointwise):
            values = fn.select(values, len(args))
            roles: dict[str, Role] = {}
            for name in values:
                node = nodes.get(name)
                if name == "t":
                    roles[name] = "time"
                elif name == "d":
                    roles[name] = "exec"
                elif name in self.shared:
                    roles[name] = "shared"
                elif node is None:
                    roles[name] = "policy"
                elif node.pointwise:
                    roles[name] = "exec"
                else:
                    raise TypeError(
                        f"{label} is pointwise but reads array-aware derived "
                        f"field {name!r}. Mark that field with pointwise()."
                    )
            return apply(fn, args, values, roles, mode, label)
        converted = {
            name: legacy_view(value, nodes[name].needs_duration)
            if name in nodes and nodes[name].pointwise
            else value
            for name, value in values.items()
        }
        return fn(*args, **converted)

    def prune(self, consumers: Iterable[Any]) -> FieldGraph:
        """Keep only fields some consumer can read.

        Pointwise functions name what they read. Any other callable receives
        every field, so the graph is kept whole.
        """
        needed: set[str] = set()
        for fn in consumers:
            names = _reads(fn)
            if names is None:
                return self
            needed.update(names)
        keep: set[str] = set()
        pending = [n for n in needed if n in self.by_name]
        while pending:
            name = pending.pop()
            if name in keep:
                continue
            keep.add(name)
            pending.extend(
                d for d in self.by_name[name].dependencies if d in self.by_name
            )
        if len(keep) == len(self.nodes):
            return self
        return FieldGraph(tuple(n for n in self.nodes if n.name in keep), self.shared)

    def _node_value(self, node: _Node, values: Mapping[str, Any]) -> Any:
        arguments = {dep: values[dep] for dep in node.dependencies}
        return as_field_value(
            self.call(node.fn, (), arguments, "field", f"Derived field {node.name!r}"),
            f"Derived field {node.name!r}",
        )

    def input_only(self, inputs: dict[str, Any]) -> dict[str, Any]:
        values = dict(inputs)
        for node in self.nodes:
            if not node.needs_time and not node.needs_duration:
                values[node.name] = self._node_value(node, values)
        return values

    def duration_only(self, inputs: dict[str, Any], d: jnp.ndarray) -> dict[str, Any]:
        """Resolve fields fixed by one canonical duration grid."""
        values = {**inputs, "d": d}
        resolved: dict[str, Any] = {}
        for node in self.nodes:
            if node.needs_duration and not node.needs_time:
                value = self._node_value(node, values)
                values[node.name] = value
                resolved[node.name] = value
        return resolved


def _reads(fn: Any) -> frozenset[str] | None:
    if fn is None or not callable(fn):
        return frozenset()
    if isinstance(fn, IdentityCallable):
        fn = fn.fn
    if isinstance(fn, _GroupedSlice):
        fn = fn.group
    if isinstance(fn, PreparedRate):
        return frozenset(fn.inputs or ("features",))
    if isinstance(fn, Pointwise):
        return fn.reads()
    return None


class FieldRuntime:
    """Resolve fields once per trace context within a numerical step.

    Duration-only grid fields are computed before the scan. Time-only fields
    are shared by grid and point evaluations in the same step phase.
    """

    def __init__(
        self,
        graph: FieldGraph,
        inputs: dict[str, Any],
        grid_fields: Mapping[Context, dict[str, Any]] | None = None,
        grid_outputs: Mapping[object, jnp.ndarray] | None = None,
    ):
        self.graph = graph
        self.inputs = inputs
        self.grid_fields = grid_fields if grid_fields is not None else {}
        self.grid_outputs: Mapping[object, jnp.ndarray] = (
            grid_outputs if grid_outputs is not None else {}
        )
        self.cache: dict[Context, dict[str, Any]] = {}
        self.groups: dict[tuple[Context, int], jnp.ndarray] = {}

    def evaluate(
        self, fn: Intensity, key: Context, t: jnp.ndarray, d: jnp.ndarray
    ) -> jnp.ndarray:
        values = self.resolve(key, t, d)
        core = fn.fn if isinstance(fn, IdentityCallable) else fn
        if isinstance(core, PreparedRate):
            return core.evaluate(key, t, d, core.row(values))
        if isinstance(fn, _GroupedSlice):
            group = key, id(fn.group)
            if group not in self.groups:
                self.groups[group] = jnp.asarray(
                    self.graph.call(
                        fn.group, (t, d), values, "group", "Grouped intensity"
                    )
                )
            return fn.select(self.groups[group])
        return jnp.asarray(
            self.graph.call(core, (t, d), values, "grid", "Intensity or payment")
        )

    def resolve(
        self,
        key: Context,
        t: jnp.ndarray | None = None,
        d: jnp.ndarray | None = None,
    ) -> dict[str, Any]:
        if key in self.cache:
            return self.cache[key]
        if d is not None and t is not None:
            values = dict(self.resolve(Context("time", key.phase), t))
        else:
            values = dict(self.inputs)
        if d is not None:
            values.update(self.grid_fields.get(key, {}))
        if t is not None:
            values["t"] = t
        if d is not None:
            values["d"] = d
        for node in self.graph.nodes:
            if node.name in values:
                continue
            if (node.needs_time and t is None) or (node.needs_duration and d is None):
                continue
            values[node.name] = self.graph._node_value(node, values)
        values.pop("t", None)
        values.pop("d", None)
        self.cache[key] = values
        return values

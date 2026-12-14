"""Static exogenous field graph and traced per-context evaluation."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from ._cashflow_ir import IdentityCallable
from ._field_values import as_field_value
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

    @classmethod
    def build(
        cls,
        model: Derived | None,
        cashflows: Derived | None,
        solve: Derived | None,
        inputs: Mapping[str, Any],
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
        return cls(tuple(ordered_nodes.values()))

    def input_only(self, inputs: dict[str, Any]) -> dict[str, Any]:
        values = dict(inputs)
        for node in self.nodes:
            if not node.needs_time and not node.needs_duration:
                values[node.name] = as_field_value(
                    node.fn(**{dep: values[dep] for dep in node.dependencies}),
                    f"Derived field {node.name!r}",
                )
        return values

    def duration_only(self, inputs: dict[str, Any], d: jnp.ndarray) -> dict[str, Any]:
        """Resolve fields fixed by one canonical duration grid."""
        values = {**inputs, "d": d}
        resolved: dict[str, Any] = {}
        for node in self.nodes:
            if node.needs_duration and not node.needs_time:
                value = as_field_value(
                    node.fn(**{dep: values[dep] for dep in node.dependencies}),
                    f"Derived field {node.name!r}",
                )
                values[node.name] = value
                resolved[node.name] = value
        return resolved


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
            return core.evaluate(key, t, d, values["features"])
        if isinstance(fn, _GroupedSlice):
            group = key, id(fn.group)
            if group not in self.groups:
                self.groups[group] = jnp.asarray(fn.group(t, d, **values))
            return fn.select(self.groups[group])
        return jnp.asarray(fn(t, d, **values))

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
            values[node.name] = as_field_value(
                node.fn(**{dep: values[dep] for dep in node.dependencies}),
                f"Derived field {node.name!r}",
            )
        values.pop("t", None)
        values.pop("d", None)
        self.cache[key] = values
        return values

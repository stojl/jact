"""Input schemas: input roles, shapes and dtypes without data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from ._local import Shared, split_shared

InputRole = Literal["policy", "shared"]
_RESERVED = frozenset({"initial", "initial_duration", "callback", "freeze_initial"})


@dataclass(frozen=True)
class InputSpec:
    """One named solve input.

    ``leaves`` hold intrinsic shapes. For a policy input they exclude the
    leading policy axis, so a vector of ages has scalar leaves. Scalar
    leaves of a policy input are shared constants, as in ordinary solves.
    """

    role: InputRole
    structure: Any
    leaves: tuple[jax.ShapeDtypeStruct, ...]
    batched: tuple[bool, ...]

    def abstract(self, batch_size: int) -> Any:
        leaves = [
            jax.ShapeDtypeStruct((batch_size, *x.shape), x.dtype) if b else x
            for x, b in zip(self.leaves, self.batched, strict=True)
        ]
        value = self.structure.unflatten(leaves)
        return Shared(value) if self.role == "shared" else value


def _spec(value: Any, role: InputRole, name: str) -> tuple[InputSpec, int | None]:
    leaves, structure = jax.tree.flatten(value)
    specs: list[jax.ShapeDtypeStruct] = []
    batched: list[bool] = []
    batch: int | None = None
    for leaf in leaves:
        shape = tuple(np.shape(leaf))
        dtype = jnp.result_type(leaf)
        policy = role == "policy" and bool(shape)
        if policy:
            if batch is None:
                batch = shape[0]
            elif batch != shape[0]:
                raise ValueError(
                    f"Input {name!r} mixes batch sizes {batch} and {shape[0]}."
                )
            shape = shape[1:]
        specs.append(jax.ShapeDtypeStruct(shape, dtype))
        batched.append(policy)
    return InputSpec(role, structure, tuple(specs), tuple(batched)), batch


@dataclass(frozen=True)
class InputSchema:
    """Roles, structures, shapes and dtypes of solve inputs without data.

    A schema is the binding contract between a model and its data. Policy
    inputs carry one leading policy axis on every nonscalar leaf. Shared
    inputs arrive whole. Both are runtime operands: new values with the same
    schema reuse a compiled solve. Values captured in Python closures are
    static and part of the compiled program instead.
    """

    inputs: tuple[tuple[str, InputSpec], ...]
    initial_states: tuple[str, ...] | None = None

    @classmethod
    def of(cls, *, initial_states: Any = None, **inputs: Any) -> InputSchema:
        """Infer a schema from example inputs. Wrap shared inputs in ``Shared``.

        ``initial_states`` optionally fixes the declared initial-state set,
        which is structural and part of the compiled program.
        """
        bad = _RESERVED.intersection(inputs)
        if bad:
            raise ValueError(f"Reserved input names: {', '.join(sorted(bad))}.")
        values, shared = split_shared(inputs)
        specs = []
        for name in sorted(values):
            role: InputRole = "shared" if name in shared else "policy"
            spec, _ = _spec(values[name], role, name)
            specs.append((name, spec))
        states = None
        if initial_states is not None:
            states = (
                (initial_states,)
                if isinstance(initial_states, str)
                else tuple(initial_states)
            )
        return cls(tuple(specs), states)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.inputs)

    @property
    def shared(self) -> frozenset[str]:
        return frozenset(n for n, s in self.inputs if s.role == "shared")

    def spec(self, name: str) -> InputSpec:
        return dict(self.inputs)[name]

    def abstract(self, batch_size: int) -> dict[str, Any]:
        """Shape-only inputs for ``batch_size`` policies, ready to trace."""
        return {name: spec.abstract(batch_size) for name, spec in self.inputs}

    def bind(self, inputs: Mapping[str, Any]) -> tuple[dict[str, Any], int | None]:
        """Check inputs against the schema and apply its shared bindings.

        Returns inputs with ``Shared`` markers and the policy batch size,
        or ``None`` when no policy leaf has a policy axis.
        """
        values, marked = split_shared(inputs)
        if set(values) != set(self.names):
            missing = sorted(set(self.names) - set(values))
            extra = sorted(set(values) - set(self.names))
            raise ValueError(
                f"Inputs do not match the schema: missing {missing}, "
                f"unexpected {extra}."
            )
        bound: dict[str, Any] = {}
        batch: int | None = None
        for name, spec in self.inputs:
            if name in marked and spec.role != "shared":
                raise ValueError(f"Input {name!r} is a policy input in the schema.")
            actual, size = _spec(values[name], spec.role, name)
            if actual.structure != spec.structure or len(actual.leaves) != len(
                spec.leaves
            ):
                raise ValueError(f"Input {name!r} has a different tree structure.")
            for got, want, a, b in zip(
                actual.leaves, spec.leaves, actual.batched, spec.batched, strict=True
            ):
                if got.shape != want.shape or got.dtype != want.dtype or a != b:
                    raise ValueError(
                        f"Input {name!r} has leaf {got.shape} {got.dtype}, "
                        f"expected {want.shape} {want.dtype}."
                    )
            if size is not None:
                if batch is not None and size != batch:
                    raise ValueError(
                        f"Input {name!r} has {size} policies, expected {batch}."
                    )
                batch = size
            value = values[name]
            bound[name] = Shared(value) if spec.role == "shared" else value
        return bound, batch

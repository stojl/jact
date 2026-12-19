"""JAX and Triton interfaces used only by the optional forward solver."""

from __future__ import annotations

from functools import cache
from importlib import metadata
from typing import Any

import jax
import jaxlib

from ._tracing import transformed

_VALIDATED = ("0.4.38", "0.7.2")


@cache
def _cuda_packages() -> tuple[str, str]:
    return metadata.version("jax-cuda12-plugin"), metadata.version("jax-cuda12-pjrt")


@cache
def pallas_api() -> tuple[Any, Any]:
    from jax.experimental import pallas
    from jax.experimental.pallas import triton

    params = getattr(triton, "CompilerParams", None) or getattr(
        triton, "TritonCompilerParams"
    )
    return pallas, params


def stack_exclusion(device) -> str | None:
    platform = device.client.platform_version.lower()
    if "cuda 12" not in platform:
        return f"Pallas requires NVIDIA CUDA 12, found {platform!r}."
    try:
        plugin, pjrt = _cuda_packages()
    except metadata.PackageNotFoundError as exc:
        return f"Missing {exc.name}. Install the matching JAX CUDA 12 packages."
    version = jax.__version__
    lib = getattr(jaxlib, "__version__", None)
    if version not in _VALIDATED or (lib, plugin, pjrt) != (version,) * 3:
        return (
            "Pallas requires matching JAX, jaxlib, CUDA 12 plugin and PJRT "
            f"versions ({' or '.join(_VALIDATED)}). "
            f"Found {version}, {lib}, {plugin}, {pjrt}."
        )
    try:
        pallas_api()
    except (ImportError, AttributeError) as exc:
        return f"Missing Pallas Triton API for JAX {version}: {exc}."
    return None


def auto_exclusion() -> str | None:
    if transformed():
        return "Transformed automatic solves use JAX."
    if jax.__version__ != "0.4.38":
        return "Automatic Pallas selection is calibrated for JAX 0.4.38 only."
    return None


def operation(eqn) -> str:
    # The same nested JIT is called pjit in 0.4.38 and jit in 0.7.2.
    name = eqn.primitive.name
    return "jit" if name == "pjit" else name


def subprograms(eqn) -> tuple[Any, ...]:
    """Closed primal programs evaluated by the forward-only interpreter."""
    name = operation(eqn)
    if name == "jit":
        return (eqn.params["jaxpr"],)
    if name == "custom_jvp_call":
        return (eqn.params["call_jaxpr"],)
    if name == "cond":
        return eqn.params["branches"]
    return ()


def literal(var):
    # Weak literals in select_n inherit the predicate dtype in Triton 0.4.38.
    return var.aval.dtype.type(var.val) if hasattr(var, "val") else None


# Guard operands even when differentiating a previously traced jit. Leave
# batching to pallas_call, which maps a separate launch axis over the grid.
@jax.custom_jvp
def forward(x):
    return x


@forward.defjvp
def _no_derivative(*args):
    raise ValueError("Pallas is forward-only. Use model.solve for derivatives.")


def masked_store(ref, index, value, *, mask):
    """Triton moved masked stores to a backend-specific ref API."""
    from jax.experimental.pallas import triton

    store = getattr(triton, "store", None)
    if store is None:
        pallas_api()[0].store(ref, index, value, mask=mask)
    else:
        store(ref.at[index], value, mask=mask)


def barrier():
    """Order the lanes of one program between steps (``__syncthreads``)."""
    from jax.experimental.pallas import triton

    triton.debug_barrier()

"""JAX compatibility for deciding when an outer transformation owns a trace."""


def transformed() -> bool:
    # Tracer checks on operands miss models that close over the only tracer.
    from jax._src import core

    return not core.trace_state_clean()

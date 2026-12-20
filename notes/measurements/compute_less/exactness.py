"""Float64 check that the 10-year ring is exact only where functions saturate.

Compares terminal PV by component on the income protection model and its
capped variant (disabled mortality loading reads min(d, 10)), full grid
against the ring with a 10-year tail, on the JAX engine with 64 policies.

Run: JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH=src:benchmarks:tests:. \
    python exactness.py
"""

import json
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import product_workload as ip

from jact.experimental import pointwise

assert jax.config.jax_enable_x64, "Run in float64."
capped = pointwise(
    lambda t, d, *, attained, female: (
        ip._gompertz(attained, female)
        * (1.0 + 4.0 * jnp.exp(-1.5 * jnp.minimum(d, 10.0)))
    )
)
inputs = ip.portfolio(64, dtype=jnp.float64)


def pv(variant, limit):
    death = capped if variant == "capped" else ip._disabled_death
    options = {} if limit is None else dict(probability_duration_limit=limit)
    with patch.object(ip, "_disabled_death", death):
        result = ip.solve(
            "pointwise",
            inputs,
            ip.tables(jnp.float64),
            horizon=30,
            engine="jax",
            **options,
        )
    return np.stack([np.asarray(v) for v in result.cashflows["pv"].values()])


def relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


full = {v: pv(v, None) for v in ("original", "capped")}
ring = {v: pv(v, 10.0) for v in ("original", "capped")}
print(
    json.dumps(
        dict(
            capped_vs_original_full=relative(full["capped"], full["original"]),
            original_ring_vs_full=relative(ring["original"], full["original"]),
            capped_ring_vs_full=relative(ring["capped"], full["capped"]),
        )
    )
)

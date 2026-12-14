"""Interleave the two prepared executables to investigate process-to-process noise."""

import hashlib
import json
from functools import partial
from pathlib import Path

import jax
from benchmark_disability import COMPRESSED, FULL, errors, inputs, rates, timed, value
from compare_solvers import environment


def paired(n, engine, limits, block):
    data = jax.block_until_ready(inputs(n))
    common = dict(shared=True, limits=limits)
    reference = jax.jit(partial(value, "ordinary", "jax", **common))(*data)
    calls = {}
    rows = {}
    for mode in ("manual", "automatic"):
        model = partial(value, mode, engine, **common, block=block)
        lowered = jax.jit(model).lower(*data)
        exe = lowered.compile()
        error = errors(reference, exe(*data))

        def stage(x, prior, tables):
            bound = rates(mode, x, prior, tables, True, limits, block)
            return tuple(
                {id(a): a for fn in bound.values() for a in fn.operands}.values()
            )

        prep = jax.jit(stage).lower(*data).compile()
        jax.block_until_ready(prep(*data))
        calls[mode] = (exe, prep)
        rows[mode] = dict(
            temporary_bytes=exe.memory_analysis().temp_size_in_bytes,
            preparation_temporary_bytes=prep.memory_analysis().temp_size_in_bytes,
            triton_calls=lowered.as_text().count(
                "stablehlo.custom_call @__gpu$xla.gpu.triton"
            ),
            error=error,
            warm_ms=[],
            preparation_ms=[],
        )
    for index, name in enumerate(("warm_ms", "preparation_ms")):
        for i in range(32):
            for mode in reversed(calls) if i % 2 else calls:
                rows[mode][name].append(timed(calls[mode][index], *data)[1])
    print(
        json.dumps(
            dict(
                batch=n,
                engine=engine,
                limits=limits,
                block=block,
                dtype=str(data[0].dtype),
                variants=rows,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                **environment(),
                experiment_sha256=hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
            )
        ),
        flush=True,
    )
    if not jax.config.x64_enabled:
        paired(1025, "pallas", FULL, 0)
        paired(1025, "pallas", COMPRESSED, 0)
        paired(1025, "jax", COMPRESSED, 0)
        paired(8192, "pallas", COMPRESSED, 1024)
        paired(8192, "jax", COMPRESSED, 0)
        paired(8192, "jax", COMPRESSED, 1024)
    else:
        paired(1025, "jax", COMPRESSED, 0)

"""Interleave old and new bindings for changes of at least five percent."""

import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import median

import jax
from benchmark_disability import inputs, value
from compare_solvers import compare, environment

ROOT = Path(__file__).parent


def read(path):
    def key(x):
        return tuple(
            x[k]
            for k in (
                "shared",
                "compressed",
                "mode",
                "engine",
                "batch",
                "dtype",
                "block",
            )
        )

    return {key(row): row for row in map(json.loads, path.read_text().splitlines())}


if __name__ == "__main__":
    info = environment()
    info["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(info), flush=True)
    reference = read(ROOT / "../shared/results.jsonl")
    current = read(ROOT / "results.jsonl")
    assert current.keys() == reference.keys()
    for key, row in current.items():
        shared, compressed, mode, engine, batch, dtype, block = key
        if (dtype == "float64") != jax.config.x64_enabled:
            continue
        ratio = median(row["warm_ms"]) / median(reference[key]["warm_ms"])
        if abs(ratio - 1) < 0.05:
            continue
        case = partial(
            value, mode, engine, shared=shared, limits=tuple(row["limits"]), block=block
        )
        result = compare(
            {"legacy": case, "queries": partial(case, queries=True)},
            inputs(batch),
            batch,
            32,
            mass=1.0,
        )
        print(json.dumps(dict(case=key, historical_ratio=ratio, **result)), flush=True)

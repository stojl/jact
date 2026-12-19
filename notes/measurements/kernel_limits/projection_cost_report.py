"""Generate projection-cost-tables.md from the projection cost runs."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
GROUPS = {
    "threshold": "Chunked hazards: rates per exposure row",
    "register": "Cohorts in registers: exact point series",
    "lumps": "Transition lumps per edge",
}
VARIANTS = ("jax", "pallas", "pallas-projected", "pallas-projected-all")


def read(name):
    path = HERE / f"{name}.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {row["index"]: row for row in rows if "forward" in row}


def timing(variant):
    if variant is None:
        return "–"
    samples = sorted(variant["samples_ms"])
    return f"{variant['median_ms']:,.2f} [{samples[0]:,.2f}–{samples[-1]:,.2f}]"


def label(row):
    shape = f"{row['states']} × {row['components']}"
    return f"{shape} lumps" if row["lumps"] else shape


def table(group):
    after = read(f"projection-cost-{group}")
    before = read(f"projection-cost-{group}-before")
    if not after:
        return
    print(f"## {GROUPS[group]}")
    print()
    print(
        "| Case | Policies | Rows kept | JAX | Pallas | Projected | Projected, all rows"
        " | Pallas before | Projected before |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for index, row in sorted(after.items()):
        variants = row["forward"]["variants"]
        old = before.get(index, {}).get("forward", {}).get("variants", {})
        projection = row.get("projection", {})
        cells = [timing(variants.get(name)) for name in VARIANTS]
        cells += [timing(old.get("pallas")), timing(old.get("pallas-projected"))]
        print(
            f"| {label(row)} | {row['batch']:,} | {projection.get('rows', 0)} | "
            + " | ".join(cells)
            + " |"
        )
    print()
    print(
        "| Case | Scratch (MB): Pallas | Projected | Projected, all rows"
        " | Projected before | Compile (s): Pallas | Projected | Projected before |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for index, row in sorted(after.items()):
        variants = row["forward"]["variants"]
        old = before.get(index, {}).get("forward", {}).get("variants", {})

        def scratch(variant):
            if variant is None:
                return "–"
            return f"{variant['temporary_bytes'] / 1e6:,.1f}"

        def compile_s(variant):
            if variant is None:
                return "–"
            return f"{variant['compile_ms'] / 1000:,.1f}"

        print(
            f"| {label(row)} | "
            + " | ".join(
                [
                    scratch(variants.get("pallas")),
                    scratch(variants.get("pallas-projected")),
                    scratch(variants.get("pallas-projected-all")),
                    scratch(old.get("pallas-projected")),
                    compile_s(variants.get("pallas")),
                    compile_s(variants.get("pallas-projected")),
                    compile_s(old.get("pallas-projected")),
                ]
            )
            + " |"
        )
    print()
    errors = [
        max(v["max_abs_errors"] + v["update"]["max_abs_errors"])
        for row in after.values()
        for name, v in row["forward"]["variants"].items()
        if name != "jax"
    ]
    print(f"Largest absolute error against JAX: {max(errors):.1e}.")
    print()


if __name__ == "__main__":
    print("# Projection cost tables")
    print()
    print(
        "See [the report](projection-cost.md) for method and caveats. Warm times "
        "are medians in ms with the observed range over ten paired samples. "
        "*Before* is the same benchmark on `fec81c6`, where every eligible "
        "state rate was projected and lumps were not. Rows kept counts the "
        "exposure rows of the default projected plan."
    )
    print()
    for group in GROUPS:
        table(group)

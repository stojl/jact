"""Generate warp-rule-tables.md from the warp rule runs."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
GROUPS = {
    "chunked": "Chunked hazards and payments, 360 steps",
    "projected": "Which stages gain once projection removes the rates",
    "float64": "Float64",
    "heldout": "Held-out float32 cases",
    "rows": "Warps against exposure rows per state",
}


def read(name):
    path = HERE / f"{name}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [row for row in rows if "forward" in row]


def label(row):
    parts = [f"{row['states']} × {row['components']}"]
    if row.get("lumps"):
        parts[0] += " lumps"
    if row["batch"] != 8192:
        parts.append(f"{row['batch']:,} policies")
    if row.get("steps", 360) != 360:
        parts.append(f"{row['steps']} steps")
    if row.get("per_policy") is False:
        parts.append("one initial state")
    if row["projected"]:
        parts.append("projected")
    return ", ".join(parts)


def schedule(name, row):
    if name == "pallas":
        return (
            "default (" + "".join(str(s["warps"]) for s in row["rule"]["stages"]) + ")"
        )
    if name == "pallas-rule":
        return "rule (" + "".join(map(str, row["rule"]["selected"])) + ")"
    return name.removeprefix("pallas-")


def table(group):
    rows = read(f"warp-rule-{group}")
    if not rows:
        return
    print(f"## {GROUPS[group]}")
    print()
    print(
        "| Case | Schedule | Median [range] | vs default | Scratch (MB) | Compile (s) |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    errors = []
    for row in rows:
        variants = row["forward"]["variants"]
        base = variants["pallas"]["median_ms"]
        for name, v in variants.items():
            samples = sorted(v["samples_ms"])
            change = "" if name == "jax" else f"{v['median_ms'] / base - 1:+.1%}"
            if name != "jax":
                errors.append(max(v["max_abs_errors"] + v["update"]["max_abs_errors"]))
            print(
                f"| {label(row)} | {'JAX' if name == 'jax' else schedule(name, row)} | "
                f"{v['median_ms']:,.2f} [{samples[0]:,.2f}–{samples[-1]:,.2f}] | "
                f"{change} | {v['temporary_bytes'] / 1e6:,.1f} | "
                f"{v['compile_ms'] / 1000:,.1f} |"
            )
    print()
    print(f"Largest absolute error against JAX: {max(errors):.1e}.")
    print()


if __name__ == "__main__":
    print("# Warp rule tables")
    print()
    print(
        "See [the report](warp-rule.md) for method and caveats. Warm times are "
        "medians in ms with the observed range over ten paired samples, at 8,192 "
        "float32 policies unless stated. Digits give the warps of the stages "
        "of 64, 128, 256 and 512 lanes."
    )
    print()
    for group in GROUPS:
        table(group)

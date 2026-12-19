"""Generate projection-tables.md from the raw exposure projection runs."""

import json
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def read(name):
    for line in (ROOT / f"{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "device" not in row:
            yield row


def cell(samples):
    return f"{median(samples):.2f} [{min(samples):.2f}–{max(samples):.2f}]"


def line(*columns):
    print("|", " | ".join(map(str, columns)), "|")


def header(*columns):
    print()
    line(*columns)
    line(*["---"] * len(columns))


def mb(variant):
    return variant["temporary_bytes"] / 1e6


def calls(candidate, reference):
    """First whole call after which the candidate's total stays lower."""
    saving = reference["median_ms"] - candidate["median_ms"]
    upfront = (candidate["compile_ms"] + candidate["first_ms"]) - (
        reference["compile_ms"] + reference["first_ms"]
    )
    if saving <= 0:
        return "—"
    return max(1, ceil(upfront / saving + 1))


def describe(row):
    start = "per policy" if row["per_policy"] else "common"
    clock = f", {row['clock']} read time" if row["clock"] else ""
    return f"{row['states']} × {row['components']}{clock}", start


def cases(name, title):
    print(f"## {title}")
    header(
        "States × components",
        "Initial",
        "Policies",
        "Projected",
        "JAX",
        "Full-width Pallas",
        "Pallas",
        "Projected Pallas",
        "JAX / projected",
        "Pallas / projected",
        "Scratch MB (JAX, Pallas, projected)",
        "Compile s (full width, Pallas, projected)",
        "Calls to beat JAX",
        "Max error",
    )
    for row in read(name):
        if "index" not in row:
            continue
        forward = row["forward"]
        v = forward["variants"]
        jax, pallas, projected = v["jax"], v["pallas"], v["pallas-projected"]
        shape, start = describe(row)
        tasks = forward.get("projection", {}).get("tasks", 0)
        full = v.get("pallas-unchunked")
        errors = projected["max_abs_errors"] + projected["update"]["max_abs_errors"]
        line(
            shape,
            start,
            forward["batch"],
            f"{tasks} of {row['components']}",
            cell(jax["samples_ms"]),
            cell(full["samples_ms"]) if full else "—",
            cell(pallas["samples_ms"]),
            cell(projected["samples_ms"]),
            f"{jax['median_ms'] / projected['median_ms']:.2f}×",
            f"{pallas['median_ms'] / projected['median_ms']:.2f}×",
            f"{mb(jax):.2f}, {mb(pallas):.2f}, {mb(projected):.2f}",
            ", ".join(
                "—" if x is None else f"{x['compile_ms'] / 1e3:.1f}"
                for x in (full, pallas, projected)
            ),
            calls(projected, jax),
            f"{max(errors):.2g}",
        )


def prototype():
    print("## Generic projection against the two-state prototype")
    header(
        "Candidate", "Warm ms", "Compile s", "Scratch MB", "Max error", "Updated error"
    )
    for row in read("exposure-projection"):
        if row.get("case") != "prototype":
            continue
        for name, v in row["forward"]["variants"].items():
            line(
                name,
                cell(v["samples_ms"]),
                f"{v['compile_ms'] / 1e3:.1f}",
                f"{mb(v):.2f}",
                f"{max(v['max_abs_errors']):.2g}",
                f"{max(v['update']['max_abs_errors']):.2g}",
            )


def schedules():
    print("## Warp schedules")
    header(
        "States × components",
        "JAX",
        "Pallas 1111",
        "Pallas 1124",
        "Pallas 1122",
        "Projected 1111",
        "Projected 1124",
        "Projected 1122",
    )
    for row in read("exposure-schedules"):
        v = row["forward"]["variants"]
        line(
            describe(row)[0],
            *(
                cell(v[key]["samples_ms"])
                for key in (
                    "jax",
                    "pallas",
                    "pallas-1124",
                    "pallas-1122",
                    "pallas-projected",
                    "pallas-projected-1124",
                    "pallas-projected-1122",
                )
            ),
        )


if __name__ == "__main__":
    print("# Exposure projection tables")
    print()
    print(
        "See [the report](projection.md) for method and caveats. Warm times are "
        "medians [minimum–maximum] in ms over ten synchronized rounds. MB is "
        "decimal. Calls to beat JAX count compile and first execution, then "
        "warm calls. Max error is the largest absolute difference from JAX "
        "over every leaf, on the original and on changed inputs."
    )
    print()
    cases("exposure-projection", "Float32")
    print()
    prototype()
    print()
    schedules()
    print()
    cases("exposure-projection64", "Float64")

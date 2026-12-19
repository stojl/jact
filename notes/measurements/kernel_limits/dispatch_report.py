"""Verify the dispatch matrix and print a Markdown comparison from JSONL."""

import json
import sys
from itertools import product
from math import ceil
from statistics import median

from benchmark_dispatch import BATCHES, LAYOUTS, PROFILES, STEPS


def timing(stats):
    samples = stats["samples_ms"]
    if len(samples) != 10 or min(samples) <= 0 or median(samples) != stats["median_ms"]:
        raise ValueError(f"Invalid warm samples: {samples}")
    return f"{median(samples):.2f} [{min(samples):.2f}–{max(samples):.2f}]"


def report(rows):
    print("# Batch size and monthly steps on the dispatch workloads\n")
    print("Warm times are medians [minimum–maximum] in ms over ten paired rounds.")
    print("Compilation includes tracing and lowering. Calls estimate how many warm")
    print(
        "solves recover any extra Pallas compile time. "
        "See the [method](README.md#batch-size-and-step-count)."
    )
    for profile in PROFILES:
        print(f"\n## {profile.title()}\n")
        print(
            "| Policies | Steps | Output | JAX compile (ms) | Pallas compile (ms) | "
            "JAX warm | Pallas warm | Speedup | Calls |"
        )
        print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for batch, steps, layout in product(BATCHES, STEPS, LAYOUTS):
            row = rows[profile, batch, steps, layout]
            expected = []
            if layout != "terminal":
                records = steps if layout == "probability" else steps // 12
                expected.append([records + 1, batch, 3])
            if layout != "probability":
                expected.append([batch])
            if [x["shape"] for x in row["outputs"]] != expected:
                raise ValueError(
                    f"Unexpected output for {profile} {batch} {steps} {layout}"
                )
            a, b = (row["variants"][name] for name in ("jax", "pallas"))
            print(
                f"| {batch:,} | {steps} | {layout} | {a['compile_ms']:.0f} | "
                f"{b['compile_ms']:.0f} | {timing(a)} | {timing(b)} | "
                f"{b['speedup']:.2f}× | {b['compile_break_even_calls']} |"
            )


def total_ms(stats, calls):
    return stats["compile_ms"] + stats["first_ms"] + (calls - 1) * stats["median_ms"]


def reuse_report(rows):
    print("\n## Estimated cost with repeated calls\n")
    print("Each cell counts the profiles and layouts out of six where forced Pallas")
    print("costs less than JAX, including compilation and first execution. Portfolio")
    print("columns assume full batches with padding on the last call.\n")
    print("| Batch size | Steps | One call | 100,000 policies | 1,000,000 policies |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for batch, steps in product(BATCHES, STEPS):
        variants = [
            rows[profile, batch, steps, layout]["variants"]
            for profile, layout in product(PROFILES, LAYOUTS)
        ]
        counts = []
        for calls in (1, ceil(100_000 / batch), ceil(1_000_000 / batch)):
            wins = sum(
                total_ms(v["pallas"], calls) < total_ms(v["jax"], calls)
                for v in variants
            )
            counts.append(f"{wins} ({calls:,} calls)" if calls > 1 else str(wins))
        print(f"| {batch:,} | {steps} | " + " | ".join(counts) + " |")


if __name__ == "__main__":
    records = map(json.loads, sys.stdin)
    next(records)  # Environment
    rows = {}
    for row in records:
        key = row["profile"], row["batch"], row["steps"], row["scenario"]
        if key in rows:
            raise ValueError(f"Duplicate measurement for {key}")
        rows[key] = row
    expected = set(product(PROFILES, BATCHES, STEPS, LAYOUTS))
    if rows.keys() != expected:
        raise ValueError(
            f"Missing or unexpected measurements: {rows.keys() ^ expected}"
        )
    report(rows)
    reuse_report(rows)

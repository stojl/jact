"""Print the held-out comparison from validate_warps.py JSON lines."""

import json
import sys
from math import ceil
from statistics import median

from validate_warps import CASES, WARPS


def reuse(candidates, selected, best):
    """Compare early stopping and a timed search with compiling only one warp."""
    stats = {w: row["forward"]["variants"]["pallas"] for w, row in candidates.items()}
    tried = WARPS[: WARPS.index(selected) + 1] if selected else WARPS
    # When no candidate qualifies, retain the original one-warp executable.
    chosen = selected or 1
    extra_compile = sum(stats[w]["compile_ms"] for w in tried if w != 1)
    inspection = sum(candidates[w]["inspection_ms"] for w in tried)
    overhead = (
        extra_compile + inspection + stats[chosen]["first_ms"] - stats[1]["first_ms"]
    )

    def saving(w):
        return median(stats[1]["samples_ms"]) - median(stats[w]["samples_ms"])

    def calls(cost, w):
        return ceil(cost / saving(w)) if saving(w) > 0 else "never"

    # A timed search runs all candidates before serving the first request.
    full = median(stats[best]["samples_ms"]) - stats[1]["first_ms"]
    for w, data in stats.items():
        samples = data["samples_ms"]
        full += data["first_ms"] + 3 * median(samples) + sum(samples)
        if w != 1:
            full += data["compile_ms"]
    return (
        f"{extra_compile / 1000:.2f} | {inspection / 1000:.2f} | "
        f"{saving(chosen):.2f} | {calls(overhead, chosen)} | "
        f"{full / 1000:.2f} | {calls(full, best)}"
    )


def report(rows):
    by_key = {}
    for row in rows:
        key = row["axis"], row["value"], row["warps"]
        if key in by_key:
            raise ValueError(f"Duplicate measurement for {key}")
        by_key[key] = row

    costs = []
    cases = dict.fromkeys(CASES)
    for axis, value, _ in by_key:
        cases[axis, value] = None
    with_costs = any("inspection_ms" in row for row in by_key.values())
    for axis, value in cases:
        times = {}
        selected = None
        cells = []
        for warps in WARPS:
            row = by_key[axis, value, warps]
            spill = row["max_spill_stores"]
            if selected is None and spill <= 400:
                selected = warps
            samples = row["forward"]["variants"]["pallas"]["samples_ms"]
            times[warps] = median(samples)
            cells.append(
                f"{spill} B, {times[warps]:.2f} [{min(samples):.2f}–{max(samples):.2f}]"
            )
        best = min(times, key=times.__getitem__)
        penalty = f"{times[selected] / times[best] - 1:.1%}" if selected else "—"
        if with_costs:
            candidates = {w: by_key[axis, value, w] for w in WARPS}
            costs.append(f"| {axis} {value} | {reuse(candidates, selected, best)} |")
        print(
            f"| {axis} {value} | {' | '.join(cells)} | "
            f"{selected or '—'} | {best} | {penalty} |"
        )

    if costs:
        print("", *costs, sep="\n")


if __name__ == "__main__":
    records = map(json.loads, sys.stdin)
    next(records)  # Environment
    report(records)

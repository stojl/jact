"""Tables for the tuning reuse runs in reuse.jsonl (markdown on stdout)."""

import json
from collections import defaultdict
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("tune", "ordinary", "prepared-jax-rule", "prepared-pallas-rule")


def crossover(a, b):
    """First batch count from which ``a`` costs less in total than ``b``."""
    setup = a["setup"] - b["setup"]
    saving = (b["warm_median_ms"] - a["warm_median_ms"]) / 1e3
    if setup <= 0:
        return 1
    if saving <= 0:
        return None
    return ceil(setup / saving) + 1


def main():
    runs = defaultdict(list)
    for line in (HERE / "reuse.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "mode" not in row:
            continue
        if "failure" not in row:
            row["setup"] = row["construct_s"] + row["first_s"]
        runs[row["workload"], row["engine"]].append(row)
    print("| Workload | Engine | Pass | Mode | Selected | Setup (s) | Warm (ms) |")
    print("| --- | --- | ---: | --- | --- | ---: | ---: |")
    for (workload, engine), rows in runs.items():
        seen = defaultdict(int)
        for row in rows:
            seen[row["mode"]] += 1
            if "failure" in row:
                cells = ("does not lower", "–", "–")
            else:
                cells = (
                    row["selected"],
                    f"{row['setup']:.2f}",
                    f"{row['warm_median_ms']:.2f}",
                )
            print(
                f"| {workload} | {engine} | {seen[row['mode']]} | {row['mode']} | "
                + " | ".join(cells)
                + " |"
            )
    print()
    print(
        "| Workload | Engine | Pass | Tuning beats ordinary from | Best prepared"
        " beats ordinary from | Tuning beats best prepared from |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for (workload, engine), rows in runs.items():
        passes = defaultdict(dict)
        count = defaultdict(int)
        for row in rows:
            count[row["mode"]] += 1
            if "failure" not in row:
                passes[count[row["mode"]]][row["mode"]] = row
        for index, modes in sorted(passes.items()):
            tune = modes["tune"]
            prepared = [modes[m] for m in MODES[2:] if m in modes]
            best = min(prepared, key=lambda r: r["warm_median_ms"])

            def fmt(value):
                return "never" if value is None else f"{value:,}"

            ordinary = modes.get("ordinary")
            cells = (
                fmt(crossover(tune, ordinary)) if ordinary else "–",
                fmt(crossover(best, ordinary)) if ordinary else "–",
                fmt(crossover(tune, best)),
            )
            print(f"| {workload} | {engine} | {index} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

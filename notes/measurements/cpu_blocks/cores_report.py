"""Render the CPU core sweep: one benchmark file per affinity mask."""

import json
import sys
from pathlib import Path
from statistics import median


def load(paths):
    runs = {}
    for path in paths:
        header, *rows = map(json.loads, Path(path).read_text().splitlines())
        cores = len(header["environment"]["affinity"])
        assert cores not in runs, path
        assert header["options"]["blocks"] == [2048], path
        for row in rows:
            variants = row["variants"]
            assert set(variants) == {"full", "2048"}
            for v in variants.values():
                assert len(v["samples_ms"]) == header["options"]["repeats"]
        runs[cores] = {row["workload"]: row for row in rows}
    names = [set(rows) for rows in runs.values()]
    assert all(n == names[0] for n in names), "every mask must run every workload"
    return dict(sorted(runs.items())), list(next(iter(runs.values())))


def report(paths):
    runs, names = load(paths)
    single = min(runs)
    print("| Model | Cores | Full ms (range) | Block ms (range) | Block speedup "
          f"| Full scaling vs {single} | Block scaling vs {single} | Max error |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in names:
        base = {k: median(runs[single][name]["variants"][k]["samples_ms"])
                for k in ("full", "2048")}
        for cores, rows in runs.items():
            v = rows[name]["variants"]
            full, block = (v[k]["samples_ms"] for k in ("full", "2048"))
            mf, mb = median(full), median(block)
            print(
                f"| {name} | {cores} | {mf:.2f} ({min(full):.2f}–{max(full):.2f}) "
                f"| {mb:.2f} ({min(block):.2f}–{max(block):.2f}) | {mf / mb:.2f}× "
                f"| {base['full'] / mf:.2f}× | {base['2048'] / mb:.2f}× "
                f"| {max(v['2048']['max_abs_errors']):.2g} |"
            )
    print("\n| Model | Full scratch MiB | Block scratch MiB | Full compile ms | "
          "Block compile ms |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name in names:
        v = runs[max(runs)][name]["variants"]
        print(
            f"| {name} | {v['full']['temporary_bytes'] / 2**20:.2f} "
            f"| {v['2048']['temporary_bytes'] / 2**20:.2f} "
            f"| {v['full']['compile_ms']:.0f} | {v['2048']['compile_ms']:.0f} |"
        )


if __name__ == "__main__":
    report(sys.argv[1:])

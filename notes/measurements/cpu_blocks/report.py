"""Render CPU comparisons from the benchmark's JSON lines."""

import json
import sys
from pathlib import Path
from statistics import median


def report(path):
    header, *rows = map(json.loads, Path(path).read_text().splitlines())
    options = header["options"]
    expected = {(n, w) for n in options["batches"] for w in options["workloads"]}
    previous = None
    for row in rows:
        n = row["batch"]
        if n != previous:
            dtype = row["inputs"][0]["dtype"]
            assert dtype == ("float64" if header["environment"]["x64"] else "float32")
            print(f"\n## {n:,} policies in {dtype}\n")
            print(
                "| Model | Block | Warm ms (range) | Speedup | "
                "Scratch MiB | Compile ms | First ms | Max error |"
            )
            print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            previous = n
        expected.remove((n, row["workload"]))
        variants = row["variants"]
        assert set(variants) == {"full", *(str(b) for b in options["blocks"] if b < n)}
        assert all(t["dtype"] == row["inputs"][0]["dtype"] for t in row["outputs"])
        baseline = median(variants["full"]["samples_ms"])
        for width, v in variants.items():
            samples = v["samples_ms"]
            assert len(samples) == options["repeats"]
            ms = median(samples)
            print(
                f"| {row['workload']} | {width} | {ms:.2f} "
                f"({min(samples):.2f}–{max(samples):.2f}) | {baseline / ms:.2f}× "
                f"| {v['temporary_bytes'] / 2**20:.2f} | {v['compile_ms']:.0f} "
                f"| {v['first_ms']:.2f} | {max(v['max_abs_errors']):.2g} |"
            )
    assert not expected, expected


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(path)

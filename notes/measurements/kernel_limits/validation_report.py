"""Generate the tables in validation-tables.md from the raw GPU measurements."""

import json
from math import floor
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


def stages():
    print("## Schedules")
    header(
        "Case",
        "Bits",
        "Policies",
        "Steps",
        "Warps",
        "JAX",
        "Default",
        "Selected",
        "Time vs default",
        "JAX / selected",
    )
    for filename in ("stage-heldout", "stage-heldout64"):
        for row in read(filename):
            forward = row["forward"]
            variants = forward["variants"]
            ref, default, chosen = (
                variants[key]["median_ms"] for key in ("jax", "pallas", "selected")
            )
            assert (
                variants["pallas"]["temporary_bytes"]
                == variants["selected"]["temporary_bytes"]
            )
            line(
                row["case"],
                row["itemsize"] * 8,
                forward["batch"],
                row["steps"],
                "".join(map(str, row["selected"])),
                *(
                    cell(variants[key]["samples_ms"])
                    for key in ("jax", "pallas", "selected")
                ),
                f"{chosen / default - 1:+.1%}"
                if abs(chosen / default - 1) >= 0.0005
                else "0.0%",
                f"{ref / chosen:.2f}×",
            )


def variants(title, *filenames):
    print(f"\n## {title}")
    header(
        "Case",
        "Policies",
        "Candidate",
        "Warm ms",
        "Compile s",
        "First ms",
        "Scratch MB",
        "Prepared MB",
        "Max error",
        "Calls vs JAX",
    )
    for filename in filenames:
        for row in read(filename):
            forward = row["forward"]
            base = forward["variants"]["jax"]
            for name, stats in forward["variants"].items():
                errors = [
                    *stats["max_abs_errors"],
                    *stats.get("update", {}).get("max_abs_errors", []),
                ]
                line(
                    row.get("axis", row.get("case")),
                    forward["batch"],
                    name,
                    cell(stats["samples_ms"]),
                    f"{stats['compile_ms'] / 1000:.2f}",
                    f"{stats['first_ms']:.2f}",
                    f"{stats['temporary_bytes'] / 1e6:.2f}",
                    f"{stats.get('prepared_bytes', 0) / 1e6:.2f}",
                    f"{max(errors):.2g}",
                    crossover(
                        stats["compile_ms"] + stats["first_ms"] - stats["median_ms"],
                        stats["median_ms"],
                        base["compile_ms"] + base["first_ms"] - base["median_ms"],
                        base["median_ms"],
                    ),
                )


def crossover(cost, warm, base_cost, base_warm):
    """First positive integer call count after which a plan stays ahead."""
    if warm >= base_warm:
        return "—"
    return max(1, floor((cost - base_cost) / (base_warm - warm)) + 1)


def reuse():
    print("\n## Reuse")
    header(
        "Case",
        "Run",
        "Candidate",
        "Upfront s",
        "Warm ms",
        "Calls vs JAX",
        "Predicted s",
        "Measured s",
        "Error",
    )
    for row in read("plan-reuse"):
        stats = row["variants"]
        base = stats["jax"]
        base_warm = median(base["samples_ms"])
        base_cost = base["compile_ms"] + base["first_ms"] - base_warm
        for name in [*stats, "search"]:
            search = name == "search"
            plan = stats[row["winner"] if search else name]
            samples, validation = plan["samples_ms"], plan["validation_ms"]
            warm = median(samples)
            upfront = (
                row["search_ms"] if search else plan["compile_ms"] + plan["first_ms"]
            )
            count = len(validation) if search else len(validation) - 1
            predicted = upfront + warm * count
            actual = upfront + sum(validation[:count])
            cost = upfront if search else upfront - warm
            calls = crossover(cost, warm, base_cost, base_warm)
            label = f"search → {row['winner']}" if search else name
            line(
                row["case"],
                2 if row["reverse"] else 1,
                label,
                f"{upfront / 1000:.2f}",
                cell(samples),
                calls,
                f"{predicted / 1000:.2f}",
                f"{actual / 1000:.2f}",
                f"{predicted / actual - 1:+.2%}",
            )


if __name__ == "__main__":
    print("# RTX A4000 validation tables\n")
    print(
        "See [the report](validation.md) for methods, caveats and reproduction. "
        "Warm times are medians [minimum–maximum] in ms. MB is decimal. "
        "Reuse totals cover 16 batches. Upfront cost includes the first call "
        "for a fixed candidate or the entire search for a tuned choice. "
        "A dash means no sustained win over ordinary JAX. The tree and "
        "payment tables estimate calls from a single paired comparison. "
        "The reuse table shows separate fresh processes.\n"
    )
    stages()
    variants("Tree routing", "tree-candidates-8192", "tree-candidates-1025")
    variants("Payments", "payment-projection")
    reuse()

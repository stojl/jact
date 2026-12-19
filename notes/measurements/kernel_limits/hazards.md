# Chunked hazards with cohorts in memory

19 December 2026 · NVIDIA RTX A4000 · JAX 0.7.2 on CUDA 12

[All medians, ranges, scratch, compile times and spills](hazard-tables.md)
come from the [timing](hazard_chunks.py), [stage](hazard_elements.py) and
[spill](hazard_ptxas.py) runs. Automatic dispatch and whole-plan tuning are
unchanged. Forced Pallas changes in one way: from 16 grid hazards or 16
grid payment tasks, each step evaluates every grid output a few lanes at a
time and keeps the cohorts in memory.

## Full-width hazards spilled from eight states

The persistent kernel held each duration-resolved state's cohorts as one
vector across the stage width. Each step evaluated every hazard over that
width with one vectorized call. At 512 lanes and one warp each thread holds
16 elements of every cohort and of every hazard. At eight states the
largest stage kernel used 255 registers and spilled 1,104 bytes per thread.
At sixteen it spilled 6,348 bytes. Pallas then lost to JAX: at sixteen
states and sixteen components it took 1,603 ms against 1,040 ms.

**Cohorts in memory.** Each stage now keeps one row per grid state in a
scratch buffer of policies × states × width. A loop over chunks of
`32 × warps` lanes loads the cohorts, evaluates every callback output once
for all states and stores the survivors. The same pass accumulates raw
transfers per target, grid payments, transition lumps, scheduled and
duration event masses, and the projected exposure. Without a ring the loop
stops at the youngest occupied cohort. After a barrier, scalar stores add
the new arrivals and, on a ring, the survivors leaving the tail cell. A
second barrier orders them before the next step and the outputs, which
read the rows only when a record is due.

The products are unchanged; only the order of summation differs. Where
grid payment rates were staged ([chunked payments](projection.md)), the
cohort rows replace the staging rows at the same scratch.

## Results

| 8,192 float32 policies | JAX | Registers | Chunked | Speedup | Compile (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 states, 1 component | 123.93 | 19.62 | 18.45 | 1.06 | 1.8 → 1.7 |
| 2 states, 16 components | 178.80 | 48.93 | 42.49 | 1.15 | 4.6 → 4.2 |
| 4 states, 1 component | 242.21 | 36.09 | 33.53 | 1.08 | 3.0 → 2.7 |
| 4 states, 72 components | 420.60 | 248.56 | 147.78 | 1.68 | 23.1 → 21.9 |
| 6 states, 16 components | 398.29 | 147.48 | 83.20 | 1.77 | 8.8 → 7.4 |
| 8 states, 1 component | 478.08 | 95.15 | 80.04 | 1.19 | 6.7 → 5.4 |
| 8 states, 16 components | 526.25 | 345.26 | 109.01 | 3.17 | 11.9 → 9.2 |
| 8 states, 72 components | 722.70 | 719.53 | 202.45 | 3.55 | 33.4 → 29.6 |
| 12 states, 16 components | 780.96 | 1,079.32 | 193.35 | 5.58 | 20.9 → 14.1 |
| 16 states, 1 component | 952.03 | 962.42 | 232.64 | 4.14 | 21.0 → 13.7 |
| 16 states, 16 components | 1,039.50 | 1,603.49 | 268.67 | 5.97 | 30.5 → 20.3 |

Medians are in ms. Registers is the kernel before this change, which
stages payment weights from 16 grid payment tasks. Every ring state has two
hazards. Chunked Pallas now beats JAX by 3.9–4.1× at twelve and sixteen
states, and spills at most 28 bytes per thread at sixteen. At 1,025
policies, eight and sixteen states with sixteen components took 13.95 and
33.86 ms against 44.76 and 202.15 ms.

**Scratch.** With fewer than 16 grid payment tasks the cohorts no longer
fit in registers, so the rows add policies × grid states × width. At 8,192
policies this doubled scratch for one component: 27.6 to 53.5 MB at two
states and 205.0 to 411.2 MB at sixteen. The default keeps rings of fewer
than eight states with fewer than 16 payment tasks in registers; at two
and four states chunking saved only 6–8%. The `explain` estimates of registers and spills still assume resident
cohorts.

**Default.** [`_pallas.solve`](../../../src/jact/_pallas.py) chunks from
`CHUNKED_HAZARDS = 16` grid hazards or `CHUNKED_TASKS = 16` grid payment
tasks, unless `chunk_payments` is given. The measured automatic envelope
has four grid hazards and three tasks and stays on the previous kernel.

## Which stages to chunk

Without a ring the default schedule runs stages of 64 to 512 lanes at one
warp. Chunking only the stages holding at least N elements per thread was
at most 1% faster than chunking all of them, and up to 2.5× slower. At
sixteen states keeping the
256-lane stage in registers took 663.84 ms against 269.45 ms. The default
`CHUNKED_ELEMENTS = 2` therefore chunks every stage that spans more than
one chunk.

On rings the stage holds every retained cell. At eight states with a 5- or
10-year limit, chunking was about 5% slower than registers (43.85 to
46.27 ms, 68.82 to 72.45 ms); runs of the same register kernel varied by
3 ms. At sixteen states with a 20-year limit and 256 lanes, it took 316.19
against 1,624.80 ms.

## Projection after chunking

Projection still adds the exposure per state and cell in every step. With
chunked hazards it gained 12% at eight states and 72 components (178.56
against 202.45 ms). At sixteen components it made the solve 2.2× slower:
235.58 against 109.01 ms, with 118 MB more scratch. Projection stays a
private hook; the [warp rule](validation.md#stage-schedules) and projection
both need re-measuring after chunking.

## Float64

At 1,025 policies chunking was 1.04× as fast at two states and 72
components (1,275 ms against 1,320 ms; JAX 440 ms), 1.22× at eight states
with sixteen (607 against 740; JAX 739) and 1.32× at sixteen (931 against
1,230; JAX 1,412). Compilation at sixteen states fell from 45.8 to 25.5 s.

## Accuracy

Every leaf passed against JAX with absolute tolerance 1e-4, on the original
and on changed ages and initial durations using the same executable. The
largest absolute errors were 4.6e-5 without projection and 8.4e-5 with it in
float32, and 5.7e-14 in float64. With chunking forced in every stage, the
CUDA regression list with `test_pallas.py` passed (477 tests). [Tests](../../../tests/test_pallas.py)
cover density, tail and occupancy outputs, rings with one and several
cells, stage checkpoints between register and memory stages, and events on
grid states; [payment tests](../../../tests/test_pallas_payments.py) cover
lumps, events, duration limits and projection in both precisions.

## Limitations

- Benchmarks use one synthetic ring family with duration and policy rates.
- Rings of 64–128 lanes at eight states are about 5% slower than before.
- Without enough payment tasks to replace staging, chunking doubles scratch.
- Schedules with more warps were not re-measured. The warp rule reads
  payment counts and full-width pressure that chunking removes.

## Provenance

The tables come from runs on intermediate revisions of `_pallas.py` whose
explicit `chunk_hazards=True` and `False` kernels match the final source.
A re-run on the final source was stopped after the first eight float32
cases. It overwrote [`hazard-chunks.jsonl`](hazard-chunks.jsonl), which now
holds only those eight; their medians are within 1.1% of the tables. The
other ten float32 rows of [the tables](hazard-tables.md) have no committed
raw record. Rerun them with `hazard_chunks.py --only 8 9 10 11 12 13 14 15
16 17`.

## Reproduction

Use the [pinned environment](../../design/roadmap.md#environment-and-verification).
Run serially from the repository root.

```bash
export PYTHONPATH=src:benchmarks:notes/measurements/kernel_limits:.
export JAX_ENABLE_COMPILATION_CACHE=0
d=notes/measurements/kernel_limits
JAX_ENABLE_X64=0 python $d/hazard_chunks.py > $d/hazard-chunks.jsonl
JAX_ENABLE_X64=1 python $d/hazard_chunks.py > $d/hazard-chunks64.jsonl
JAX_ENABLE_X64=0 python $d/hazard_elements.py > $d/hazard-elements.jsonl
JAX_ENABLE_X64=0 python $d/hazard_ptxas.py > $d/hazard-ptxas.jsonl
(cd $d && python hazard_report.py > hazard-tables.md)
```
